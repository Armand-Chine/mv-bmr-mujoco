"""MuJoCo plant and instrumented opponent. None of this is a robot observation."""
from dataclasses import dataclass
import math

import mujoco as mj
import numpy as np

from . import CONTACT, COR, CORK_RADIUS, DRAG
from .flight import descend, shoot, racket, refine


@dataclass(frozen=True)
class Feed:
    x: float
    y: float
    lift: float = 12.
    height: float = 1.50


@dataclass
class Impact:
    time: float
    side: str
    position: np.ndarray
    incoming: np.ndarray
    outgoing: np.ndarray
    normal: np.ndarray
    face_velocity: np.ndarray
    offset: float
    impulse: float
    restitution_residual: float
    spin_after: np.ndarray
    com_outgoing: np.ndarray


def com_state(d):
    """Mass-centre translation from the cork origin and body-fixed spin."""
    shuttle=d.body('shuttlecock')
    R=shuttle.xmat.reshape(3,3)
    w=d.qvel[22:25]
    return shuttle.xipos,d.qvel[19:22]+.009*(w[2]*R[:,1]-w[1]*R[:,2])


def aero(d,drag,wind):
    """Air load at centre of pressure + angular damping in body coordinates."""
    relative=com_state(d)[1]-wind
    airspeed=math.sqrt(relative@relative)
    force=(-.005*drag*airspeed)*relative
    d.qfrc_applied[19:22]=force
    local=d.body('shuttlecock').xmat.reshape(3,3).T@force
    # Cohen et al., New J. Phys. 17 (2015), Eq. 8. R*omega/U ~ .06.
    # The 80 ms axial spin-up time constant is an engineering assumption.
    target_omega=.06*airspeed/.033
    d.qfrc_applied[22:25]=(.0000008*(target_omega-d.qvel[22])/.08,
        -.052*local[2]-.000255*d.qvel[23], .052*local[1]-.000255*d.qvel[24])


def contact(m,d,center,axes,side,t,restitution=COR,opponent_velocity=None,
            opponent_omega=None):
    """Moving elliptical string bed, with an effective mass at the hit point.

    A forward swept test catches sub-step contacts. Normal restitution is
    imposed on relative velocity, never on desired ball flight. For the
    driven human racket the effective mass is infinite.
    """
    p=d.qpos[20:23]
    delta=p-center
    if delta@delta>.17**2: return None
    u,z=delta@axes[:,0],delta@axes[:,2]
    offset=math.hypot(u/.135,z/.11)
    if offset>1.: return None
    n=axes[:,1].copy()
    # The face normal points toward the other side. Crossing from behind
    # uses the opposite side of the strings.
    gap=delta@n
    if gap<0:
        n=-n
        gap=-gap
    if gap>CONTACT+.06: return None
    point=p-n*gap
    if opponent_velocity is None:
        jac=np.empty((3,m.nv))
        mj.mj_jac(m,d,jac,None,point,m.body('racket').id)
        surface=jac@d.qvel
    else:
        surface=opponent_velocity
        if opponent_omega is not None:
            # Contact need not be at the centre of a rotating kinematic bat.
            surface=surface+np.cross(opponent_omega,point-center)
    v=d.qvel[19:22]
    relative=float((v-surface)@n)
    if relative>=-.12 or gap+m.opt.timestep*relative>CONTACT: return None
    # The two bodies share a single relative Jacobian. The first three
    # shuttle rates are the cork's translation. M^-1 couples this impulse
    # to spin through the inertial offset as well as to the entire arm.
    projected=np.zeros((1,m.nv))
    projected[0,19:22]=n
    if opponent_velocity is None: projected[0]-=n@jac
    response=np.empty_like(projected)
    mj.mj_solveM(m,d,response,projected)
    inv_mass=float(projected[0]@response[0])
    # Local bed stiffness falls slightly towards the rim.
    local_cor=restitution*(1-.035*offset**2)
    impulse=-(1+local_cor)*relative/inv_mass
    before=v.copy()
    d.qvel[:]+=response[0]*impulse
    if opponent_velocity is None:
        residual=float((v-jac@d.qvel)@n+local_cor*relative)
    else:
        residual=float((v-surface)@n+local_cor*relative)
    return Impact(t,side,p.copy(),before,v.copy(),n,surface,offset,impulse,residual,
                  d.qvel[22:25].copy(),com_state(d)[1])


def net_crossing(old,p):
    if (old[0]<0)==(p[0]<0): return None
    q=old+(p-old)*(old[0]/(old[0]-p[0]))
    tape=1.524+.026*(q[1]/3.05)**2
    return q,float(q[2]-CORK_RADIUS-tape)


def quaternion(n):
    x=np.cross(n,[0,0,1.])
    x/=np.linalg.norm(x)
    x=.6*x+.8*np.cross(x,n)
    R=np.column_stack((x,n,np.cross(x,n)))
    q=np.empty(4)
    mj.mju_mat2Quat(q,R.ravel())
    return q


class Opponent:
    """Kinematic sparring partner, not connected to the controller.

    The external player picks the feed but must reach the incoming shuttle
    before it falls. A smooth transfer plus a short constant-speed swing
    creates a racket pulse. This is not a biomechanical human model.
    """
    def __init__(self,swing='linear'):
        if swing not in ('linear','pivot'): raise ValueError('Unknown player swing')
        self.pivot=swing=='pivot'
        self.omega=np.zeros(3) if self.pivot else None
        self.center=np.array([-3.1,.0,1.42])
        self.q=quaternion(np.array([1.,0.,0.]))
        self.R=np.empty((3,3))
        mj.mju_quat2Mat(self.R.ravel(),self.q)
        self.velocity=np.zeros(3)
        self.start=None
        self.stop=0.
        self.finished=False
        self.samples=[]
        self.log=[]
        self.stance=np.array([-3.41,.46])
        self.foot_speed=np.zeros(2)
        self.idle=self.q.copy()
        self.follow=[]
        self.refinements=0
        self.adjusted=False
        self.resting=None

    def lower_racket(self,t):
        """Single-feed landing test only. Relax the receiving hand to one side.

        A stationary racket held out in front of the player can obstruct an
        otherwise legal return. No shuttle positions enter this movement.
        """
        if self.resting is not None or self.start is not None: return
        # Long axis pointing down and to the player's right. The racket is
        # lowered over 420 ms; the grip stays beside the standing partner.
        axis=np.array([.20,-.52,-.83])
        axis/=np.linalg.norm(axis)
        normal=np.array([1.,0.,0.])-axis*axis[0]
        normal/=np.linalg.norm(normal)
        R=np.column_stack([axis,normal,np.cross(axis,normal)])
        q=np.empty(4)
        mj.mju_mat2Quat(q,R.ravel())
        if q@self.q<0: q=-q
        centre=np.r_[self.stance+[.28,-.81],.76]
        self.resting=(t,self.center.copy(),self.q.copy(),centre,q)

    def track(self,t,position,rng):
        """Refine the sparring partner's reach from later noisy depth fixes.

        The opponent does not know wind, the impulse or the shuttle velocity.
        Freeze the reach before the quick final swing. Only the arm/foot
        endpoint and timing are trimmed. The original stroke can still miss.
        """
        if self.start is None or self.strike-t<.185: return
        self.follow.append((t,position+rng.normal(0,[.003,.002,.002])))
        if len(self.follow)<17 or (len(self.follow)-17)%4: return
        times,points=zip(*self.follow[-17:-1])  # one-frame response lag
        p,v=refine(np.asarray(times),np.asarray(points),t)
        estimate=descend(p,v,1.50,step=.002)
        if estimate is None: return
        point,_,dt=estimate
        delta=point-self.nominal
        distance=np.linalg.norm(delta)
        delay=t+dt-self.epoch
        if abs(delay)>.105 or distance>.65: return
        if not self.adjusted and (distance<.045 and abs(delay)<.012): return
        self.adjusted=True
        # Limit corrections to one short step. Low pass the individual
        # extrapolations. Applying the correction at 1 kHz avoids a jump.
        update=np.r_[delta*min(1.,.32/max(1e-8,distance)),np.clip(delay,-.06,.06)]
        self.demand+=.52*(update-self.demand)
        self.refinements+=1
        self.log[-1]['updates']=self.log[-1].get('updates',0)+1
        self.log[-1]['last_update_ms']=round(t*1000)
        self.log[-1]['requested_delta']=self.demand.copy()

    def observe(self,t,position,rng,feed):
        # The opposing player receives a separate, deliberately simple
        # external depth sensor. Collect 16 observations at 100 Hz before
        # choosing a stroke. No measured velocity or future samples.
        self.samples.append((t,position+rng.normal(0,[.003,.002,.002])))
        if len(self.samples)<16: return None
        # Discard the first transient while the shuttle turns over.
        times,points=zip(*self.samples[4:])
        p,v=refine(np.asarray(times),np.asarray(points),t)
        # In online play the placeholder is resolved only now, after the
        # final measurement has actually entered the partner's estimate.
        if callable(feed): feed=feed(t,len(self.samples))
        self.samples.clear()
        ok=self.plan(t,p,v,feed)
        self.log.append(dict(ms=round(t*1000),can_reach=ok,estimate=p,
                             predicted_s=self.strike if ok else None))
        return ok

    def plan(self,t,p,v,feed):
        crossing=descend(p,v,1.5,step=.001)
        if crossing is None: return False
        point,velocity,dt=crossing
        if point[0]>-.35 or point[0]<-6.7 or abs(point[1])>2.59 or dt<.12: return False
        desired=shoot(point,[feed.x,feed.y],feed.lift,feed.height)
        n,speed=racket(velocity,desired)
        if speed>26: return False
        target=point-CONTACT*n
        end=quaternion(n)
        R=np.empty((3,3))
        mj.mju_quat2Mat(R.ravel(),end)
        feet=target[:2]-.445*R[:2,0]+[-.46,.195]
        if np.linalg.norm(feet-self.stance)>.42+2.15*dt: return False
        self.start=t
        self.strike=t+dt
        self.epoch=self.strike
        self.nominal=point.copy()
        self.follow.clear()
        self.adjusted=False
        self.demand=np.zeros(4)
        self.trim=np.zeros(4)
        self.trim_rate=np.zeros(4)
        self.initial=self.center.copy()
        self.initial_axis=self.R[:,0].copy()
        self.origin=self.q.copy()
        self.final=end
        self.original_stance=self.stance.copy()
        self.end_stance=feet
        if self.origin@self.final<0: self.final*=-1
        self.bat=speed*n
        if self.pivot:
            # Hand translation plus a rotation about the handle. The head at
            # t=strike has derivative hand + omega x lever = desired bat speed.
            # This split and the 26 rad/s turn limit are modelling choices.
            self.turn_rate=np.clip(.72*speed/.375,-26.,26.)
            self.hand_motion=self.bat-.375*self.turn_rate*n
            self.final_axis=R[:,0].copy()
        self.point=target
        self.fade=np.clip(2*(.41/max(1.,speed)-.026),.018,.105)
        self.stop=self.strike+.49
        self.finished=False
        return True

    def step(self,t,d):
        previous=self.center
        last_stance=self.stance
        if self.pivot: prior=self.R.copy()
        if self.start is not None:
            if self.adjusted and t<self.strike-.085:
                # Critically damped correction for a moving hand, bounded at
                # 1.15 m/s in addition to the original stroke preparation.
                ds=self.demand-self.trim
                self.trim_rate+=.001*(35.**2*ds-70.*self.trim_rate)
                self.trim_rate[:3]*=min(1.,1.15/max(.001,np.linalg.norm(self.trim_rate[:3])))
                self.trim_rate[3]=np.clip(self.trim_rate[3],-.095,.095)
                change=.001*self.trim_rate
                self.trim+=change
                self.point+=change[:3]
                self.end_stance+=change[:2]
                self.strike+=change[3]
                self.stop=self.strike+.49
            tau=t-self.strike
            # Cubic blend then a constant velocity window about impact.
            f=min(1.,max(0.,(t-self.start)/max(.02,self.strike-self.start-.105)))
            f=f*f*(3.-2.*f)
            h=min(self.fade,max(0.,abs(tau)-.026))
            stroke=math.copysign(min(.026,abs(tau))+h*(1-h/(2*self.fade)),tau)
            self.stance=(1-f)*self.original_stance+f*self.end_stance
            self.center=(1-f)*self.initial+f*(self.point+self.bat*stroke)
            self.q=(1-f)*self.origin+f*self.final
            if self.pivot:
                # Smooth backswing and follow-through about the local z axis.
                # Use a constant lever, rather than passing an intended speed
                # straight to the IMU. Its readings follow from these poses.
                angle=.78*math.tanh(self.turn_rate*tau/.78)
                turn=np.array([math.cos(.5*angle),0.,0.,math.sin(.5*angle)])
                end=np.empty(4)
                mj.mju_mulQuat(end,self.final,turn)
                if end@self.origin<0: end*=-1
                self.q=(1-f)*self.origin+f*end
                self.q/=np.linalg.norm(self.q)
                grip=(1-f)*(self.initial-.375*self.initial_axis)+f*(
                    self.point-.375*self.final_axis+self.hand_motion*stroke)
                axis=np.empty(3)
                mj.mju_rotVecQuat(axis,np.array([1.,0.,0.]),self.q)
                self.center=grip+.375*axis
            if tau>.14:
                r=min(1.,(tau-.14)/.35)
                r=r*r*(3.-2.*r)
                ready=np.array([self.stance[0]+.57,self.stance[1]-.46,1.5])
                self.center=(1-r)*self.center+r*ready
                self.q=(1-r)*self.q+r*self.idle*np.sign(self.idle@self.final)
            self.q/=np.linalg.norm(self.q)
            mj.mju_quat2Mat(self.R.ravel(),self.q)
            if t>self.stop:
                self.start=None
                self.finished=True
        elif self.resting is not None:
            start,initial,origin,end,rotation=self.resting
            w=min(1.,max(0.,(t-start)/.42))
            w=w*w*(3-2*w)
            self.center=(1-w)*initial+w*end
            self.q=(1-w)*origin+w*rotation
            self.q/=np.linalg.norm(self.q)
            mj.mju_quat2Mat(self.R.ravel(),self.q)
        self.velocity=(self.center-previous)*1000.
        if self.pivot:
            delta=self.R@prior.T
            self.omega=500*np.array([delta[2,1]-delta[1,2],delta[0,2]-delta[2,0],
                                     delta[1,0]-delta[0,1]])
        self.foot_speed=(self.stance-last_stance)*1000.
        d.mocap_pos[0]=self.center-.375*self.R[:,0]
        d.mocap_quat[0]=self.q


class HandleIMU:
    """Noisy local accelerometer + gyro, calibrated attitude and lever arm."""
    def __init__(self,rng,finite_range=False):
        self.rng=rng
        self.finite_range=finite_range
        self.saturations=[0,0]
        self.gyro_peak=0.
        self.accel_peak=0.
        self.prev_R=None
        self.prev_pos=None
        self.prev_v=np.zeros(3)
        self.integral=np.zeros(3)
        self.gravity=np.array([0.,0.,-9.81])
        self.bias=rng.normal(0,.008,3)
        self.gyro_bias=rng.normal(0,math.radians(2)/3600,(3,3))
        self.orientation=np.empty(4)
        self.estimated_R=np.empty((3,3))
        self.quiet=0

    def read(self,opponent):
        R=opponent.R
        handle=opponent.center-.375*R[:,0]
        if self.prev_R is None:
            self.prev_R=R.copy()
            self.prev_pos=handle.copy()
            mj.mju_mat2Quat(self.orientation,R.ravel())
        velocity=1000*(handle-self.prev_pos)
        change=self.prev_R.T@R
        omega=500*(change-change.T)
        true_rate=np.array([omega[2,1],omega[0,2],omega[1,0]])
        gyro=(true_rate+self.gyro_bias+self.rng.normal(0,.004,(3,3))).mean(axis=0)
        accel=R.T@(1000*(velocity-self.prev_v)-self.gravity)+self.bias+self.rng.normal(0,.13,3)
        if self.finite_range:
            # Engineering limits, not a claim about the paper's IMU.
            g_limit,a_limit=math.radians(2000),32*9.81
            g_peak=max(abs(gyro))
            a_peak=max(abs(accel))
            self.gyro_peak=max(self.gyro_peak,g_peak)
            self.accel_peak=max(self.accel_peak,a_peak)
            if g_peak>g_limit:
                self.saturations[0]+=1
                gyro=np.clip(gyro,-g_limit,g_limit)
            if a_peak>a_limit:
                self.saturations[1]+=1
                accel=np.clip(accel,-a_limit,a_limit)
        # From here on use the IMU signals only. After initial calibration
        # integrate the three gyroscopes and detect prolonged rest from the
        # accelerometer. A 58 ms constant-speed stroke must not reset speed.
        mj.mju_quatIntegrate(self.orientation,gyro,.001)
        mj.mju_quat2Mat(self.estimated_R.ravel(),self.orientation)
        Q=self.estimated_R
        linear=Q@accel+self.gravity
        self.integral+=linear*.001
        self.quiet=self.quiet+1 if linear@linear<.65**2 and gyro@gyro<.02**2 else 0
        if self.quiet>=92:
            self.integral.fill(0.)
        self.prev_R=R.copy()
        self.prev_pos=handle
        self.prev_v=velocity
        n=Q[:,1]
        estimate=self.integral+np.cross(Q@gyro,.375*Q[:,0])
        return np.array([*estimate,math.asin(np.clip(n[2],-1.,1.)),math.atan2(n[1],n[0])])+self.rng.normal(0,[.025,.025,.025,.003,.003])
