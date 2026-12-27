"""Two-stage whole-body control, MV-BMR equations 7–12.

All positions in metres, angles in radians, times in seconds. The nonlinear
shooting model only sees the robot sensors and the estimated intercept.
"""
from dataclasses import dataclass
import math
import time
import numpy as np

from . import CONTACT
from .flight import shoot,racket
from .scene import H,L1,L2,L3,READY

ACC=np.array([5.7,5.7,52.,58.,91.,124.,94.])
LIMIT=np.array([4.7,4.7,7.,7.,12.,15.,12.])
LOW=np.array([.62,-2.50,-3.08,-3.05,-2.55,-2.72,-3.07])
HIGH=np.array([6.19,2.50,3.08,1.52,2.55,2.72,3.07])
ZERO=np.zeros(5)
WRIST_MAX=1.54
FOLD_MAX=3.22


def safe_preparation(pose):
    """Avoid folding the forearm back into the grip during preparation."""
    out=np.clip(pose,LOW[2:],HIGH[2:])
    out[3]=np.clip(out[3],-WRIST_MAX,min(WRIST_MAX,FOLD_MAX-out[2]))
    return out


def brake_fold(q,old,candidate,dt=.001):
    """Project a realizable elbow/wrist ramp onto the joint sum bound.

    Projecting the requested speed first is insufficient if one actuator
    cannot follow its part of the deceleration. Leave a control tick of
    margin and distribute the extra braking only among attainable speeds.
    """
    joint=slice(2,4)
    acc=ACC[4:6]
    gap=FOLD_MAX-q[2]-q[3]
    outgoing=candidate[2]+candidate[3]
    if outgoing<=0.: return candidate
    decel=acc[0]+acc[1]
    # position change over this actual ramp + stopping distance next tick
    travel=.5*dt*(old[2]+old[3]+outgoing)
    if travel+outgoing**2/(2*decel)<=gap: return candidate
    lower=old[joint]-acc*dt
    room=np.maximum(0.,candidate[joint]-lower)
    if room.sum()<=1.e-12: return candidate
    half=.5*dt*decel
    cap=math.sqrt(max(0.,half**2+2*decel*(gap-.5*dt*(old[2]+old[3]))))-half
    out=candidate.copy()
    out[joint]-=room*min(1.,max(0.,outgoing-cap)/room.sum())
    return out


@dataclass
class Shot:
    at: float
    point: np.ndarray
    normal: np.ndarray
    speed: float
    pose: np.ndarray
    rates: np.ndarray
    velocity: np.ndarray
    goal: np.ndarray
    extended: bool=False

    def windup(self):
        # Back-swing distance includes a constant velocity interval just
        # before impact to reduce sensitivity to millisecond timing errors.
        return self.pose-self.rates*.105


def plan(hit,return_xy=(-3.,0.),lift=12.,*,base=None,velocity=None,remaining=None,style=None,
         screen=False,guard=False,stretch=False):
    """Solve the desired normal and speed *before* impact, then geometric IK."""
    desired=shoot(hit.p,return_xy,lift,step=.042 if screen else .008)
    normal,speed=racket(hit.v,desired)
    # The bed has finite effective mass. Compensate approximately for recoil.
    speed*=1.012
    point=hit.p-CONTACT*normal
    # Family of IK solutions for the SAME face normal. If the platform cannot
    # get there and brake, extend the arm laterally. A lateral swing changes
    # the roll and the normal speed per unit of elbow/wrist speed.
    options=[(0.,-1.42)]
    if style is not None:
        options=[style]
    elif base is not None:
        direction=math.copysign(1.,point[1]-base[1]-.5*velocity[1]*remaining)
        options.extend((direction*yaw,el) for yaw,el in
                       [(0.,-.86),(0.,-.52),(.58,-.82),(.83,-.74),
                        (1.02,-.68),(1.15,-.65),(1.26,-.58),(1.34,-.56)])
        if hit.p[2]<1.35 or (guard and point[0]<1.55):
            # A low pickup may require turning the first joint beyond
            # 90 degrees. The shoulder, racket and windup still have limits.
            options.extend((direction*yaw,el) for yaw,el in
                           [(1.60,-.83),(1.88,-.92),(2.17,-.96),(2.45,-1.)])
            if guard and point[0]<1.55:
                options.extend((direction*yaw,el) for yaw,el in
                               [(1.72,-.69),(2.02,-.71),(2.35,-.66),(2.62,-.72),(2.88,-.78)])
        if stretch and guard and .44<remaining<1.28:
            # A second shoulder solution points the upper arm outwards.
            # Reserve it for apparent time pressure. Do not stretch across
            # the net or chase a large, unconfirmed change behind the base.
            dx,dy=point[:2]-base-.60*velocity*remaining
            if math.hypot(dx,dy)>max(1.30,1.88*remaining**2) and point[0]>1.24:
                aim=math.atan2(dy,dx)
                for offset in (0.,-.27,.27,-.57,.57):
                    yaw=aim+offset
                    if abs(yaw)>2.75: continue
                    options.extend((yaw,fore,True) for fore in (-1.03,-.69,-.39))
    best=math.inf
    for option in options:
        yaw,forearm=option[:2]
        extended=len(option)==3 and option[2]
        c,u=math.cos(yaw),math.sin(yaw)
        roll=math.acos(max(-.97,min(.97,normal[1]*c-normal[0]*u)))
        pitch=math.atan2(normal[0]*c+normal[1]*u,normal[2])
        sine=(H-point[2]-L3*math.sin(pitch)-L2*math.sin(forearm))/L1
        angle=math.asin(max(-.98,min(-.11,sine)))
        shoulder=angle if extended else -math.pi-angle
        elbow=forearm-shoulder
        wrist=pitch-forearm
        q=np.array([yaw,shoulder,elbow,wrist,roll])
        x=L1*math.cos(shoulder)+L2*math.cos(forearm)+L3*math.cos(pitch)
        goal=point[:2]-[x*c,x*u]
        m=math.sin(roll)*(L3+.32*L2*math.cos(forearm-pitch))
        rate=-max(.5,speed)/m
        rates=np.array([0.,0.,.32*rate,.68*rate,0.])
        cost=0.
        if len(options)>1:
            travel=goal-base-.76*velocity*remaining
            shortfall=max(0.,math.hypot(*travel)-2.15*remaining**2)
            limits=max(0.,elbow-.105*rates[2]-2.48,abs(wrist)-2.5,
                       abs(rates[3])*.1-1.4,-.98-sine,sine+.11)
            cost=(shortfall**2+.016*yaw*yaw+.012*(forearm+1.42)**2+5.*limits**2)
            if guard:
                # Minimum run-up for the planned angular rate, and enough
                # space to stop the chassis before the net/sidelines.
                runup=q-rates*(.015+.5*abs(rates)/ACC[2:])
                fold=max(0.,abs(runup[3])-WRIST_MAX,runup[2]+runup[3]-FOLD_MAX,runup[2]-2.50)
                edge=max(0.,1.23-goal[0],goal[0]-5.97,abs(goal[1])-2.38)
                unreachable=max(0.,-.98-sine,sine+.11)
                cost+=4.*fold**2+1.30*edge**2+12.*unreachable**2
                if stretch and remaining<1.18 and abs(point[1])>1.85:
                    # Save lateral braking space for a fast drive, including
                    # when the unconstrained IK would place a wheel on the line.
                    cost+=1.35*max(0.,abs(goal[1])-1.78)**2
                if extended:
                    # J2 now has to travel further from READY. Use the
                    # motor ramps and joint limits, not the reach alone.
                    excursion=np.abs(q-rates*.105-READY)
                    duration=float(np.max(excursion/LIMIT[2:]+LIMIT[2:]/ACC[2:]))
                    late=max(0.,duration+.075-remaining)
                    gap=H-L1*math.sin(shoulder)-L2*math.sin(forearm-.105*rates[2])-L3*math.sin(pitch-.105*rate)
                    cost+=.046+14.*late**2+4.*max(0.,.45-gap)**2
        if cost<best:
            best=cost
            shot=Shot(hit.at,point,normal,speed,q,rates,bat_speed(q,rates),
                      np.clip(goal,LOW[:2],HIGH[:2]),extended)
    return shot


def approach_cost(hit,base,velocity,remaining,return_xy,lift,style=None,guard=False,stretch=False):
    """Rank observed descending intersections by a feasible platform move.

    Evaluate approximate outgoing ballistics only for ranking. Recompute the
    selected shot with the normal integration step. The wind-up must clear
    the platform. Very high contacts need more time to get into position.
    """
    if remaining<.13 or not (.30<hit.p[0]<7.2 and abs(hit.p[1])<3.15): return math.inf
    try:
        shot=plan(hit,return_xy,lift,base=base,velocity=velocity,
                  remaining=remaining,style=style,screen=True,guard=guard,stretch=stretch)
    except ValueError:
        return math.inf
    pose=np.concatenate((shot.goal,shot.pose))
    windup=np.concatenate((shot.goal,safe_preparation(shot.windup()) if guard else shot.windup()))
    error=math.sqrt(np.square(fk(pose)[0]-shot.point).sum())
    windup_z=fk(windup)[0][2]
    limit=max(0.,np.max(LOW-windup),np.max(windup-HIGH),.59-windup_z)
    travel=shot.goal-base
    shortage=max(0.,np.linalg.norm(travel-.76*velocity*remaining)-2.15*remaining**2)
    h=hit.p[2]
    reach=abs(shot.pose[0])
    delay=max(0.,reach/5.8+.185-remaining)
    if guard:
        runup=shot.pose-shot.rates*(.015+.5*abs(shot.rates)/ACC[2:])
        limit=max(limit,abs(runup[3])-WRIST_MAX,runup[2]+runup[3]-FOLD_MAX)
        delay+=.65*max(0.,1.08-shot.goal[0],shot.goal[0]-6.03,abs(shot.goal[1])-2.42)
        # A deep pickup with the axis facing backwards has to pass around
        # the arriving cork. Prefer the ordinary forward reach when feasible.
        if shot.extended:
            delay+=max(0.,.55-remaining)
        elif hit.p[0]>=1.55:
            delay+=.38*max(0.,reach-1.42)
    return (np.linalg.norm(travel)+3.2*shortage+12*error+2.5*limit+3*delay+
            .15*reach+.28*abs(h-1.50)+.85*(h-1.50)**2)


def bat_speed(q,dq):
    a=q[...,1]+q[...,2]
    b=a+q[...,3]
    v23=L2*dq[...,2]
    v34=L3*(dq[...,2]+dq[...,3])
    along=-v23*np.sin(a)-v34*np.sin(b)
    return np.stack((along*np.cos(q[...,0]),along*np.sin(q[...,0]),
                     -v23*np.cos(a)-v34*np.cos(b)),axis=-1)


def fk(q):
    """Kinematic position and face normal, including planar platform."""
    yaw,s,e,w,r=np.moveaxis(q[...,2:],-1,0)
    a=s+e
    b=a+w
    c,u=np.cos(yaw),np.sin(yaw)
    sb,cb,sr,cr=np.sin(b),np.cos(b),np.sin(r),np.cos(r)
    along=L1*np.cos(s)+L2*np.cos(a)+L3*cb
    z=H-L1*np.sin(s)-L2*np.sin(a)-L3*sb
    p=np.stack((q[...,0]+along*c,q[...,1]+along*u,z),axis=-1)
    n=np.stack((c*sb*sr-u*cr,u*sb*sr+c*cr,cb*sr),axis=-1)
    return p,n


def rollout(q,v,commands,dt,waypoints=None,guard=False):
    """Batched three-stage rollout with stopping envelopes and turning bounds."""
    worst=0.
    for cmd in np.moveaxis(commands,-2,0):
        cmd=np.clip(cmd,-LIMIT,LIMIT)
        vn=np.clip(cmd,v-ACC*dt,v+ACC*dt)
        # X and Y share the four tyres. Both components of the velocity
        # change therefore use the same ramp time, not two independent
        # maximum accelerations on a diagonal.
        dv=cmd[...,:2]-v[...,:2]
        ramp=np.hypot(dv[...,0],dv[...,1])[...,None]/ACC[0]
        vn[...,:2]=v[...,:2]+dv*np.minimum(1.,dt/np.maximum(1.e-9,ramp))
        change=vn-v
        qn=q+vn*dt-change*abs(change)/(2*ACC)
        qn[...,:2]=q[...,:2]+vn[...,:2]*dt-.5*change[...,:2]*np.minimum(dt,ramp)
        stop=qn+vn*abs(vn)/(2*ACC)
        stop[...,:2]=qn[...,:2]+.5*vn[...,:2]*np.hypot(vn[...,0],vn[...,1])[...,None]/ACC[0]
        # A reversal has an internal extremum at the current stopping point.
        turning=q+v*abs(v)/(2*ACC)
        extreme=np.where(v*vn<0,turning,q)
        violation=np.maximum.reduce([np.zeros_like(qn),LOW-qn,qn-HIGH,LOW-stop,
                                      stop-HIGH,LOW-extreme,extreme-HIGH])
        if guard:
            for test in (qn,stop,extreme):
                violation[...,5]=np.maximum(violation[...,5],np.maximum(
                    abs(test[...,5])-WRIST_MAX,test[...,4]+test[...,5]-FOLD_MAX))
        worst=np.maximum(worst,violation)
        q,v=qn,vn
        if waypoints is not None: waypoints.append(q)
    return q,v,worst


class MPC:
    """Constrained receding horizon, with velocity tracking as a regularizer."""
    speed_gain=1.55
    prepare_gain=1.
    transport_gain=15.
    def __init__(self):
        self.calls=0
        self.guarded=False
        self.last_cost=None
        self.directions=np.eye(21).reshape(21,3,7)*.0002

    def solve(self,q,v,shot,remaining):
        self.calls+=1
        dt=remaining/3
        target=np.concatenate((shot.goal,shot.pose))
        final_v=np.concatenate(([0.,0.],shot.rates))
        # Smooth launch guess, with the last interval aimed at contact speed.
        avg=(target-q)/remaining
        start=(3*avg-final_v)/2
        seed=np.stack((start,start,final_v))
        early=np.clip((remaining-.24)/.32,0.,1.)
        # Earlier translation leaves room for a real tyre to brake. For a
        # distant impact avoid using the whole horizon for a long backswing.
        seed[0,:2]+=early*.85*avg[:2]
        seed[1,:2]-=early*.85*avg[:2]
        seed=np.clip(seed,-LIMIT,LIMIT)
        scale=np.array([.42,.42,.16,.17,.18,.13,.17])
        posture=(safe_preparation(shot.windup()) if self.guarded else
                 np.clip(shot.windup(),LOW[2:],HIGH[2:]))
        pre_target=np.r_[shot.goal,posture]
        pre_scale=early*self.prepare_gain*np.array([22.,22.,1.5,1.5,2.5,3.6,1.5])
        # A straight approach minimises the steering change for all four
        # modules. Penalise unnecessary sideways steering on the first
        # interval; taper out the regularizer before the final swing.
        delta=shot.goal-q[:2]
        distance=math.hypot(*delta)
        approach=delta*(min(4.7,math.sqrt(10.8*distance+.55**2)-.55)/max(.001,distance))
        steer_gain=self.transport_gain*early

        def residual(commands):
            waypoints=[]
            pose,speed,violation=rollout(q,v,commands,dt,waypoints,self.guarded)
            point,n=fk(pose)
            dv=bat_speed(pose[...,2:],speed[...,2:])-shot.velocity
            face=n-np.where((n@shot.normal>=0)[...,None],shot.normal,-shot.normal)
            return np.concatenate(((point-shot.point)*112,face*24,dv*self.speed_gain,
                                   (pose-target)*np.array([5.,5.,6.,4.,2.,2.,4.]),
                                   (speed-final_v)*np.array([2.,2.,2.,2.,.14,.1,1.]),
                                   violation*900,(waypoints[1]-pre_target)*pre_scale,
                                   (waypoints[0]-q-.62*(pre_target-q))*pre_scale*.54,
                                   (commands[...,0,:2]-approach)*steer_gain,
                                   ((commands-seed)*scale).reshape((*commands.shape[:-2],21))),axis=-1)
        u=seed.copy()
        for _ in range(4):
            r=residual(u)
            jac=(residual(u+self.directions)-r).T/.0002
            step=np.linalg.solve(jac.T@jac+.012*np.eye(21),-jac.T@r).reshape(3,7)
            trials=np.clip(u+np.array([1.,.5,.2,0.])[:,None,None]*step,-LIMIT,LIMIT)
            costs=(residual(trials)**2).sum(axis=1)
            best=int(np.argmin(costs))
            u=trials[best]
            self.last_cost=float(costs[best])
            if best==3 or np.linalg.norm(step)<.002: break
        return u[0]


class Motion:
    """Prepare, swing, follow through, recover. No reference to a shuttle state."""
    finish_window=.012
    def __init__(self,period_ms=4,latency_ms=8):
        if period_ms<1 or latency_ms<0:
            raise ValueError('Invalid digital controller timing')
        self.period=period_ms
        self.latency=latency_ms
        self.mpc=MPC()
        self.pending=None
        self.applied=[]
        self.use_measured_time=False
        self.solves=[]
        self.ref=READY.copy()
        self.vel=ZERO.copy()
        self.command=ZERO.copy()
        self.base_command=None
        self.last_base=np.zeros(2)
        self.last_swing=-1.
        self.retraction_at=-2000

    def cancel(self):
        self.pending=None
        self.base_command=None

    def decide(self,t,s,xy,shot):
        now=t*.001
        remaining=shot.at-now if shot is not None else np.inf
        if self.finish_window<remaining<2.6:
            if self.pending is not None and t>=self.pending[0]:
                self.apply(t,s)
            delay=self.latency*.001
            if self.pending is None and remaining-delay>.006:
                q=np.concatenate((xy,s.arm))
                v=np.concatenate((s.velocity,s.rates))
                q[2]+=s.yaw
                v[2]+=s.yaw_rate
                # Predict the state when this solve will become available.
                # Until then, the previous velocity command remains active.
                if delay:
                    previous=np.concatenate((v[:2] if self.base_command is None else
                                             self.base_command,self.command))
                    previous[2]+=s.yaw_rate
                    q,v,_=rollout(q,v,previous[None,:],delay)
                start=time.perf_counter()
                command=self.mpc.solve(q,v,shot,remaining-delay)
                elapsed=1000*(time.perf_counter()-start)
                latency=max(self.latency,math.ceil(elapsed)) if self.use_measured_time else self.latency
                self.solves.append((t,elapsed,latency))
                self.pending=(t+latency,command,t)
                if latency==0: self.apply(t,s)
            if remaining<=.254: self.last_swing=shot.at
        elif -.026<remaining<=self.finish_window:
            self.pending=None
            self.command=shot.rates.copy()
            self.command[0]-=s.yaw_rate
            self.base_command=np.zeros(2)
        elif self.mpc.guarded and shot is not None and remaining<=-.026:
            self.cancel()
            self.command=ZERO.copy()
        elif now-self.last_swing>.026:
            self.cancel()
            target=READY.copy() if remaining>.74 else shot.windup().copy()
            target[0]-=s.yaw
            delta=target-self.ref
            self.command=np.clip(15.*delta,-6.,6.)
            self.command[0]-=s.yaw_rate
            if shot is None and t-self.retraction_at<1250:
                # Turning an outstretched arm at full speed creates a large
                # yaw moment. Retract at the shoulder first, then accelerate
                # J1, keeping feedback for the rotation of the moving base.
                accel=np.array([14.,17.,22.,35.,20.])
                vmax=np.array([3.45,3.25,3.5,4.,3.])
                vmax[0]*=np.clip((t-self.retraction_at-100)/260,.08,1.)
                braking=np.sqrt(2*accel*abs(delta)+.19**2)-.19
                v=np.sign(delta)*np.minimum(vmax,braking)
                v[0]-=s.yaw_rate
                if t-self.retraction_at<95:
                    v[2:4]=0.
                self.command=v

    def apply(self,t,s):
        due,command,computed=self.pending
        self.command=command[2:].copy()
        self.command[0]-=s.yaw_rate
        self.base_command=command[:2].copy()
        self.pending=None
        self.applied.append((computed,t))

    def tick(self,t,s,xy,shot):
        if t%self.period==0:
            self.decide(t,s,xy,shot)
        # Integrate the ramp model on each servo tick, with no joint teleport.
        dt=.001
        acc=ACC[2:]
        if shot is None and 26<t-self.retraction_at<1250:
            acc=(np.array([14.,17.,91.,124.,20.]) if t-self.retraction_at<95 else
                 np.array([14.,17.,22.,35.,20.]))
        speed_cap=np.sqrt(2*acc*np.maximum(0,HIGH[2:]-self.ref))
        speed_min=-np.sqrt(2*acc*np.maximum(0,self.ref-LOW[2:]))
        if self.mpc.guarded:
            speed_cap[3]=math.sqrt(2*acc[3]*max(0.,WRIST_MAX-self.ref[3]))
            speed_min[3]=-math.sqrt(2*acc[3]*max(0.,WRIST_MAX+self.ref[3]))
        requested=np.clip(np.clip(self.command,-LIMIT[2:],LIMIT[2:]),speed_min,speed_cap)
        if self.mpc.guarded and requested[2]+requested[3]>0:
            cap=math.sqrt(2*(acc[2]+acc[3])*max(0.,FOLD_MAX-self.ref[2]-self.ref[3]))
            excess=max(0.,requested[2]+requested[3]-cap)
            requested[2:4]-=excess*acc[2:4]/(acc[2]+acc[3])
        old=self.vel
        self.vel=np.clip(requested,old-acc*dt,old+acc*dt)
        if self.mpc.guarded:
            self.vel=brake_fold(self.ref,old,self.vel,dt)
        self.ref=self.ref+dt*.5*(self.vel+old)
        return self.ref,self.vel,(self.vel-old)/dt
