"""Feedback control of four steering motors, four drives, and five hinges."""
import math
from dataclasses import dataclass
import numpy as np
import mujoco as mj


@dataclass
class Encoders:
    yaw: float
    yaw_rate: float
    velocity: np.ndarray
    arm: np.ndarray
    rates: np.ndarray
    steering: np.ndarray
    steering_speed: np.ndarray
    spin: np.ndarray
    attitude: np.ndarray
    gyro: np.ndarray
    inertial_delta: np.ndarray|None=None
    bed_impulse: float|None=None


class Odometry:
    """Wheel odometry with a body IMU, independent of shuttle and court markers.

    An accelerometer at the floating joint observes specific force. During
    slip, reduce the weight of the wheel velocity. Integration drifts until
    the next visual position fix. The arm uses quantized encoder readings.
    """
    def __init__(self,rng):
        self.velocity=np.zeros(2)
        self.previous=np.zeros(3)
        self.bias=rng.normal(0,.006,3)
        self.rng=rng
        self.gravity=np.array([0.,0.,-9.81])
        self.rotation=np.empty((3,3))

    def read(self,d):
        R=d.body('base').xmat.reshape(3,3)
        acceleration=(d.qvel[:3]-self.previous)*1000
        self.previous=d.qvel[:3].copy()
        specific=R.T@(acceleration-self.gravity)+self.bias+self.rng.normal(0,.045,3)
        attitude=d.qpos[3:7].copy()
        mj.mju_quatIntegrate(attitude,self.rng.normal(0,.00035,3),1.)
        mj.mju_quat2Mat(self.rotation.ravel(),attitude)
        gyro=d.qvel[3:6]+self.rng.normal(0,.0018,3)
        dv=.001*(self.rotation@specific+self.gravity)
        self.velocity+=dv[:2]
        heading=math.atan2(self.rotation[1,0],self.rotation[0,0])
        steer=np.round(d.qpos[12:20:2],4)
        wheel=np.round(d.qvel[12:19:2],3)
        vel=.11*np.array([wheel@np.cos(steer+heading),wheel@np.sin(steer+heading)])/4
        difference=vel-self.velocity
        self.velocity+=difference*(.025/(1.+(difference@difference)/.008))
        return Encoders(heading,float(gyro[2]),self.velocity.copy(),
                        np.round(d.qpos[7:12],5),np.round(d.qvel[6:11],4),
                        steer,np.round(d.qvel[11:19:2],3),wheel,attitude,gyro,dv)


class Swerve:
    """Velocity servo constrained by braking distance, module angles and torque."""
    locations=np.array([[.34,.31],[.34,-.31],[-.34,.31],[-.34,-.31]])
    # Translational servo settings, estimated with the simulated tyre model.
    return_accel=5.35
    return_damping=.52
    def __init__(self):
        self.ctr=np.zeros(8)
        self.speed=0.
        self.stability=True
        self.limited=0
        self.max_relief=0.
        self.boundary_guard=False
        self.boundary_ticks=0

    def boundary_brake(self,xy,velocity,requested):
        """Velocity envelope from odometry alone. Never override a pose.

        Approximate the distance needed for the component toward each
        boundary, including drive response time. Command braking slip if
        already over the envelope. The real limit remains tyre traction.
        """
        desired=requested
        for j,lo,hi in ((0,.555,6.225),(1,-2.59,2.59)):
            speed=velocity[j]
            sign=1. if speed>=0 else -1.
            gap=hi-xy[j] if sign>0 else xy[j]-lo
            acceleration=4.2
            lag=.082*acceleration
            limit=math.sqrt(lag*lag+2*acceleration*max(0.,gap))-lag
            excess=abs(speed)-limit
            cap=limit-min(.78,max(0.,4.*excess))
            if sign*requested[j]>cap:
                if desired is requested: desired=requested.copy()
                desired[j]=sign*cap
        if desired is not requested: self.boundary_ticks+=1
        return desired

    def balance(self,s):
        """Reduce overturning traction with the IMU and wheel encoders.

        The base is free in 3-D. Its vertical in the chassis frame indicates
        the high (unloaded) edge. Acceleration toward that edge increases
        load transfer. Project the drive torques onto that direction, allowing
        progressively less adverse force as tilt and angular rate increase.
        No estimated terrain contact, plant force or upright constraint.
        """
        w,x,y,z=s.attitude
        # Gravity direction expressed as the third row of body-to-world R.
        # Extrapolate roll/pitch over the tyre response time.
        a=2*(x*z-w*y)-.063*s.gyro[1]
        b=2*(y*z+w*x)+.063*s.gyro[0]
        risk=math.hypot(a,b)
        if risk<.006: return
        # The nominal static limit at the short edge is approximately
        # g * .31 / .355. Use a lower acceleration budget and allow
        # counter-torque at large angles. Convert via total mass and radius.
        cap=32.*.11*max(-3.,5.8-285.*(risk-.006))
        along=(a*np.cos(s.steering)+b*np.sin(s.steering))/risk
        drive=self.ctr[1::2]
        adverse=(drive-.04*s.spin)@along
        if adverse<=cap: return
        relief=(adverse-cap)/max(.65,along@along)
        drive[:]=np.clip(drive-relief*along,-14.,14.)
        self.limited+=1
        self.max_relief=max(self.max_relief,float(relief))

    def step(self,s,xy,goal,requested=None,remaining=None,returning=False):
        err=goal-xy
        dist=math.hypot(*err)
        accel,drag=(self.return_accel,self.return_damping) if returning else (5.2,.54)
        speed=min(4.7,11*dist,math.sqrt(2*accel*dist+drag**2)-drag)
        if dist<.004: speed=0.
        desired=speed*err/max(.001,dist)
        if requested is not None:
            # A wheel needs time to develop a braking force. Impose the
            # stopping envelope on MPC requests as well. For short balls
            # allow a through-speed if stopping would miss the intercept.
            through=0. if remaining is None else min(2.6,max(0.,dist/max(.08,remaining)-2.85*remaining))
            limit=math.sqrt(10.8*dist+.55**2+through**2)-.55
            desired=requested*min(1.,limit/max(.001,math.hypot(*requested)))
        # Bound the norm as well as the component limits in the optimizer.
        # Limit commanded slip relative to the inertial speed estimate. A
        # wheel spinning at the final target speed before the chassis moves
        # has very little lateral force available for steering or yaw control.
        desired=desired*min(1.,4.7/max(.001,math.hypot(*desired)))
        if self.boundary_guard:
            desired=self.boundary_brake(xy,s.velocity,desired)
        step=desired-s.velocity
        desired=s.velocity+step*min(1.,.82/max(.001,math.hypot(*step)))
        self.speed=math.hypot(*desired)
        # Keep the chassis aligned without changing desired translational
        # velocity. Each wheel has its own steering/drive setpoint.
        c,u=math.cos(s.yaw),math.sin(s.yaw)
        body=np.array([c*desired[0]+u*desired[1],-u*desired[0]+c*desired[1]])
        yaw_rate=max(-.8,min(.8,-5*s.yaw-.25*s.yaw_rate))
        vx=body[0]-self.locations[:,1]*yaw_rate
        vy=body[1]+self.locations[:,0]*yaw_rate
        diff=(np.arctan2(vy,vx)-s.steering+np.pi/2)%np.pi-np.pi/2
        if self.speed<.045 and abs(yaw_rate)<.07: diff.fill(0)
        rate=(vx*np.cos(s.steering)+vy*np.sin(s.steering))/.11
        self.ctr[::2]=np.clip(48*diff-.84*s.steering_speed,-13.,13.)
        self.ctr[1::2]=np.clip(1.95*(rate-s.spin)+.04*s.spin,-14.,14.)
        if self.stability: self.balance(s)
        return self.ctr


class ArmServo:
    """Computed-torque tracking. Only use the arm rows of the mass matrix."""
    def __init__(self,m):
        self.m=m
        # A separate estimated state is essential: inverse dynamics must
        # never read the running plant's exact poses, velocities or biases.
        self.estimate=mj.MjData(m)
        self.limits=m.actuator_ctrlrange[:5,1]*m.actuator_gear[:5,0]
        self.accel=np.zeros(m.nv)
        self.tau=np.zeros(m.nv)
        self.k=np.array([56.,63.,75.,92.,73.])
        self.acc_limits=np.array([74.,77.,120.,168.,146.])
        self.peak=np.zeros(5)
        self.saturated=0
        self.previous_torque=None
        self.delta=np.zeros(m.nv)
        self.momentum=np.zeros(m.nv)
        self.jacobian=np.zeros((3,m.nv))
        self.bed=m.geom('racket_collision').id

    def observe_impulse(self,s):
        """Infer a string-bed reaction from one encoder / IMU interval.

        The previous inverse-dynamics estimate stores measured joint and
        base rates. Integrating M*dv minus the motor and nominal forces
        cancels commanded braking and base shocks. Fit the five residual
        impulses to a single normal load near the centre of the bed.
        Nothing in this estimate depends on the simulated cork or contacts.
        """
        if self.previous_torque is None or s.inertial_delta is None: return 0.
        m,d=self.m,self.estimate
        self.delta[:3]=s.inertial_delta
        self.delta[3:6]=s.gyro-d.qvel[3:6]
        self.delta[6:11]=s.rates-d.qvel[6:11]
        mj.mj_mulM(m,d,self.momentum,self.delta)
        known=self.previous_torque+d.qfrc_passive[6:11]-d.qfrc_bias[6:11]
        residual=self.momentum[6:11]-m.opt.timestep*known
        if residual@residual<.009**2: return 0.
        mj.mj_jacGeom(m,d,self.jacobian,None,self.bed)
        normal=d.geom_xmat[self.bed].reshape(3,3)[:,1]
        axis=normal@self.jacobian[:,6:11]
        value=float(axis@residual)/max(1.e-8,float(axis@axis))
        error=residual-value*axis
        if error@error>.36*(residual@residual): return 0.
        return abs(value)

    def step(self,s,ref):
        m,d=self.m,self.estimate
        d.qpos[3:7]=s.attitude
        d.qpos[7:12]=s.arm
        d.qvel[3:6]=s.gyro
        d.qvel[6:11]=s.rates
        mj.mj_fwdPosition(m,d)
        mj.mj_fwdVelocity(m,d)
        q,v,a=ref
        command=a+self.k**2*(q-s.arm)+1.88*self.k*(v-s.rates)
        self.accel[6:11]=np.clip(command,-self.acc_limits,self.acc_limits)
        mj.mj_mulM(m,d,self.tau,self.accel)
        torque=self.tau[6:11]+d.qfrc_bias[6:11]-d.qfrc_passive[6:11]
        if np.any(abs(torque)>self.limits): self.saturated+=1
        torque=np.clip(torque,-self.limits,self.limits)
        self.previous_torque=torque
        self.peak=np.maximum(self.peak,abs(torque))
        return torque/m.actuator_gear[:5,0]
