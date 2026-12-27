"""Five-joint adaptation of VaRSM §2.3.2 for an isolated control comparison.

This is not the original six-axis machine. We reuse our IK and motor limits,
not the NMPC solver. J3/J4 are power joints, J1/J2/J5 adjust position and
face orientation. The controller never reads a MuJoCo state or a shot list.
"""
import math
import numpy as np
from .control import Motion,fk,LIMIT,LOW,HIGH,ACC
from .scene import READY

POWER=slice(2,4)
ADJUST=np.array([0,1,4])


def platform_request(delta,velocity,remaining,swing):
    """VaRSM eqs. 2,3. Gains and shrinking rectangle are engineering choices."""
    if swing:
        return 15.*delta-.38*velocity
    margin=np.minimum(.48,max(0.,remaining-.15)*np.array([.22,.32]))
    nearest=delta-np.clip(delta,-margin,margin)
    return 13.*nearest


def predict_platform(xy,velocity,goal,horizon):
    """Eqs. 4 and 5. Limited speed and heading change each 10 ms."""
    x,y=xy
    vx,vy=velocity
    remaining=max(0.,min(float(horizon),.35))
    while remaining>1.e-9:
        dt=min(.010,remaining)
        tx=15*(goal[0]-x)-.38*vx
        ty=15*(goal[1]-y)-.38*vy
        speed=math.hypot(vx,vy)
        target=min(4.7,math.hypot(tx,ty))
        theta=math.atan2(ty,tx)
        if speed>.03:
            yaw=math.atan2(vy,vx)
            delta=math.remainder(theta-yaw,2*math.pi)
            if abs(delta)>math.pi*.5:
                # A swerve module can reverse rolling direction.
                target=-target
                delta-=math.copysign(math.pi,delta)
            theta=yaw+max(-18*dt,min(18*dt,delta))
        x+=dt*vx
        y+=dt*vy
        speed+=max(-5.35*dt,min(5.35*dt,target-speed))
        vx=speed*math.cos(theta)
        vy=speed*math.sin(theta)
        remaining-=dt
    return np.array([x,y])


def advance_power(angle,velocity,command,dt):
    """Accelerate to the frozen power-joint rate, then coast."""
    acc=ACC[4:6]
    difference=np.clip(command-velocity,-acc*dt,acc*dt)
    return angle+(velocity+difference)*dt-.5*difference*abs(difference)/acc


def adjust(base,power,shot):
    """Position/normal IK with fixed J3 & J4. Never optimizes motor sequences."""
    q=np.r_[base,shot.pose]
    q[4:6]=power
    direction=2.e-5*np.eye(7)[ADJUST+2]
    for _ in range(4):
        point,normal=fk(q)
        p,n=fk(q+direction)
        jac=np.c_[p-point,.145*(n-normal)].T/2.e-5
        err=np.r_[shot.point-point,.145*(shot.normal-normal)]
        step=np.linalg.solve(jac.T@jac+np.diag([.02,.008,.004]),jac.T@err)
        q[ADJUST+2]+=np.clip(step,-.11,.11)
        if np.linalg.norm(step)<.0002:break
    return np.clip(q[ADJUST+2],LOW[ADJUST+2],HIGH[ADJUST+2])


class Progressive(Motion):
    """Preparation, constant-rate power stroke, adjustable IK, coast and reset."""
    duration=.144
    def __init__(self,period_ms=10):
        super().__init__(period_ms,0)
        self.frozen=None
        self.launches=[]
        self.adjustments=0

    def cancel(self):
        super().cancel()
        self.frozen=None

    def decide(self,t,s,xy,shot):
        now=t*.001
        remaining=shot.at-now if shot is not None else np.inf
        if shot is None or remaining<-.026:
            self.cancel()
            if now-self.last_swing>.026:
                target=READY.copy()
                target[0]-=s.yaw
                self.command=np.clip(15*(target-self.ref),-6.,6.)
                self.command[0]-=s.yaw_rate
            return
        if self.frozen is None and remaining<=self.duration:
            # Correct finite command-period error once on entry, then lock.
            speed=shot.rates[POWER].copy()
            nominal=speed.copy()
            delay=max(.05,remaining)
            for _ in range(3):
                error=shot.pose[POWER]-advance_power(s.arm[POWER],s.rates[POWER],speed,delay)
                speed=np.clip(speed+error/delay,nominal-.95,nominal+.95)
            cap=LIMIT[4:6]
            self.frozen=np.clip(speed,-cap,cap)
            self.launches.append(dict(ms=t,power_rates=self.frozen.tolist(),prediction_ms=1000*shot.at))
        self.base_command=platform_request(shot.goal-xy,s.velocity,remaining,self.frozen is not None)
        if self.frozen is None:
            target=shot.pose.copy()
            rate=shot.rates[POWER]
            target[POWER]-=rate*(self.duration-.5*abs(rate)/ACC[4:6])
        else:
            self.last_swing=shot.at
            dt=max(.0,remaining)
            base=predict_platform(xy,s.velocity,shot.goal,dt)
            power=advance_power(s.arm[POWER],s.rates[POWER],self.frozen,dt)
            target=shot.pose.copy()
            target[ADJUST]=adjust(base,power,shot)
            self.adjustments+=1
        target[0]-=s.yaw
        error=np.clip(target,LOW[2:],HIGH[2:])-self.ref
        # Position loop respecting the shared 1 kHz motor acceleration ramp.
        stop=np.sqrt(2*ACC[2:]*abs(error))
        self.command=np.clip(26.*error,-stop,stop)
        self.command[0]-=s.yaw_rate
        if self.frozen is not None: self.command[POWER]=self.frozen
