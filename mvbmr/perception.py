"""Vision/IMU packets. The receiver never gets mjData or the feed sequence."""
from dataclasses import dataclass
from collections import deque
import math

import numpy as np
import mujoco as mj
from .depth import RayFilter
from .scene import CAMERA_X, CAMERA_Z, BASELINE, WIDTH, HEIGHT, FOV, MARKERS

F=.5*HEIGHT/math.tan(math.radians(FOV/2))
CENTRE=np.array([WIDTH/2,HEIGHT/2])
TILT=math.atan(.135)
C,S=math.cos(TILT),math.sin(TILT)
# right, down, forward
AXES=np.array([[0,S,-C],[1.,0,0],[0,-C,-S]])
ORIGINS=np.array([[CAMERA_X,-BASELINE/2,CAMERA_Z],[CAMERA_X,BASELINE/2,CAMERA_Z]])


@dataclass
class Observation:
    stamp: int  # camera exposure in simulation milliseconds
    pixels: np.ndarray | None
    base: np.ndarray | None


def project(point,baseline=BASELINE):
    origins=ORIGINS
    if baseline!=BASELINE:
        origins=ORIGINS.copy()
        origins[:,1]=[-baseline/2,baseline/2]
    local=(point-origins)@AXES
    uv=F*local[:,:2]/local[:,2:]+CENTRE
    if np.any(local[:,2]<=0) or np.any(uv<1) or np.any(uv>=[WIDTH-1,HEIGHT-1]):
        return None
    return uv


def triangulate(uv,baseline=BASELINE):
    if uv is None: return None
    disparity=uv[0,0]-uv[1,0]
    if disparity<45*(baseline/BASELINE) or abs(uv[0,1]-uv[1,1])>3: return None
    z=F*baseline/disparity
    x,y=(uv.mean(axis=0)-CENTRE)*z/F
    point=ORIGINS.mean(axis=0)+AXES@np.array([x,y,z])
    if not (-7<point[0]<6.8 and abs(point[1])<3.6 and .01<point[2]<9):
        return None
    return point


def base_from_tags(tags,paired=False):
    """Recover the axle midpoint using *only* two observed 3-D marker centres.

    The line joining the markers defines chassis left. Loss of either marker
    yields no absolute correction. Wheel + IMU odometry bridges the gap.
    """
    if len(tags)!=2 or any(t is None for t in tags.values()): return None
    a,b=tags[17],tags[33]
    if not (.25<a[2]<.65 and .25<b[2]<.65): return None
    if paired: return np.stack((a,b))
    lateral=b[:2]-a[:2]
    w=math.hypot(*lateral)
    if abs(w-.568)>.045: return None
    forward=np.array([lateral[1],-lateral[0]])/w
    return .5*(a[:2]+b[:2])-MARKERS[17][0]*forward


def tag_span_fix(pair,attitude,baseline):
    """Fuse disparity with the physical spacing of two surveyed ArUco tags.

    The attitude is from the chassis IMU at *exposure* time. Absolute position
    comes entirely from the two vision rays. The horizontal parallax between
    tags remains useful even if the two cameras are close to one another.
    """
    R=np.empty((3,3))
    mj.mju_quat2Mat(R.ravel(),attitude)
    first=R@MARKERS[17]
    last=R@MARKERS[33]
    delta=last-first
    O=ORIGINS.mean(0)
    a,b=pair-O
    if a[0]>=0 or b[0]>=0: return None
    u,v=-a/a[0],-b/b[0]
    J=v[1:]-u[1:]
    if J@J<.0001: return None
    span=(J@(delta[1:]+v[1:]*delta[0]))/(J@J)
    if not (5.<span<15. and max(abs(-a[0]-span),abs(-b[0]+delta[0]-span))<.6):
        return None
    w=(baseline/np.linalg.norm(delta))**2
    distance=(span+w*(-a[0]-b[0]+delta[0]))/(1+2*w)
    pos=O+.5*(u*distance+v*(distance-delta[0])-first-last)
    return pos[:2] if .16<pos[2]<.38 else None


class GeometricCamera:
    """Low-cost test double. Projects physical markers before quantization."""
    def __init__(self,rng,noise=.16,drop=.002,marker_interval=2,baseline=BASELINE,paired=False):
        self.rng=rng
        self.baseline=baseline
        self.paired=paired
        self.noise=noise
        self.drop=drop
        self.marker_interval=marker_interval
        self.count=0
        self.misses=0

    def capture(self,d,stamp):
        self.count+=1
        def measure(p):
            uv=project(p,self.baseline)
            if uv is None: return None
            return np.round(4*(uv+self.rng.normal(0,self.noise,(2,2))))/4
        uv=measure(d.qpos[20:23])
        if self.rng.random()<self.drop: uv=None
        self.misses+=int(uv is None)
        # The tag centres also go through stereo disparity. Never pass base
        # ground truth directly to the controller.
        R=d.body('base').xmat.reshape(3,3)
        tags={idx:triangulate(measure(d.qpos[:3]+R@tag),self.baseline) for idx,tag in MARKERS.items()}
        return Observation(stamp,uv,base_from_tags(tags,self.paired) if (self.count-1)%self.marker_interval==0 else None)

    def close(self): pass


class PixelFilter:
    """Constant-velocity Kalman tracker on two image planes, used for gating."""
    def __init__(self):
        self.x=None
        self.stamp=None
        self.P=np.diag([1.,1e6])

    def predict(self,t):
        if self.x is None: return None
        return (self.x[0]+.001*(t-self.stamp)*self.x[1]).reshape(2,2)

    def update(self,t,pixels,reset=False):
        if self.x is None or reset or t-self.stamp>80:
            self.x=np.stack([pixels.ravel(),np.zeros(4)])
            self.P=np.diag([1.,1e6])
        else:
            dt=.001*(t-self.stamp)
            A=np.array([[1.,dt],[0.,1.]])
            Q=1.2e7*np.outer([dt**2/2,dt],[dt**2/2,dt])
            self.P=A@self.P@A.T+Q
            k=self.P[:,0]/(self.P[0,0]+.36)
            self.x=A@self.x
            self.x+=np.outer(k,pixels.ravel()-self.x[0])
            self.P-=np.outer(k,self.P[0])
        self.stamp=t


class StrokeDetector:
    """Detect a change from outbound to inbound on the opponent's half.

    Estimate a sub-frame change point by intersecting fitted incoming and
    outgoing tracks. No collision flag, world position or launch command.
    """
    def __init__(self,baseline=BASELINE,robust_depth=False):
        self.history=deque(maxlen=40)
        self.baseline=baseline
        self.rays=RayFilter(baseline) if robust_depth else None
        self.fired=-10000
        self.kalman=PixelFilter()

    def push(self,obs):
        stamp=obs.stamp
        p=triangulate(obs.pixels,self.baseline)
        if p is None: return None,None
        if self.history:
            last,prev=self.history[-1]
            dt=(stamp-last)*.001
            margin=self.rays.allowance(prev) if self.rays else 0.
            if dt<=0 or np.linalg.norm(p-prev)>.085+dt*48+margin: return None,None
            if dt>.12: self.history.clear()
        self.kalman.update(stamp,obs.pixels)
        self.history.append((stamp,p))
        if len(self.history)<10 or p[0]>-.18 or stamp-self.fired<450:
            return p,None
        t,x=zip(*self.history)
        t=np.asarray(t)
        x=np.asarray(x)
        if self.rays:
            event=self.rays.detect(t,x)
            if event is not None:
                self.fired=stamp
                self.kalman.update(stamp,obs.pixels,reset=True)
            return p,event
        # Positive x and z innovations must both be consistent with a return.
        if x[-1,0]-x[-3,0]<.035 or x[-1,2]-x[-3,2]<.012:
            return p,None
        best=None
        for n in range(2,min(8,len(t)-7)):
            a=t[:-n][-22:]
            b=t[-n:]
            left=x[:-n][-22:]
            right=x[-n:]
            ta=(a-a[-1])*.001
            tb=(b-a[-1])*.001
            if a[-1]-a[0]<40 or left[-1,0]-left[0,0]>-.03: continue
            # Quadratic pre-contact fit (paper §3.2.1), short post-contact line.
            A=np.c_[np.ones(len(a)),ta,ta*ta]
            coeff=np.linalg.lstsq(A,left,rcond=None)[0]
            B=np.c_[np.ones(n),tb]
            v0,v1=np.linalg.lstsq(B,right,rcond=None)[0]
            dv=v1-coeff[1]
            if v1[0]<1.5 or np.linalg.norm(dv)<4: continue
            tau=np.clip((coeff[0]-v0)@dv/(dv@dv),0,tb[0])
            delta=coeff[0]-v0-dv*tau
            cost=(delta@delta+np.square(A@coeff-left).sum()+np.square(B@np.array([v0,v1])-right).sum())
            if best is None or cost<best[0]:
                point=coeff[0]+tau*(coeff[1]+tau*coeff[2])
                velocity=coeff[1]+2*tau*coeff[2]
                best=cost,round(a[-1]+tau*1000),np.concatenate((point,velocity)),list(zip(b,right))
        if best is None or best[0]>.085: return p,None
        self.fired=stamp
        self.kalman.update(stamp,obs.pixels,reset=True)
        return p,best[1:]


class Localization:
    """Delayed absolute fixes plus incremental encoder odometry."""
    def __init__(self,initial,baseline=BASELINE):
        self.xy=np.array(initial,dtype=float)
        self.baseline=baseline
        self.track=deque(maxlen=100)
        self.fixes=0

    def step(self,t,velocity,attitude=None):
        self.xy+=.001*velocity
        self.track.append((t,self.xy.copy(),attitude))

    def correct(self,obs):
        if obs.base is None: return
        previous=next((item for item in reversed(self.track) if item[0]<=obs.stamp),None)
        if previous is None: return
        if obs.base.shape==(2,3):
            position=tag_span_fix(obs.base,previous[2],self.baseline)
            if position is None: return
            r=position-previous[1]
            size=np.linalg.norm(r)
            # Soft rejection permits re-localization after slip. A single
            # mismatch can never shift the estimate more than 3 cm.
            if size>.85: return
            self.xy+=min(.21,.030/max(size,1.e-9))*r
        else:
            r=obs.base-previous[1]
            if np.linalg.norm(r)>=.15: return
            self.xy+=.26*r
        self.fixes+=1
