"""Eq. 4-6 trajectory fit, optional model-based short horizon correction."""
from dataclasses import dataclass
import math
import numpy as np

from . import TERMINAL, DRAG
from .flight import descend, poly_state, refine


@dataclass
class Intercept:
    p: np.ndarray
    v: np.ndarray
    at: float   # absolute simulation time, seconds


def exponential(t,y,c):
    """Linearized LS for an exponential with known asymptote."""
    d=y-c
    sign=1 if d.mean()>0 else -1
    if np.min(d*sign)<1e-4: return None
    l=np.log(d*sign)
    tt=t-t.mean()
    b=(tt@l)/(tt@tt)
    if b>=-.02 or b<-12: return None
    a=sign*math.exp(l.mean()-b*t.mean())
    # Two Gauss-Newton corrections minimize geometric instead of log errors.
    for _ in range(2):
        e=np.exp(b*t)
        da,db=np.linalg.lstsq(np.stack((e,a*t*e),axis=1),d-a*e,rcond=None)[0]
        a+=da
        b=float(np.clip(b+db,-12,-.02))
    return a,b


def reject_outliers(t,y):
    """Flag recent stereo mismatches without inserting unseen points."""
    if len(t)<24: return t,y
    k=min(40,len(t))
    ts=t[-k:]-t[-1]
    X=np.column_stack((np.ones(k),ts,ts**2,ts**3))
    ys=y[-k:]
    r=ys-X@np.linalg.lstsq(X,ys,rcond=None)[0]
    scale=np.maximum(2.8*1.483*np.median(abs(r),axis=0),[.023,.009,.009])
    mask=(abs(r)<scale).all(axis=1)
    if mask.sum()<20 or mask.all(): return t,y
    keep=np.r_[np.ones(len(t)-k,dtype=bool),mask]
    return t[keep],y[keep]


def curves(net,t,y):
    state=poly_state(t[-20:],y[-20:],t[-1])
    inputs=np.concatenate((state.ravel(),[t[-1]],y[-20:].mean(axis=0)))
    if net.late_features==25:
        # The first and most recent quadratic fits have different noise and
        # curvature. Add the slope over the entire observed prefix, especially
        # useful for near-horizontal shots seen end-on by the stereo pair.
        dt=t-t.mean()
        inputs=np.concatenate((inputs,poly_state(t[:20],y[:20],0.).ravel(),dt@y/(dt@dt)))
    c=net.coefficients(inputs)
    x=exponential(t,y[:,0],c[0])
    z=exponential(t,y[:,2]+TERMINAL*t,c[2])
    if not x or not z: return None
    ay,by=np.linalg.lstsq(np.stack((np.exp(-2*t),t),axis=1),y[:,1]-c[1],rcond=None)[0]
    def evaluate(s):
        ex=x[0]*math.exp(x[1]*s)
        ey=ay*math.exp(-2*s)
        ez=z[0]*math.exp(z[1]*s)
        p=c+np.array([ex,ey+by*s,ez-TERMINAL*s])
        v=np.array([ex*x[1],-2*ey+by,ez*z[1]-TERMINAL])
        return p,v
    return evaluate


def crossing(curve,now,height):
    if curve is None: return None
    lo=now
    hi=now+2.7
    if curve(lo)[0][2]<height:
        # During ascent we may still be below the requested height.
        for k in range(1,21):
            lo=now+k*.05
            if curve(lo)[0][2]>=height: break
        else: return None
    if curve(hi)[0][2]>=height: return None
    for _ in range(15):
        mid=(lo+hi)*.5
        if curve(mid)[0][2]>=height: lo=mid
        else: hi=mid
    return Intercept(*curve(hi),hi)


class Predictor:
    def __init__(self,net,mode='hybrid',rays=None):
        self.net=net
        self.rays=rays
        self.mode=mode
        self.minimum=10 if mode=='ekf' else 20
        self.ekf=None
        self.height=None
        self.fitted=None
        self.physical=None
        self.weight=0.

    def update(self,now,start,samples,base,rank=None):
        if len(samples)<self.minimum: return None
        times,points=zip(*samples)
        t=(np.asarray(times)-start)*.001
        obs=np.asarray(points)
        if self.mode!='ekf':
            if self.rays is not None:
                obs=self.rays.positions(t,obs)
            t,obs=reject_outliers(t,obs)
        age=(now-start)*.001
        epoch=start*.001
        # The two baselines are independent. In particular the paper path
        # never makes a drag-model prediction, even after a rejected fit.
        fit=None if self.mode in ('physics','ekf') else curves(self.net,t,obs)
        if self.mode=='ekf':
            pos,vel=self.ekf.step(t,obs,age)
        elif self.mode!='paper':
            pos,vel=refine(t[-32:],obs[-32:],age)
        # Eq. 4-6 and the calibrated local drag model use the very same fixes.
        # Lock height after the initial 40 samples, not the horizontal aim.
        def estimate(h):
            ml=crossing(fit,age,h)
            if self.mode=='paper':
                return ml,ml,None,1.
            phys=descend(pos,vel,h,DRAG,step=.001 if self.mode=='ekf' else .004)
            if phys is None: return ml,ml,None,1. if ml else 0.
            physical=Intercept(phys[0],phys[1],age+phys[2])
            if ml is None or self.mode=='physics':
                return physical,ml,physical,0.
            err=np.linalg.norm(physical.p-ml.p)+5*abs(ml.at-physical.at)
            weight=min(.65,(phys[2]/1.25)**2)/(1+(err/.45)**2)
            blended=Intercept((1-weight)*physical.p+weight*ml.p,
                              (1-weight)*physical.v+weight*ml.v,
                              (1-weight)*physical.at+weight*ml.at)
            return blended,ml,physical,weight
        if self.height is None or len(t)<40:
            choices=[]
            heights=(1.45,1.50,1.55) if rank is None else tuple(i*.05 for i in range(12,37,2))+(1.45,1.55)
            for h in heights:
                guess=estimate(h)[0]
                if guess:
                    cost=(np.linalg.norm(guess.p[:2]-base)+.38*abs(h-1.5)
                          if rank is None else rank(guess,guess.at-age))
                    if self.height is not None and rank is not None:
                        cost+=.18*abs(h-self.height)
                    if np.isfinite(cost): choices.append((cost,h))
            if not choices: return None
            self.height=min(choices)[1]
        hit,self.fitted,self.physical,self.weight=estimate(self.height)
        if hit is None or not (.3<hit.p[0]<7.2 and abs(hit.p[1])<3.15): return None
        return Intercept(hit.p,hit.v,hit.at+epoch)
