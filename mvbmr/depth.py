"""Robust stereo measurements for a narrow physical baseline.

The mean ray is much better conditioned than the disparity at long range.
Work in that ray for the turn detection. Only fit inverse depth to past
observations. No dynamical model of the shuttle, bat, or partner is used.
"""
import numpy as np


def robust(A,y,minimum,passes=3):
    """Huber reweighting, with a lower bound on the estimated pixel noise."""
    theta=np.linalg.lstsq(A,y,rcond=None)[0]
    for _ in range(passes):
        resid=np.abs(A@theta-y)
        scale=max(minimum,float(1.8*np.median(resid)))
        w=np.sqrt(np.minimum(1.,scale/np.maximum(resid,1.e-9)))
        theta=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]
    return theta


class RayFilter:
    def __init__(self,baseline):
        from .perception import AXES,ORIGINS,F
        self.origin=ORIGINS.mean(0)
        self.R=AXES
        self.f=F
        self.bf=F*baseline

    def allowance(self,p):
        # Additional physical distance corresponding to ~0.45 px disparity.
        depth=(p-self.origin)@self.R[:,2]
        return min(.62,.45*depth**2/self.bf)

    def features(self,x):
        local=(x-self.origin)@self.R
        ray=local[:,:2]/local[:,2:]
        return ray*self.f,self.bf/local[:,2]

    def positions(self,t,x):
        # A single robust inverse-depth regression stabilizes short prefixes.
        # Add polynomial degrees gradually as more flight curvature is seen.
        # Preserve angular observations, including high-frequency corrections.
        span=t[-1]-t[0]
        if span<=0: return x
        phase=(t-t[0])*2/span-1.
        degree=min(8,2+int(span/.235))
        A=np.polynomial.chebyshev.chebvander(phase,degree)
        ray,dp=self.features(x)
        coeff=robust(A,dp,.11)
        fitted=A@coeff
        if np.any(fitted<.03*self.bf): return x
        depth=self.bf/fitted
        return self.origin+(np.column_stack((ray/self.f,np.ones(len(t))))*depth[:,None])@self.R.T

    def detect(self,t,x):
        # Detect a descending-to-rising change of the shuttle's angular
        # trajectory. No accelerometer threshold or privileged impact clock.
        uv,dp=self.features(x)
        if uv[-3,1]-uv[-1,1]<1.05: return None
        if uv[-2,1]-uv[-1,1]<.22: return None
        best=None
        for n in range(3,min(9,len(t)-7)):
            a=t[:-n][-32:]
            b=t[-n:]
            u=uv[:-n][-32:]
            v=uv[-n:]
            if a[-1]-a[0]<45 or u[-1,1]-u[0,1]<4: continue
            ta=(a-a[-1])*.001
            tb=(b-a[-1])*.001
            A=np.stack((np.ones_like(ta),ta,ta**2),axis=1)
            B=np.stack((np.ones_like(tb),tb),axis=1)
            before=np.linalg.lstsq(A,u,rcond=None)[0]
            after=np.linalg.lstsq(B,v,rcond=None)[0]
            if before[1,1]<50 or after[1,1]>-42: continue
            dv=after[1]-before[1]
            if np.linalg.norm(dv)<190: continue
            tau=float((before[0]-after[0])@dv/(dv@dv))
            if tau<-.003 or tau>tb[0]+.003: continue
            tau=np.clip(tau,0,tb[0])
            delta=before[0]+tau*(before[1]+tau*before[2])-(after[0]+tau*after[1])
            error=float(delta@delta+np.mean((A@before-u)**2)+np.mean((B@after-v)**2))
            if error>2.5 or (best and error>=best[0]): continue
            # Over the final 200 ms an inverse-depth line has lower velocity
            # variance than differentiating the full noisy 3-D quadratic.
            # Only pre-strike disparities participate in this fit.
            slope=robust(A[:,:2],dp[:-n][-32:],.09)
            dp0=slope[0]+tau*slope[1]
            if dp0<.03*self.bf: continue
            depth=self.bf/dp0
            rate=-depth*slope[1]/dp0
            if rate<-.6: continue
            direction=self.R@np.r_[(before[0]+tau*(before[1]+tau*before[2]))/self.f,1.]
            turn=self.R@np.r_[(before[1]+2*tau*before[2])/self.f,0.]
            point=self.origin+direction*depth
            velocity=turn*depth+direction*rate
            if point[0]>-.25 or velocity[2]>-.4: continue
            best=error,round(a[-1]+1000*tau),np.r_[point,velocity],list(zip(b,x[-n:]))
        return None if best is None else best[1:]
