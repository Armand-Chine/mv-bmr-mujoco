"""Additional observation model for the narrow stereo MLP.

Independent synthetic trajectories only. Noise is generated in ray/disparity
coordinates so that distant depth uncertainty is not treated as isotropic.
No replay, calibration labels, or evaluation feed enters the training set.
"""
import numpy as np
from .depth import RayFilter
from .latefit import label,features


def prefixes(rng,flight,length,terminal):
    n=len(length)
    sensor=RayFilter(.17)
    rays,dp=sensor.features(flight.reshape(-1,3))
    rays=rays.reshape(n,-1,2)
    dp=dp.reshape(n,-1)
    # Independent pixel noise, small calibration shift and sparse outliers
    # biased by an overlapping string or feather.
    sigma=rng.uniform(.080,.205,(n,1))
    noisy=dp+sigma*rng.normal(size=dp.shape)+rng.normal(0,.017,(n,1))
    noisy+=rng.normal(0,.39,dp.shape)*(rng.random(dp.shape)<.032)
    rays+=rng.normal(size=rays.shape)*rng.uniform(.065,.245,(n,1,1))
    u=np.concatenate((rays/sensor.f,np.ones((n,dp.shape[1],1))),axis=2)
    points=sensor.origin+(u*(sensor.bf/noisy)[:,:,None])@sensor.R.T
    jitter=rng.uniform(-.0025,.0025,(n,1))
    stop=length/160
    first=rng.integers(1,5,n)
    base=np.arange(flight.shape[1])[None,:]
    dropped=rng.uniform(0.,.15,(n,1))
    mask=(rng.random(dp.shape)>dropped)&(base>=first[:,None])&(base<length[:,None]-6)
    mask[np.arange(n),first]=True
    # Even the shortest training flight should supply at least 20 fixes.
    rare=mask.sum(1)<20
    mask[rare]=(base>=first[rare,None])&(base<length[rare,None]-6)
    count=mask.sum(1)
    ids=np.argsort(np.where(mask,base,999),axis=1)
    output=[]
    for k in range(5):
        size=20+((count-20)*((k-1+rng.random(n))/4 if k else 0.)).astype(int)
        features40=np.empty((n,40,3))
        times40=np.empty((n,40))
        slope=np.empty((n,3))
        # Supervised targets are computed on noise-free points from the same
        # observed indices. The endpoint is only ever used to construct labels.
        select=np.rint(np.linspace(0,size-1,24).T).astype(int)
        idx=ids[np.arange(n)[:,None],select]
        c=label((1.+idx)/160,flight[np.arange(n)[:,None],idx],stop,terminal)
        for i in range(n):
            take=ids[i,:size[i]]
            t=(1.+take)/160+jitter[i,0]
            obs=sensor.positions(t,points[i,take])
            times40[i,:20],times40[i,20:]=t[:20],t[-20:]
            features40[i,:20],features40[i,20:]=obs[:20],obs[-20:]
            dt=t-t.mean()
            slope[i]=dt@obs/(dt@dt)
        f=features(times40,features40)
        f[:,-3:]=slope
        output.append((f,c))
    return tuple(np.stack(column,axis=1) for column in zip(*output))
