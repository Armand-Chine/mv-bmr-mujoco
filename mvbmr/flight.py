"""Flight model for shot planning and independent trajectory refinement.

Use scalar arithmetic in the tight integration loop. No MuJoCo dependency.
"""
import math
import numpy as np
from . import G, DRAG, COR


def descend(p, v, height, drag=DRAG, step=.004, max_time=3.):
    """Quadratic drag RK2 with linearly interpolated descending crossing."""
    x,y,z=map(float,p)
    vx,vy,vz=map(float,v)
    h=step*.5
    sqrt=math.sqrt
    for k in range(int(max_time/step)):
        a=1-h*drag*sqrt(vx*vx+vy*vy+vz*vz)
        u,w,s=a*vx,a*vy,a*vz-h*G
        b=step*drag*sqrt(u*u+w*w+s*s)
        if s<0 and z>=height>=z+step*s:
            dt=(height-z)/s
            f=b*dt/step
            return (np.array([x+dt*u,y+dt*w,height]),
                    np.array([vx-f*u,vy-f*w,vz-f*s-G*dt]), k*step+dt)
        x+=step*u
        y+=step*w
        z+=step*s
        vx-=b*u
        vy-=b*w
        vz-=b*s+step*G
        if z<height and vz<0:
            break
    return None


def shoot(p, xy, vz, height=1.5, drag=DRAG, step=.008):
    """Find a *desired* launch velocity by solving the inverse flight problem."""
    delta=np.asarray(xy)-p[:2]
    dist=math.hypot(*delta)
    if dist<.01:
        raise ValueError('launch and target coincide')
    lo,hi=0.,65.
    u=dist
    for _ in range(14):
        result=descend((0,0,p[2]),(u,0,vz),height,drag,step=step)
        if result is None: raise ValueError('insufficient apex')
        gap=result[0][0]-dist
        if abs(gap)<.0002: break
        if gap>0: hi=u
        else: lo=u
        trial=u-gap*(1+drag*u*.7)/max(.1,result[2])
        u=trial if lo<trial<hi else (lo+hi)/2
    return np.array([u*delta[0]/dist,u*delta[1]/dist,vz])


def racket(v, wanted, restitution=COR):
    """Frictionless inverse impact. Only the normal component does work."""
    n=wanted-v
    n=n/np.linalg.norm(n)
    return n,float((wanted+restitution*v)@n)/(1+restitution)


def poly_state(times, points, at):
    """Quadratic fit in seconds, returning position, velocity and acceleration."""
    t=np.asarray(times)-at
    A=np.column_stack((np.ones(len(t)),t,.5*t*t))
    return np.linalg.lstsq(A,points,rcond=None)[0]


def refine(times, points, now, drag=DRAG):
    """Estimate current state via past samples only, including camera latency."""
    # Account for drag-induced position curvature instead of differencing pixels.
    t=np.asarray(times)-now
    t0=t.mean()
    dt=t-t0
    v=dt@points/(dt@dt)
    pos=points.mean(axis=0)
    a=-drag*np.linalg.norm(v)*v
    a[2]-=G
    pos=pos-.5*(dt@dt/len(t))*a
    j=-drag*(np.linalg.norm(v)*a+(v@a)*v/max(np.linalg.norm(v),1e-6))
    v=v-((dt**4).sum()/(6*(dt@dt)))*j
    return pos-t0*v+.5*t0*t0*a-(t0**3/6)*j,v-t0*a+.5*t0*t0*j
