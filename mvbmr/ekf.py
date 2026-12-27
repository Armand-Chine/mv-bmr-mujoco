"""Cartesian stereo EKF for the optional VaRSM-inspired comparison.

An axial shuttle spin is not tennis topspin. No unobservable horizontal
spin state or fitted Magnus lift is imported from ball sports.
"""
import math
import numpy as np
from . import G,DRAG
from .flight import poly_state
from .perception import AXES,ORIGINS,F


class ShuttleFilter:
    def __init__(self,baseline):
        self.baseline=baseline
        self.origin=ORIGINS.mean(0)
        self.noise=np.diag([.17**2,.17**2,.205**2])
        self.used=0
        self.applied=0

    @staticmethod
    def dynamics(x,dt):
        v=x[3:]
        speed=math.sqrt(v@v)
        a=-DRAG*speed*v
        a[2]-=G
        mid=v+.5*dt*a
        acc=-DRAG*math.sqrt(mid@mid)*mid
        acc[2]-=G
        y=x.copy()
        y[:3]+=dt*mid
        y[3:]+=dt*acc
        return y

    def propagate(self,dt):
        v=self.x[3:]
        speed=max(1.e-7,math.sqrt(v@v))
        jac=-DRAG*(np.eye(3)*speed+np.outer(v,v)/speed)
        transition=np.eye(6)
        transition[:3,3:]=dt*np.eye(3)+.5*dt**2*jac
        transition[3:,3:]+=dt*jac
        self.x=self.dynamics(self.x,dt)
        # Process noise for force mismatch and unmodelled cork oscillation.
        q=.045
        self.cov=transition@self.cov@transition.T+np.diag(
                   [dt**3*q/3+dt*1.e-5]*3+[dt*q]*3)

    def project(self,p):
        """State to mean ray (u,v) and disparity, including its Jacobian."""
        u,v,z=(p-self.origin)@AXES
        dz=F/max(z,.1)
        value=dz*np.array([u,v,self.baseline])
        matrix=np.zeros((3,6))
        matrix[:,:3]=dz*np.array([[1.,0.,-u/z],[0.,1.,-v/z],[0.,0.,-self.baseline/z]])@AXES.T
        return value,matrix

    def correct(self,point):
        observed,_=self.project(point)
        pred,h=self.project(self.x[:3])
        err=observed-pred
        innovation=h@self.cov@h.T+self.noise
        # A long range disparity outlier must not pull the entire flight.
        distance=float(err@np.linalg.solve(innovation,err))
        if distance>120.:return
        noise=self.noise*max(1.,distance/11.3)
        gain=np.linalg.solve(h@self.cov@h.T+noise,h@self.cov).T
        self.x+=gain@err
        left=np.eye(6)-gain@h
        self.cov=left@self.cov@left.T+gain@noise@gain.T
        self.applied+=1

    def step(self,t,x,age):
        """Initialize on 10 confirmed observations. Consume each later fix once."""
        if not self.used:
            pts=x[:10]
            times=t[:10]
            at=times.mean()
            point,vel,_=poly_state(times,pts,at)
            self.x=np.r_[point,vel]
            self.cov=np.diag([.11**2,.015**2,.02**2,2.8**2,.35**2,.5**2])
            self.propagate(times[-1]-at)
            self.used=10
            self.stamp=times[-1]
        for i in range(self.used,len(t)):
            dt=t[i]-self.stamp
            self.propagate(dt)
            self.correct(x[i])
            self.used+=1
            self.stamp=t[i]
        # Extrapolate for latency, preserving the last corrected filter state.
        y=self.dynamics(self.x,age-self.stamp)
        return y[:3],y[3:]
