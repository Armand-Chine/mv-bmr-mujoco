"""Compact NumPy inference for trained CSP/SEPNet and late trajectory MLP."""
import numpy as np
from . import PACKAGE


def gelu(x):
    return .5*x*(1+np.tanh(.79788456*(x+.044715*x*x*x)))


class Networks:
    def __init__(self, path=PACKAGE/'weights.npz'):
        with np.load(path,allow_pickle=False) as archive:
            self.w=dict(archive)
        self.late_features=len(self.w['t_mu'])

    def linear(self, name, x):
        return self.w[name+'W']@x+self.w[name+'b']

    def zone(self, shuttle, imu):
        """Input pre-contact (p,v) and (racket velocity,pitch,yaw) in SI."""
        x=(np.concatenate((shuttle,imu))-self.w['z_mu'])/self.w['z_std']
        def f(key,x): return gelu(self.linear(key,x))
        x=np.concatenate((f('ball',x[:6]),f('bat',x[6:])))
        for i in ('0','1'):
            a=f('branch'+i,x)
            x=f('skip'+i,x)+a+f('resb'+i,f('resa'+i,a))
        x=x/(1+np.exp(-np.clip(self.linear('gate',x),-40,40)))
        zone=self.linear('zone',x)*self.w['zone_std']+self.w['zone_mu']
        return zone,int(np.argmax(self.linear('cls',x)))

    def coefficients(self, features):
        x=(features-self.w['t_mu'])/self.w['t_std']
        for key in ('hidden1','hidden2','hidden3'):
            x=gelu(self.linear(key,x))
        return self.linear('output',x)*self.w['coef_std']+self.w['coef_mu']
