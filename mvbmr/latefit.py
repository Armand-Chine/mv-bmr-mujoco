"""Supervise the MLP on the intercept part of independent synthetic flights.

Only this offline script has access to the end of a trajectory. At inference
the MLP serves three scalar asymptotes. The other coefficients still come
from the observed prefix using Eqs. (4)–(6).
"""
import argparse
import json
import time

import numpy as np
import torch

from . import G,DRAG,TERMINAL,PACKAGE,RESULTS
from .train import Late,export

SEED=58929


def inverse_asymptote(t,y,stop,end):
    """Find c which gives the observed prefix the correct extrapolated end.

    Solve a,b by least squares for each candidate c exactly as in prediction.
    This is an offline label for c, never passed to the running predictor.
    """
    mu=t.mean(axis=1)
    dt=t-mu[:,None]
    grad=dt/(dt*dt).sum(1)[:,None]
    lo=end+.01
    hi=end+25.
    for _ in range(14):
        c=.5*(lo+hi)
        delta=np.maximum(1.e-8,c[:,None]-y)
        l=np.log(delta)
        b=(grad*l).sum(1)
        a=np.exp(l.mean(1)-b*mu)
        for _ in range(2):
            e=np.exp(b[:,None]*t)
            r=delta-a[:,None]*e
            j=t*e*a[:,None]
            aa=(e*e).sum(1)
            ab=(e*j).sum(1)
            bb=(j*j).sum(1)
            u=(e*r).sum(1)
            v=(j*r).sum(1)
            determinant=np.maximum(aa*bb-ab*ab,1.e-12)
            a+=(bb*u-ab*v)/determinant
            b=np.clip(b+(aa*v-ab*u)/determinant,-12,-.02)
        projection=c-a*np.exp(b*stop)
        short=projection<end
        lo=np.where(short,c,lo)
        hi=np.where(short,hi,c)
    return (lo+hi)*.5


def label(t,y,T,Y):
    c=np.empty_like(Y)
    c[:,0]=inverse_asymptote(t,y[:,:,0],T,Y[:,0])
    c[:,2]=inverse_asymptote(t,y[:,:,2]+TERMINAL*t,T,Y[:,2]+TERMINAL*T)
    # Linear in c2. Solve once for c2=0 then for the unit offset response.
    X=np.stack([np.exp(-2*t),t],axis=-1)
    row=np.stack([np.exp(-2*T),T],axis=1)
    weight=(row[:,None,:]@np.linalg.pinv(X))[:,0,:]
    c[:,1]=(Y[:,1]-(weight*y[:,:,1]).sum(1))/(1.-weight.sum(1))
    return c


def features(t,y):
    def quad(dt,x):
        A=np.stack((np.ones_like(dt),dt,.5*dt*dt),axis=2)
        return (np.linalg.pinv(A)@x).reshape(len(t),9)
    dt=t-t.mean(1,keepdims=True)
    slope=(dt[:,:,None]*y).sum(1)/(dt*dt).sum(1,keepdims=True)
    return np.c_[quad(t[:,-20:]-t[:,[-1]],y[:,-20:]),t[:,-1],y[:,-20:].mean(1),
                 quad(t[:,:20],y[:,:20]),slope]


def generate(rng,n,narrow=False):
    """Sample launch states directly. No recorded evaluation feed is loaded."""
    p=rng.uniform([-4.95,-2.13,1.17],[-1.33,2.13,1.92],(n,3))
    v=rng.uniform([4.,-5.7,2.9],[25.,5.7,15.],(n,3))
    fast=rng.random(n)<.39
    v[fast,2]=rng.uniform(3.1,6.5,fast.sum())
    p[fast,2]=rng.uniform(1.34,1.66,fast.sum())
    drag=rng.uniform(.92,1.08,(n,1))*DRAG
    wind=np.c_[rng.normal(0,.08,(n,2)),np.zeros(n)]
    # Most trials are indoors with no wind.
    wind[rng.random(n)<.7]=0
    dt=1/160
    sequence=np.empty((n,336,3),np.float32)
    length=np.zeros(n,dtype=int)
    height=rng.uniform(1.10,1.80,n) if narrow else rng.uniform(1.36,1.58,n)
    gravity=np.array([0.,0.,-G])
    for j in range(sequence.shape[1]):
        relative=v-wind
        mid=v+dt*.5*(gravity-drag*np.linalg.norm(relative,axis=1,keepdims=True)*relative)
        relative=mid-wind
        v+=dt*(gravity-drag*np.linalg.norm(relative,axis=1,keepdims=True)*relative)
        p+=dt*mid
        sequence[:,j]=p
        ready=(length==0)&(p[:,2]<=height)&(v[:,2]<-1.)
        length[ready]=j+1
    valid=(length>=62)&(length<333)
    end=sequence[np.arange(n),np.maximum(0,length-1)]
    valid&=(end[:,0]>.36)&(end[:,0]<6.78)&(abs(end[:,1])<2.95)
    n=int(valid.sum())
    length=length[valid]
    flight=sequence[valid].astype(float)
    stop=length*dt
    terminal=end[valid].astype(float)
    if narrow:
        from .depth_train import prefixes
        return prefixes(rng,flight,length,terminal)
    # Range-dependent pixel errors and a short interval of correlated bias
    # when the feathers overlap the cork at low elevation.
    times=np.broadcast_to(np.arange(1,337)*dt,(n,336))
    jitter=rng.uniform(-.0021,.0021,(n,1))
    noise=rng.uniform(.09,.35,(n,1,1))*(13.85-flight[:,:,0:1])**2*[.00034,.000060,.000065]
    obs=flight+rng.normal(size=flight.shape)*noise
    width=rng.uniform(.027,.094,(n,1))
    bias=rng.normal(0,[.045,.008,.008],(n,3))
    center=rng.random((n,1))*stop[:,None]
    bias[rng.random(n)<.62]=0.
    obs+=np.exp(-.5*((times-center)/width)**2)[:,:,None]*bias[:,None,:]
    result=[]
    for k in range(5):
        # The target refers to the clean prefix. The features use only noisy
        # observations from a fixed or randomly chosen observed time window.
        size=20+((length-28)*((k-1+rng.random(n))/4 if k else 0)).astype(int)
        ids=np.arange(n)[:,None]
        prefix=np.rint(np.linspace(0,size-1,24).T).astype(int)
        y=flight[ids,prefix]
        t=(1.+prefix)*dt
        c=label(t,y,stop,terminal)
        # Compute sufficient statistics over the prefix in a rectangular
        # array with masked weights. First/last 20 fits are exact.
        first=np.arange(20)[None,:]+np.zeros((n,1),int)
        latest=size[:,None]-20+first
        index=np.c_[first,latest]
        f=features(times[ids,index]+jitter,obs[ids,index])
        tc=(times-(size[:,None]+1)*dt*.5)*(np.arange(336)<size[:,None])
        f[:,-3:]=(tc[:,:,None]*obs).sum(1)/(tc*tc).sum(1,keepdims=True)
        result.append((f,c))
    return tuple(np.stack(columns,axis=1) for columns in zip(*result))


def train(n=34500,epochs=108,name='weights',narrow=False):
    start=time.perf_counter()
    rng=np.random.default_rng(SEED)
    batches=[]
    while sum(len(b[0]) for b in batches)<n:
        batches.append(generate(rng,2500,narrow))
    inputs,targets=(np.concatenate(column)[:n] for column in zip(*batches))
    split=int(n*.86)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    with np.load(PACKAGE/'weights.npz') as old:
        weights=dict(old)
    def convert(data,key):
        mean=weights[key+'_mu']=data[:split].mean((0,1))
        std=weights[key+'_std']=data[:split].std((0,1))
        return torch.tensor((data-mean)/std,device=device,dtype=torch.float32)
    x=convert(inputs,'t')
    y=convert(targets,'coef')
    net=Late(25).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,max(1,epochs//3),2,eta_min=1e-6)
    print('flights',n,'data generated',round(time.perf_counter()-start,1),flush=True)
    for k in range(epochs):
        net.train()
        for idx in torch.randperm(split*5,device=device).split(1024):
            pred=net(x[:split].reshape(-1,25)[idx])
            loss=torch.nn.functional.huber_loss(pred,y[:split].reshape(-1,3)[idx],delta=.38)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        if k%15==0 or k==epochs-1:
            net.eval()
            with torch.no_grad():
                error=np.abs((net(x[split:])-y[split:]).cpu().numpy()*weights['coef_std'])
                print(k+1,error.mean((0,1)).round(4),round(time.perf_counter()-start,1),flush=True)
    export(net,weights)
    np.savez_compressed(PACKAGE/(name+'.npz'),**weights)
    stats=dict(epochs=epochs,seed=SEED,train=split,test=n-split,prefixes_per_flight=5,
               inputs=25,coefficient_mae_m=error.mean((0,1)).tolist())
    RESULTS.mkdir(exist_ok=True)
    label='narrow_training.json' if narrow else 'late_training.json'
    (RESULTS/label).write_text(json.dumps(stats,indent=2),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--flights',type=int,default=34500)
    parser.add_argument('--narrow',action='store_true',help='train from disparity-noisy narrow rig prefixes')
    parser.add_argument('--epochs',type=int,default=108)
    args=parser.parse_args()
    if args.flights<40 or args.epochs<1 or int(args.flights*.86)*5%1024==1:
        parser.error('Invalid flight or epoch count, or singleton final training batch.')
    name='weights_narrow' if args.narrow else 'weights'
    train(n=args.flights,epochs=args.epochs,name=name,narrow=args.narrow)
