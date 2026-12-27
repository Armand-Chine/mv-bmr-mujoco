"""Train MV-BMR approximations from independent synthetic flights.

Run python -m mvbmr.train. No manufacturer weights or recorded rallies are used.
"""
import json
import time

import numpy as np
import torch
from torch import nn

from . import COR, DRAG, G, PACKAGE, RESULTS, TERMINAL
from .networks import Networks

SEED=5949


def sample(rng,n):
    # Impact of an incoming shuttle on a moving face. These inputs precede flight.
    p=rng.uniform([-4.8,-2.35,1.15],[-1.55,2.35,1.9],(n,3))
    incoming=rng.uniform([-6.5,-2.1,-7.3],[-1.,2.1,1.0],(n,3))
    v=rng.uniform([4.3,-6.3,2.1],[24.,6.3,15.],(n,3))
    drag=rng.uniform(.91,1.10,(n,1))*DRAG
    face=v-incoming
    face/=np.linalg.norm(face,axis=1,keepdims=True)
    e=rng.normal(COR,.013,(n,1))
    speed=((v+e*incoming)*face).sum(axis=1,keepdims=True)/(1+e)
    tangential=rng.normal(0,.23,size=face.shape)
    bat=face*speed+tangential-(tangential*face).sum(axis=1,keepdims=True)*face
    imu=np.c_[bat,np.arcsin(face[:,2]),np.arctan2(face[:,1],face[:,0])]
    imu+=rng.normal(size=imu.shape)*[.09,.09,.09,.007,.007]
    before=np.c_[p,incoming]+rng.normal(size=(n,6))*[.024,.008,.009,.41,.15,.14]
    inp=np.c_[before,imu]
    zone=np.zeros((n,2))
    land=zone.copy()
    steps=340
    tr=np.empty((steps,n,3),dtype=np.float32)
    end=np.full(n,steps)
    for k in range(steps):
        last=p
        dt=1/160
        a=-drag*np.linalg.norm(v,axis=1,keepdims=True)*v-[0,0,G]
        mid=v+a*dt*.5
        v=v-dt*(drag*np.linalg.norm(mid,axis=1,keepdims=True)*mid+[0,0,G])
        p=p+dt*mid
        tr[k]=p
        for h,label in [(1.2,zone),(0,land)]:
            hit=(last[:,2]>=h)&(p[:,2]<h)
            t=(h-last[hit,2:])/(last[hit,2:]-p[hit,2:])
            label[hit]=last[hit,:2]+t*(p[hit,:2]-last[hit,:2])
            if h==0: end[hit]=k
    good=(zone[:,0]>.45)&(land[:,0]>0)&(land[:,0]<7.)&(abs(land[:,1])<3.25)&(end<steps)
    return inp[good],zone[good],np.digitize(land[good,0],[2.23,4.47]),tr[:,good],end[good]


def dataset(n):
    rng=np.random.default_rng(SEED)
    batches=[]
    while sum(len(b[0]) for b in batches)<n:
        batches.append(sample(rng,5000))
    X,z,cls,tr,end=[np.concatenate(items,axis=int(k==3))[:,:n] if k==3
                    else np.concatenate(items)[:n] for k,items in enumerate(zip(*batches))]
    # Whole-flight least-squares labels for Eq. 4-6, fitting each sequence
    # at 64 uniformly spaced samples up to ground contact.
    u=np.linspace(0,1,64)
    idx=np.rint(end[:,None]*u).astype(int)
    y=tr[idx,np.arange(n)[:,None]].astype(float)
    t=(idx+1)/160
    y[:,:,2]+=TERMINAL*t
    c=np.zeros((n,3))
    for k in (0,2):
        low=np.full(n,.12)
        high=np.full(n,6.)
        obs=y[:,:,k]
        mean=obs.mean(axis=1)
        centered=obs-mean[:,None]
        def score(rate):
            basis=np.exp(-rate[:,None]*t)
            avg=basis.mean(axis=1)
            basis-=avg[:,None]
            num=(centered*basis).sum(axis=1)
            slope=num/(basis*basis).sum(axis=1)
            return num*slope,mean-slope*avg
        for _ in range(16):
            a=low+(high-low)/3
            b=high-(high-low)/3
            mask=score(a)[0]<score(b)[0]
            low[mask]=a[mask]
            high[~mask]=b[~mask]
        c[:,k]=score((low+high)/2)[1]
    A=np.stack((np.exp(-2*t),t,np.ones_like(t)),axis=2)
    c[:,1]=(np.linalg.pinv(A)@y[:,:,1,None])[:,2,0]

    # Recent polynomial states from noisy, monocular-depth-dependent samples.
    feats=[]
    tt=np.arange(-19,1)/160
    pinv=np.linalg.pinv(np.c_[np.ones(20),tt,.5*tt*tt])
    for k in range(5):
        age=20+(rng.uniform(size=n)*(end-32)*(k/4)).astype(int)
        ii=age[:,None]-np.arange(20,0,-1)
        obs=tr[ii,np.arange(n)[:,None]].astype(float)
        sd=(10.8-obs[:,:,0:1])**2*[.000111,.000022,.000024]
        obs+=rng.normal(size=obs.shape)*sd
        state=(pinv@obs).reshape(n,9)
        feats.append(np.c_[state,age/160,obs.mean(axis=1)])
    return X,z,cls,np.stack(feats,axis=1),c


def block(i,j):
    return nn.Sequential(nn.Linear(i,j),nn.BatchNorm1d(j),
                         nn.GELU(approximate='tanh'),nn.Dropout(.025))


class Early(nn.Module):
    def __init__(self):
        super().__init__()
        self.ball=block(6,32)
        self.bat=block(5,32)
        for i in ('0','1'):
            for name in ('branch','skip','resa','resb'):
                setattr(self,name+i,block(64,64))
        self.gate=nn.Linear(64,64)
        self.zone=nn.Linear(64,2)
        self.cls=nn.Linear(64,3)

    def forward(self,x):
        x=torch.cat((self.ball(x[:,:6]),self.bat(x[:,6:])),dim=1)
        for i in ('0','1'):
            a=getattr(self,'branch'+i)(x)
            x=getattr(self,'skip'+i)(x)+a+getattr(self,'resb'+i)(getattr(self,'resa'+i)(a))
        x=x*torch.sigmoid(self.gate(x))
        return self.zone(x),self.cls(x)


class Late(nn.Module):
    def __init__(self,inputs=13):
        super().__init__()
        self.hidden1=nn.Linear(inputs,96)
        self.hidden2=nn.Linear(96,96)
        self.hidden3=nn.Linear(96,64)
        self.output=nn.Linear(64,3)

    def forward(self,x):
        for layer in (self.hidden1,self.hidden2,self.hidden3):
            x=nn.functional.gelu(layer(x),approximate='tanh')
        return self.output(x)


def export(model,weights):
    for key,layer in model.eval().named_children():
        if isinstance(layer,nn.Sequential):
            layer=nn.utils.fuse_linear_bn_eval(layer[0],layer[1])
        weights[key+'W']=layer.weight.detach().cpu().numpy().astype(float)
        weights[key+'b']=layer.bias.detach().cpu().numpy().astype(float)


def train(n=16000,epochs=140):
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    start=time.perf_counter()
    X,z,cls,F,c=dataset(n)
    split=int(n*.85)
    weights={}
    def tensor(x,name):
        axes=tuple(range(x.ndim-1))
        m=weights[name+'_mu']=x[:split].mean(axis=axes)
        s=weights[name+'_std']=x[:split].std(axis=axes)
        return torch.tensor((x-m)/s,dtype=torch.float32,device=device)
    xs,ys=tensor(X,'z'),tensor(z,'zone')
    fs,cs=tensor(F,'t'),tensor(c,'coef')
    labels=torch.tensor(cls,dtype=torch.long,device=device)
    print(f'Synthetic distribution {split} train, {n-split} held out, {time.perf_counter()-start:.1f}s')
    for model in (Early(),Late()):
        early=isinstance(model,Early)
        model.to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        schedule=torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,max(1,epochs//3),2,eta_min=1e-6)
        for epoch in range(epochs):
            model.train()
            for ids in torch.randperm(split,device=device).split(1024):
                if early:
                    pred,logits=model(xs[ids])
                    ce=nn.functional.cross_entropy(logits,labels[ids],reduction='none')
                    loss=nn.functional.huber_loss(pred,ys[ids])+.04*((1-torch.exp(-ce))**2*ce).mean()
                else:
                    inds=torch.randint(5,(len(ids),),device=device)
                    loss=nn.functional.huber_loss(model(fs[ids,inds]),cs[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            schedule.step()
            if epoch%25==0 or epoch==epochs-1:
                with torch.no_grad():
                    model.eval()
                    if early:
                        y,l=model(xs[split:])
                        score=np.linalg.norm((y-ys[split:]).cpu().numpy()*weights['zone_std'],axis=1).mean()
                    else:
                        score=np.abs((model(fs[split:])-cs[split:,None]).cpu().numpy()*weights['coef_std']).mean()
                    print(type(model).__name__,epoch,round(score,4),round(time.perf_counter()-start,1))
        export(model,weights)
    np.savez_compressed(PACKAGE/'weights.npz',**weights)
    net=Networks()
    res=[net.zone(x[:6],x[6:]) for x in X[split:]]
    early_error=np.linalg.norm(np.asarray([r[0] for r in res])-z[split:],axis=1)
    pred=np.array([[net.coefficients(row) for row in f] for f in F[split:]])
    report=dict(seed=SEED,train=split,test=n-split,epochs=epochs,zone_mean_m=float(early_error.mean()),
                zone_p90_m=float(np.percentile(early_error,90)),
                area_accuracy=float((np.array([r[1] for r in res])==cls[split:]).mean()),
                coefficient_mae_m=np.abs(pred-c[split:,None]).mean(axis=(0,1)).tolist())
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/'training.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flights', type=int, default=16000)
    parser.add_argument('--epochs', type=int, default=140)
    args = parser.parse_args()
    if args.flights < 40 or int(.85 * args.flights) % 1024 == 1 or args.epochs < 1:
        parser.error('Use at least 40 flights, avoid singleton final training batches, and train for at least one epoch.')
    train(n=args.flights, epochs=args.epochs)
