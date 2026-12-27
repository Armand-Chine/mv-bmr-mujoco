"""Synthetic counterparts to the comparisons in MV-BMR Tables 2–4.

All variants share the same held-out *flights*, with no augmentation of test
data. Generates only a metrics file. Does not write the live receiver weights.
"""
import argparse
import json
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import RESULTS
from .train import block, Early, Late, sample
from .latefit import generate


def inputs(generator, seed, count):
    rng=np.random.default_rng(seed)
    parts=[]
    while sum(len(p[0]) for p in parts)<count:
        if generator is sample:
            x,y,c=generator(rng,3000)[:3]
            # Distances refer to the centre of the rear stereo pair.
            ok=(np.linalg.norm(x[:,:3]-[13.85,0,3.55],axis=1)<=20)
            ok&=(abs(x[:,9])<np.pi*.5)&(abs(x[:,10])<np.pi*.5)
            parts.append((x[ok],y[ok],c[ok]))
        else:
            parts.append(generator(rng,2000))
    return tuple(np.concatenate(a)[:count] for a in zip(*parts))


class Variant(Early):
    """The two feature branches, optionally omitting CSP and/or gating."""
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind in ('no_gate','no_csp_gate'):
            del self.gate
        if kind=='no_csp_gate':
            for name in ('branch','skip','resa','resb'):
                for i in '01':
                    delattr(self,name+i)
            self.hidden=nn.Sequential(block(64,64),block(64,64))

    def forward(self,x):
        if self.kind=='early':
            return super().forward(x)
        x=torch.cat([self.ball(x[:,:6]),self.bat(x[:,6:])],dim=1)
        if self.kind=='no_gate':
            for i in '01':
                a=getattr(self,'branch'+i)(x)
                x=getattr(self,'skip'+i)(x)+a+getattr(self,'resb'+i)(getattr(self,'resa'+i)(a))
        else:
            x=self.hidden(x)
        return self.zone(x),self.cls(x)


class Vector(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.project=block(11,96)
        self.skip=kind=='resnet'
        self.layers=nn.ModuleList(nn.Sequential(block(96,96),block(96,96)) for _ in range(2))
        self.zone=nn.Linear(96,2)
        self.cls=nn.Linear(96,3)

    def forward(self,x):
        x=self.project(x)
        for layer in self.layers:
            x=layer(x)+x if self.skip else layer(x)
        return self.zone(x),self.cls(x)


class Temporal(nn.Module):
    """Compare backbones on identical sufficient statistics in time order."""
    def __init__(self,kind):
        super().__init__()
        self.lstm=kind=='lstm'
        self.body=(nn.LSTM(9,60,batch_first=True) if self.lstm else
                   nn.Sequential(nn.Conv1d(9,64,3,padding=1),nn.GELU(),nn.Conv1d(64,64,3),nn.GELU()))
        self.out=nn.Sequential(nn.Linear(60 if self.lstm else 64,64),nn.GELU(),nn.Linear(64,3))

    def forward(self,x):
        # First 20-point fit, mean/slope/age over prefix, last 20-point fit.
        summary=torch.cat((x[:,10:13],x[:,22:],x[:,9:10]),dim=-1)
        seq=torch.stack([x[:,13:22],F.pad(summary,(0,2)),x[:,:9]],dim=1)
        last=self.body(seq)[0][:,-1] if self.lstm else self.body(seq.transpose(1,2)).squeeze(-1)
        return self.out(last)


def normalize(a,n,device):
    axes=tuple(range(a.ndim-1))
    mu=a[:n].mean(axes)
    sd=a[:n].std(axes)
    return (torch.tensor((a-mu)/sd,dtype=torch.float32,device=device),
            torch.tensor(sd,dtype=torch.float32,device=device))


def timed(model,x):
    """Batch-one PyTorch CPU forward. Excludes transfer, fit and features."""
    x=x[:1].cpu().contiguous()
    model=model.cpu().eval()
    with torch.inference_mode():
        for _ in range(24): model(x)
        times=[]
        for _ in range(201):
            t=time.perf_counter_ns()
            model(x)
            times.append((time.perf_counter_ns()-t)/1e6)
    return np.round(np.percentile(times,[50,95]),5).tolist()


def fit(data,n,epochs,device,seed,kind,modalities='both',augment=False):
    torch.manual_seed(seed)
    early=len(data)==3
    x,sx=normalize(data[0],n,device)
    y,sy=normalize(data[1],n,device)
    if early:
        net=Vector(kind) if kind in ('mlp','resnet') else Variant(kind)
        cls=torch.as_tensor(data[2],device=device,dtype=torch.long)
        if modalities=='ball': x[:,6:]=0
        if modalities=='racket': x[:,:6]=0
        split=n
    else:
        net=Late(25) if kind=='mlp' else Temporal(kind)
        split=n*x.size(1)
        x=x.flatten(0,1)
        y=y.flatten(0,1)
    net.to(device)
    optim=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optim,max(epochs//3,1),2,eta_min=1e-6)
    shuffle=torch.Generator(device=device).manual_seed(seed+37)
    shifts=torch.Generator(device=device).manual_seed(seed+85)
    for epoch in range(epochs):
        for ids in torch.randperm(split,device=device,generator=shuffle).split(1024):
            batch=x[ids]
            target=y[ids]
            if augment:
                # Translate both ball and H=1.2 m label by the same offset.
                # A lateral translation keeps the front/middle/back class.
                dy=.48*(torch.rand(len(batch),device=device,generator=shifts)-.5)
                batch[:,1]+=dy/sx[1]
                target[:,1]+=dy/sy[1]
            if early:
                pred,logits=net(batch)
                ce=F.cross_entropy(logits,cls[ids],reduction='none')
                loss=F.huber_loss(pred,target)+.04*((1-torch.exp(-ce))**2*ce).mean()
            else:
                loss=F.huber_loss(net(batch),target,delta=.38)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        schedule.step()
    net.eval()
    record=dict(seed=seed,model=kind,parameters=sum(p.numel() for p in net.parameters()))
    with torch.inference_mode():
        if early:
            pred,logits=net(x[split:])
            err=((pred-y[split:])*sy).cpu().numpy()*100
            radial=np.linalg.norm(err,axis=1)
            record.update(modalities=modalities,augmentation=augment,
                          xy_mae_cm=np.abs(err).mean(0).astype(float).round(4).tolist(),
                          mean_cm=round(float(radial.mean()),4),
                          p90_cm=round(float(np.percentile(radial,90)),4),
                          inside_R=round(float((radial<=54.25).mean()),5),
                          class_accuracy=round(float((logits.argmax(1)==cls[split:]).float().mean()),5))
        else:
            err=((net(x[split:])-y[split:])*sy).cpu().numpy().reshape(-1,5,3)
            record.update(c_mae_cm=(100*np.abs(err).mean((0,1))).astype(float).round(5).tolist(),
                          c_first20_cm=(100*np.abs(err[:,0]).mean(0)).astype(float).round(5).tolist())
    record['cpu_single_ms_median_p95']=timed(net,x[split:])
    return record


def run(n=5000,test=1000,epochs=140,seed=721394,repeats=3):
    if n<2 or n%1024==1 or (n*5)%1024==1 or min(test,epochs,repeats)<1:
        raise ValueError('Batch normalization requires two or more training examples per batch')
    torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    report=dict(seed=seed,train_flights=n,test_flights=test,epochs=epochs,runs=repeats,
                torch=str(torch.__version__),python=platform.python_version(),training_device=device,
                timing='torch CPU single thread, batch=1, 24 warmups, median and p95 of 201 calls',
                early=[],late=[])
    for name,generator,seed_offset in [('early',sample,0),('late',generate,27365)]:
        data=inputs(generator,seed+seed_offset,n+test)
        options=[('early','ball'),('early','racket'),('early','both'),('early','both',True),
                 ('mlp','both',True),('resnet','both',True),('no_csp_gate','both',True),('no_gate','both',True)]
        if name=='late': options=[('mlp',),('cnn',),('lstm',)]
        for i in range(repeats):
            for args in options:
                entry=fit(data,n,epochs,device,seed+250+i,*args)
                report[name].append(entry)
                print(name,i,args,entry.get('mean_cm',entry.get('c_mae_cm')),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=140)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--train',type=int,default=5000)
    parser.add_argument('--test',type=int,default=1000)
    opts=parser.parse_args()
    res=run(n=opts.train,test=opts.test,epochs=opts.epochs,repeats=opts.repeats)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/'ablation.json').write_text(json.dumps(res,indent=2,allow_nan=False),encoding='utf8')
