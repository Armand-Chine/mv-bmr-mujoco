"""Run an observation-driven continuous rally in an independent MuJoCo scene."""
from dataclasses import dataclass,asdict,field
from collections import deque
import json
import time
import platform
import hashlib
import math
from functools import lru_cache

import numpy as np
import mujoco as mj

from . import HOME,RESULTS,DRAG,COR,PACKAGE
from .scene import model,READY,BASELINE
from .physics import aero,contact,net_crossing,HandleIMU,Opponent,Feed
from .perception import GeometricCamera,triangulate
from .drive import Odometry,ArmServo
from .player import Player
from .robot import Robot

NINE=[Feed(x,y) for x,y in [(3.45,0),(1.85,1.85),(5.15,-1.85),(3.45,1.9),
                              (1.85,-1.85),(5.15,1.85),(1.85,0),(3.45,-1.9),(5.15,0)]]


class AllCourt(list):
    """Unchosen opponent strokes. No random numbers are drawn at construction.

    The partner samples one unused sector of each set of nine in response
    to its current incoming flight. The position and pace are always fresh.
    Only earlier intentions, never the receiver's state, affect the draw.
    """
    def __init__(self,n):
        super().__init__([None]*n)

    @staticmethod
    def choose(rng,previous):
        def bin_of(f):
            return (int(f.x/(6.7/3)),int((f.y+2.59)/(5.18/3)))
        used={bin_of(f) for f in previous[len(previous)//9*9:]}
        candidates=[(i,j) for i in range(3) for j in range(3) if (i,j) not in used]
        a,b=bin_of(previous[-1]) if previous else (1,1)
        # Encourage long diagonal rallies without committing to a route.
        weights=np.array([1.+(i-a)**2+(j-b)**2 for i,j in candidates])
        i,j=candidates[rng.choice(len(candidates),p=weights/weights.sum())]
        x=rng.uniform(*((1.14,1.69),(3.10,3.76),(5.30,5.84))[i])
        y=rng.uniform(-.37,.37) if j==1 else (j-1)*rng.uniform(1.86,2.25)
        if i==0:lift=rng.uniform(8.65,10.15)
        elif i==2:lift=rng.uniform(10.25,12.95)
        elif j==1:lift=rng.uniform(5.40,6.75)
        elif rng.random()<.36:lift=rng.uniform(6.12,7.10)
        else:lift=rng.uniform(8.05,9.6)
        return Feed(x,y,lift)


def program(name,n,seed):
    """An opponent's drill, never provided to the receiving robot."""
    if n<=0: raise ValueError('Need a positive number of incoming shots')
    if name=='allcourt': return AllCourt(n)
    rng=np.random.default_rng(seed)
    if name=='open':
        # Unmade decisions. The partner samples only after 16 observations of
        # the current incoming flight, including on the initial toss.
        return [None]*n
    if name=='nine':
        return [NINE[i%9] for i in range(n)]
    if name=='edges':
        # Compare near-net pickups, full-length diagonals and the middle
        # corridors. These are the partner's intended 1.5 m crossings.
        route=[(.97,-2.24,9.05),(5.75,2.24,12.65),(3.35,-2.24,8.75),
               (.97,2.24,9.05),(5.75,-2.24,12.65),(3.35,2.24,8.75),
               (.97,0.,8.75),(5.75,0.,11.8),(3.35,0.,6.1)]
        return [Feed(*(route[i%9]+rng.uniform([-.06,-.05,-.16],[.06,.05,.16]))) for i in range(n)]
    if name=='drives':
        # Faster balls close to the singles lines. Compare how much of
        # the interception is done by the base and by the arm.
        route=[(2.15,-2.24,5.88),(5.62,2.22,8.63),(3.34,-2.24,6.26),
               (2.15,2.24,5.88),(5.62,-2.22,8.63),(3.34,2.24,6.26),
               (1.53,0.,6.40),(5.62,0.,7.45),(3.36,0.,5.30)]
        return [Feed(*(route[i%9]+rng.uniform([-.06,-.05,-.16],[.06,.05,.16]))) for i in range(n)]
    if name=='short':
        return [Feed(rng.uniform(2.55,4.4),rng.uniform(-1.2,1.2),rng.uniform(3.7,6.1))
                for _ in range(n)]
    if name=='tempo':
        # A lower trajectory than the mixed and corners programmes.
        # Consecutive shots place different demands on stance and reach.
        route=[(3.45,1.88,5.90),(1.86,-1.81,7.55),(5.05,1.87,8.10),
               (1.83,1.83,7.48),(5.13,-1.88,8.41),(3.52,-1.80,5.57),
               (5.24,0.,7.55),(1.92,0.,5.85),(3.57,.20,4.30)]
        return [Feed(*(route[i%9]+rng.uniform([-.08,-.07,-.13],[.08,.07,.13]))) for i in range(n)]
    if name=='mixed':
        # Nine different court cells per block, varying height, pace and order.
        # Wide clears, shorter drives and diagonal returns share one shuttle.
        feeds=[]
        while len(feeds)<n:
            order=rng.permutation(9)
            for k in order:
                i,j=divmod(int(k),3)
                x=(1.9,3.58,5.43)[i]+rng.uniform(-.22,.22)
                y=(j-1)*1.94+rng.uniform(-.22,.22)
                if i==1 and j==1: lift=rng.uniform(4.4,6.3)
                elif i==1 or j==1: lift=rng.uniform(8.45,10.3)
                else: lift=rng.uniform(11.1,12.9)
                feeds.append(Feed(x,y,lift))
        return feeds[:n]
    if name=='corners':
        feeds=[Feed(x,y,13.4) for x,y in
               [(1.53,2.25),(5.86,-2.22),(1.54,-2.24),(5.88,2.24)]]
        return [feeds[i%4] for i in range(n)]
    raise ValueError(name)


def draw_feed(rng):
    """Online opposition play, independent of the receiver's internal state."""
    # Mix flatter central drives with lifts stretching around the sidelines.
    if rng.random()<.22:
        return Feed(*rng.uniform([2.61,-1.27,4.5],[4.35,1.27,6.55]))
    x,y=rng.uniform([1.46,-2.28],[5.89,2.28])
    distance=math.hypot(x-3.35,y)
    lift=5.35+.94*distance+.39*max(0.,x-3.35)+rng.uniform(.05,3.44)
    return Feed(x,y,lift)


@dataclass
class Settings:
    seed:int=45
    mode:str='paper'
    early:bool=True
    return_home:bool=True
    home:tuple=HOME
    lift:float=12.
    placement:str='fixed'
    drag:float=DRAG
    restitution:float=COR
    wind:tuple=(0.,0.,0.)
    latency:int=4
    jitter:int=0
    noise:float=.16
    drop:float=.002
    vision:str='projected'
    timing:str='fixed'
    baseline:float=BASELINE
    robust_depth:bool=False
    narrow_net:bool=False
    marker_interval:int=2
    post_ms:int=650
    control_ms:int=4
    solver_ms:int=8
    height_mode:str='adaptive'
    partner:str='tracking'
    swing:str='linear'
    inference_ms:int=0
    imu_ms:int=3
    stability:bool=True
    opening:str='standard'
    landing_test:bool=False
    controller:str='nmpc'
    camera_hz:int=160
    boundary_guard:bool=False
    tuned_home:bool=False
    impact_monitor:bool=False
    stretch:bool=False

    def __post_init__(self):
        if self.stretch and not self.boundary_guard: raise ValueError('Reaching requires boundary braking')
        if self.controller not in ('nmpc','progressive') or self.camera_hz not in (100,160):
            raise ValueError('Unknown controller or camera rate')
        if self.controller=='progressive' and (self.early or self.mode not in ('physics','ekf') or self.solver_ms):
            raise ValueError('Progressive control requires aerodynamic prediction, no early network and no NMPC delay')
        if self.height_mode not in ('compact','adaptive'): raise ValueError('Unknown height selector')
        if self.partner not in ('tracking','single'): raise ValueError('Unknown player tracker')
        if self.swing not in ('linear','pivot'): raise ValueError('Unknown player swing')
        if min(self.imu_ms,self.inference_ms)<0: raise ValueError('Invalid IMU or processing latency')
        if self.opening not in ('standard','random'): raise ValueError('Unknown initial toss')
        if self.mode not in ('paper','physics','hybrid','ekf') or self.placement not in ('fixed','varied'):
            raise ValueError('Unknown prediction or return strategy')
        if self.vision != 'projected': raise ValueError('Only projected stereo is included')
        if self.timing not in ('fixed','measured'):
            raise ValueError('Unknown timing model')
        if not .10<=self.baseline<=4:
            raise ValueError('Stereo baseline outside 0.10 to 4 metres')
        if self.narrow_net and not self.robust_depth:
            raise ValueError('Narrow-network features require robust inverse depths')
        if len(self.home)!=2 or not (.62<=self.home[0]<=6.19 and abs(self.home[1])<=2.5):
            raise ValueError('Home is outside the chassis workspace')
        if not (0<=self.drop<=1) or min(self.latency,self.jitter,self.solver_ms,self.post_ms,
                                          self.noise)<0:
            raise ValueError('Invalid sensor parameters')
        if self.marker_interval<1 or self.control_ms<1 or self.seed<0:
            raise ValueError('Invalid timing or seed')
        if not (.0<self.restitution<=1. and self.drag>0 and self.lift>=4.5 and len(self.wind)==3):
            raise ValueError('Invalid flight parameters')


def narrow_options():
    return dict(baseline=.17,robust_depth=True,narrow_net=True)


def progressive_options(cadence):
    """Alternate controller on our five-axis model. Leave MV-BMR untouched."""
    if cadence not in (100,160): raise ValueError('Only 100 or 160 Hz supported')
    return dict(controller='progressive',mode='ekf' if cadence==100 else 'physics',
                early=False,solver_ms=0,camera_hz=cadence,control_ms=10 if cadence==100 else 4)


@lru_cache(maxsize=8)
def provenance(learned,narrow_net=False):
    import cv2
    names=['weights_narrow.npz' if narrow_net else 'weights.npz'] if learned else []
    return dict(python=platform.python_version(),mujoco=mj.__version__,numpy=np.__version__,
                opencv=cv2.__version__,models={f:hashlib.sha256((PACKAGE/f).read_bytes()).hexdigest()
                                               for f in names})


@dataclass
class Result:
    config:Settings
    feeds:list
    frames:list=field(default_factory=list)
    events:list=field(default_factory=list)
    net:list=field(default_factory=list)
    diagnostics:dict=field(default_factory=dict)
    status:str='timeout'

    def arrays(self):
        keys=['ms','a','xyz','quat','phase','hits','goal','local','speed','commands','tip','face','arm_ref']
        return dict(zip(keys,map(np.array,zip(*self.frames))))

    def save(self,path,sidecar=True):
        path.parent.mkdir(exist_ok=True,parents=True)
        obj=dict(config=asdict(self.config),feeds=[asdict(x) if x is not None else None for x in self.feeds],status=self.status,
                 events=[asdict(x) for x in self.events],net=self.net,**self.diagnostics)
        def convert(x):
            if isinstance(x,np.ndarray): return x.tolist()
            if isinstance(x,np.generic): return x.item()
            raise TypeError(type(x))
        body=json.dumps(obj,indent=2,default=convert,allow_nan=False)
        if sidecar: path.with_suffix('.json').write_text(body,encoding='utf8')
        np.savez_compressed(path.with_suffix('.npz'),meta=body,**self.arrays())


def simulate(feeds,config=None,verbose=False,camera=None,hook=None,record=True,probe=None):
    cfg=config or Settings()
    if cfg.landing_test and len(feeds)!=1: raise ValueError('Landing test requires exactly one feed')
    m=model(cfg.baseline)
    d=mj.MjData(m)
    d.qpos[:2]=cfg.home
    d.qpos[7:12]=READY
    d.qpos[20:23]=[-1.5,0.,2.33]
    d.qvel[19:22]=[-4.3,0.,-.45]
    if cfg.opening=='random':
        # Preparatory toss across to the human. This RNG is independent of
        # both the opponent's shot selection and all sensor noise streams.
        toss=np.random.default_rng(np.random.SeedSequence([cfg.seed,80315]))
        d.qpos[20:23]=toss.uniform([-1.43,-.38,2.24],[-1.18,.38,2.40])
        d.qvel[19:22]=toss.uniform([-5.15,-.7,-.77],[-3.65,.7,-.24])
    d.qpos[23:27]=[1,0,0,0]
    mj.mj_forward(m,d)
    robot=Robot(cfg.home,cfg.mode,cfg.early,cfg.return_home,cfg.lift,cfg.control_ms,cfg.solver_ms,
                cfg.placement,cfg.height_mode,cfg.baseline,cfg.robust_depth,cfg.narrow_net,cfg.controller,
                cfg.boundary_guard,cfg.stretch)
    robot.motion.use_measured_time=cfg.timing=='measured'
    robot.drive.stability=cfg.stability
    if cfg.tuned_home:
        # Chosen on 32 separate chassis trials, then tested on 72 fresh
        # starts. Only the RECENTER speed envelope uses these parameters.
        robot.drive.return_accel=5.9
        robot.drive.return_damping=.32
    opponent=Opponent(cfg.swing)
    figure=Player()
    arm=ArmServo(m)
    seed=np.random.SeedSequence(cfg.seed)
    vision_rng,imu_rng,delay_rng,odom_rng,player_rng=map(np.random.default_rng,seed.spawn(5))
    partner_rng=np.random.default_rng(seed.spawn(1)[0])
    tactics_rng=np.random.default_rng(seed.spawn(1)[0])
    odometry=Odometry(odom_rng)
    if camera is None:
        camera=GeometricCamera(vision_rng,cfg.noise,cfg.drop,cfg.marker_interval,cfg.baseline,cfg.robust_depth)
    imu=HandleIMU(imu_rng,cfg.swing=='pivot')
    queue=deque()
    imu_queue=deque([(k,np.zeros(5)) for k in range(-cfg.imu_ms,0)])
    result=Result(cfg,list(feeds))
    decisions=[]
    bat_motion=[]
    result.diagnostics['versions']=provenance(robot.nets is not None,cfg.narrow_net)
    wind=np.array(cfg.wind)
    last=-1000
    shutter=0
    side='player'
    next_feed=0
    def choose_for_partner(stamp,count):
        if count!=16 or result.feeds[next_feed] is not None:
            raise RuntimeError('Invalid online shot selection')
        selected=(feeds.choose(tactics_rng,result.feeds[:next_feed])
                  if isinstance(feeds,AllCourt) else draw_feed(tactics_rng))
        result.feeds[next_feed]=selected
        decisions.append(dict(shot=next_feed+1,ms=round(stamp*1000),observations=count))
        return selected

    old=d.qpos[20:23].copy()
    stamp=time.perf_counter()
    opponent_miss=False
    min_dist=99.
    vision_errors=[]
    inertial_errors=[]
    timings=[]
    captures=[]
    skipped=[]
    busy_until=0
    collisions={}
    arms={m.body(name).id:name for name in
          ('shoulder','upper_arm','elbow','forearm','wrist_pitch','wrist_roll','racket')}
    end_at=None
    ground=m.geom('floor').id
    ball_geoms={m.geom('cork').id,m.geom('skirt_collision').id}
    try:
        for t in range(5000+5000*len(feeds)):
            sec=t*.001
            p=d.qpos[20:23]
            v=d.qvel[19:22]
            if cfg.landing_test and side=='player' and len(result.events)==2:
                opponent.lower_racket(sec)
            opponent.step(sec,d)
            closing=round(shutter*1000/cfg.camera_hz)
            if record and (t%5==0 or t==closing):
                figure.pose(d,sec,opponent)
            # Synchronize all sites and the mass factorization before sensing
            # or applying impulses. No plant object is passed into Robot.
            mj.mj_step1(m,d)
            # Diagnostic only. Do not send contact data to the receiver.
            for c in d.contact:
                if c.dist>=-.0005: continue
                i,j=m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]
                if i in arms and j in arms:
                    pair='-'.join(sorted((arms[i],arms[j])))
                    entry=collisions.setdefault(pair,dict(first=t,last=-1,ticks=0,max_mm=0.))
                    entry['ticks']+=int(entry['last']!=t)
                    entry.update(last=t,max_mm=max(entry['max_mm'],-1000*float(c.dist)))
            if (end_at is None and side=='player' and opponent.start is None and next_feed<len(feeds)
                    and not opponent_miss and t%10==0):
                chosen=result.feeds[next_feed]
                decision=opponent.observe(sec,p,player_rng,choose_for_partner if chosen is None else chosen)
                if decision is not None:
                    opponent_miss=not decision
                    next_feed+=1
            elif (cfg.partner=='tracking' and end_at is None and side=='player' and
                  opponent.start is not None and t%10==0):
                opponent.track(sec,p,partner_rng)
            if end_at is None:
                cross=net_crossing(old,p)
                if cross:
                    q,margin=cross
                    result.net.append(dict(ms=t,position=q,clearance=margin))
                    if margin<=0 or abs(q[1])>3.05:
                        result.status='net' if margin<=0 else 'wide'
                        end_at=t
                old=p.copy()
                floor_hit=False
                if p[2]<2.45:
                    for c in d.contact:
                        if c.geom1 in ball_geoms: other=c.geom2
                        elif c.geom2 in ball_geoms: other=c.geom1
                        else: continue
                        if other==ground: floor_hit=True
                        elif m.geom_contype[other]==8:
                            result.status='net'
                            end_at=t
                        elif m.geom_contype[other]&(1|16|32):
                            # Rigid body/frame contacts are solved by MuJoCo.
                            # Do not count them as clean string-bed returns
                            # and do not also apply a second strike impulse.
                            result.status='frame' if m.geom_contype[other]&32 else 'body'
                            result.diagnostics['obstacle']=m.geom(other).name or m.body(m.geom_bodyid[other]).name
                            end_at=t
                if floor_hit or p[2]<=0.:
                    if side=='player' and p[0]<0 and p[0]>=-6.7 and abs(p[1])<=2.59:
                        result.status='opponent_miss' if len(result.events)<len(feeds)*2 else 'landed'
                    elif side=='player': result.status='return_out'
                    else: result.status='robot_miss'
                    end_at=t
                if end_at is not None:
                    result.diagnostics['end_ms']=t
                    result.diagnostics['end_position']=p.copy()
            # Let the shuttle bounce and the real wheel/arm servos finish
            # their recovery. Scoring does not issue a return-home command.
            if end_at is not None and t>=end_at+cfg.post_ms: break
            if t==closing and t<busy_until and end_at is None:
                # One serial stereo worker. Skip busy shutter times instead
                # of accumulating a backlog of ever older blurred images.
                skipped.append(t)
                shutter+=1
            elif t==closing and end_at is None:
                started=time.perf_counter()
                observation=camera.capture(d,t)
                duration=(time.perf_counter()-started)*1000
                # External evaluation only. The controller receives observation
                # unchanged, through the delay queue below.
                measured=triangulate(observation.pixels,cfg.baseline)
                if measured is not None:
                    vision_errors.append([t,*measured,*p])
                if cfg.timing=='measured': busy_until=t+math.ceil(duration)
                # A separate prediction stage can reserve time after image
                # processing and before the next 4 ms controller tick.
                delay=max(cfg.latency,busy_until-t)+cfg.inference_ms
                if cfg.jitter: delay+=int(delay_rng.integers(0,cfg.jitter+1))
                if queue: delay=max(delay,queue[-1][0]+1-t)
                captures.append((t,t+delay,observation.pixels,observation.base,
                                 duration,getattr(camera,'last_scan',False)))
                queue.append((t+delay,observation))
                shutter+=1
            obs=queue.popleft()[1] if queue and queue[0][0]<=t else None
            imu_queue.append((t,imu.read(opponent)))
            sensors=odometry.read(d)
            if cfg.impact_monitor:
                sensors.bed_impulse=arm.observe_impulse(sensors)
            inertial_errors.append(sensors.velocity-d.qvel[:2])
            calls=robot.motion.mpc.calls
            before=time.perf_counter()
            reference,wheels=robot.tick(t,sensors,imu_queue.popleft(),obs)
            if robot.motion.mpc.calls!=calls:
                timings.append(1000*(time.perf_counter()-before))
            d.ctrl[:5]=arm.step(sensors,reference)
            d.ctrl[5:]=wheels
            if probe is not None:
                # Copy-only diagnostic tap, after all decisions at this tick.
                probe(t,d.ctrl.copy(),reference[0].copy(),robot.goal.copy(),d.qpos[:20].copy())
            face=d.geom('racket_collision')
            axes=face.xmat.reshape(3,3)
            if end_at is None and side=='robot':
                distance=np.linalg.norm(p-face.xpos)
                if distance<min_dist:
                    min_dist=distance
                    closest=dict(ms=t,delta=p-face.xpos,base=d.qpos[:2].copy(),goal=robot.goal.copy(),
                                 point=face.xpos.copy(),face=axes[:,1].copy(),actual=d.qpos[7:12].copy(),
                                 ref=reference[0].copy(),aim=robot.predicted.p if robot.predicted else None)
            if end_at is None and t-last>80:
                hit=None
                if side=='player' and opponent.start is not None:
                    hit=contact(m,d,opponent.center,opponent.R,'player',sec,cfg.restitution,
                                opponent.velocity,opponent.omega)
                if side=='robot':
                    hit=contact(m,d,face.xpos,axes,'robot',sec,cfg.restitution)
                if hit is not None:
                    mj.mj_fwdVelocity(m,d)
                    last=t
                    result.events.append(hit)
                    if verbose:
                        print(t,side,hit.position.round(3),hit.outgoing.round(2),'r',round(hit.offset,2),
                              'base',d.qpos[:2].round(3),'state',robot.stage,flush=True)
                    if side=='robot':
                        side='player'
                    else:
                        if opponent.pivot:
                            rotation=np.cross(opponent.omega,.375*opponent.R[:,0])
                            bat_motion.append(dict(ms=t,angular_rad_s=opponent.omega.copy(),
                                rotational_mps=rotation,head_mps=opponent.velocity.copy(),
                                handle_mps=opponent.velocity-rotation))
                        side='robot'
                        min_dist=99.
            if record and t%5==0:
                result.frames.append((t,d.qpos.copy(),d.mocap_pos.copy(),d.mocap_quat.copy(),robot.stage,
                                      len(result.events),robot.goal.copy(),robot.local.xy.copy(),
                                      d.qvel[:2].copy(),d.ctrl.copy(),face.xpos.copy(),axes[:,1].copy(),reference[0].copy()))
                if hook is not None and hook(t,d,robot) is False:
                    result.status='stopped'
                    break
            aero(d,cfg.drag,wind)
            mj.mj_step2(m,d)
        if side=='robot' and min_dist<99:
            result.diagnostics['miss']=closest
            if verbose: print('closest',closest)
        if cfg.controller=='progressive':
            result.diagnostics.update(power_launches=robot.motion.launches,ik_adjustments=robot.motion.adjustments)
        result.diagnostics.update(arm_contacts=collisions,boundary_ticks=robot.drive.boundary_ticks,
                                  stretches=robot.stretches,
                                  log=robot.log,aims=robot.aims,player=opponent.log,
                                  online_choices=decisions,bat_motion=bat_motion,
                                  balance_ms=robot.drive.limited,max_relief=robot.drive.max_relief,
                                  imu_limits=dict(gyro_ticks=imu.saturations[0],accel_ticks=imu.saturations[1],
                                                  gyro_axis_peak_rad_s=imu.gyro_peak,accel_axis_peak_mps2=imu.accel_peak)
                                             if imu.finite_range else None,
                                  partner_updates=opponent.refinements,camera_pairs=camera.count,
                                  figure=dict(steps=figure.steps,arm=figure.max_arm_span,leg=figure.max_leg_span),
                                  vision=vision_errors,captures=captures,mpc_step_ms=timings,mpc_applied=robot.motion.applied,
                                  mpc_solves=robot.motion.solves,skipped_shutters_ms=skipped,
                                  optical_offsets_px=getattr(camera,'calibration',None),
                                  regional_searches=getattr(camera,'regional_searches',0),
                                  velocity_rmse=np.sqrt(np.mean(np.square(inertial_errors))),
                                  missing=camera.misses,base_fixes=robot.local.fixes,
                                  rejected=getattr(camera,'rejected',0),
                                  low_candidates=getattr(camera,'low_candidates',0),
                                  mpc_calls=robot.motion.mpc.calls,arm_max=arm.peak,
                                  saturation_ticks=arm.saturated,elapsed_s=time.perf_counter()-stamp)
        if verbose: print(result.status,len(result.events),'contacts',round(result.diagnostics['elapsed_s'],2),'s',flush=True)
        return result
    finally:
        camera.close()


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--shots',type=int,default=12,help='opponent strokes, excluding robot returns')
    parser.add_argument('--program',choices=['nine','mixed','short','corners','tempo','open','edges','drives','allcourt'],default='nine')
    parser.add_argument('--mode',choices=['hybrid','paper','physics'],default='paper')
    parser.add_argument('--progressive',type=int,choices=[100,160],metavar='HZ',
                        help='five-axis IK + P/PD comparison, 100 Hz EKF or 160 Hz drag fit')
    parser.add_argument('--seed',type=int,default=45)
    parser.add_argument('--name')
    parser.add_argument('--no-early',action='store_true')
    parser.add_argument('--no-return',action='store_true')
    parser.add_argument('--guard',action='store_true',help='court-edge braking and arm clearance constraints')
    parser.add_argument('--tuned-home',action='store_true',help='use the independently calibrated recovery profile')
    parser.add_argument('--impact-monitor',action='store_true',help='detect recoil using joint momentum residuals')
    parser.add_argument('--stretch',action='store_true',help='enable the outward shoulder IK branch and court controls')
    parser.add_argument('--no-stability',action='store_true',help='disable tilt feedback for baseline comparisons')
    parser.add_argument('--home',nargs=2,metavar=('X','Y'),type=float,default=HOME)
    parser.add_argument('--lift',type=float,default=12.)
    parser.add_argument('--placement',choices=['fixed','varied'],default='varied')
    parser.add_argument('--latency',type=int,default=4,help='minimum camera latency (ms)')
    parser.add_argument('--jitter',type=int,default=0,help='additional camera latency range (ms)')
    parser.add_argument('--drop',type=float,default=.002,help='probability of dropping a shuttle detection')
    parser.add_argument('--baseline',type=float,default=BASELINE,help='physical stereo separation (m)')
    parser.add_argument('--robust-depth',action='store_true',help='use angular change point and robust disparity fit')
    parser.add_argument('--fig9',action='store_true',
                        help='17 cm rig, robust stereo tracking and narrow-rig trajectory network')
    parser.add_argument('--match',action='store_true',
                        help='17 cm rig, rotating grip and an extra 1 ms for prediction')
    parser.add_argument('--court',action='store_true',
                        help='match with boundary braking, arm clearance, momentum sensing and calibrated recovery')
    parser.add_argument('--timing',choices=['fixed','measured'],default='fixed',
                        help='optionally include measured sensor and solver overruns')
    parser.add_argument('--wind',nargs=2,default=(0.,0.),type=float,metavar=('X','Y'))
    parser.add_argument('--solver-ms',type=int,default=8)
    parser.add_argument('--height-mode',choices=['adaptive','compact'],default='adaptive')
    parser.add_argument('--partner',choices=['tracking','single'],default='tracking')
    parser.add_argument('--swing',choices=['linear','pivot'],default='linear',
                        help='rotate about the grip and simulate finite IMU ranges with pivot')
    parser.add_argument('--inference-ms',type=int,default=0,help='extra prediction budget per packet (ms)')
    parser.add_argument('--imu-ms',type=int,default=3,help='one-way racket IMU delay (ms)')
    parser.add_argument('--opening',choices=['standard','random'],default='standard')
    parser.add_argument('--landing-test',action='store_true',help='partner lowers racket after one return')
    parser.add_argument('--groups',type=int,default=1,help='successive independent rallies with incremented seed')
    args=parser.parse_args(argv)
    if args.stretch: args.court=True
    if args.court:
        args.match=args.guard=args.tuned_home=args.impact_monitor=True
    if args.match:
        args.fig9=True
        args.swing='pivot'
        if not args.inference_ms: args.inference_ms=1
    if min(args.shots,args.groups)<=0: parser.error('shots and groups must be positive')
    if args.landing_test and args.shots!=1: parser.error('--landing-test requires --shots 1')
    if args.name is None: args.name='practice'
    if not args.name or any(x in args.name for x in ('/','\\','.',':')):
        parser.error('Use a simple file name without extension')
    rig=(narrow_options() if args.fig9 else
         dict(baseline=args.baseline,robust_depth=args.robust_depth))
    cfg=Settings(seed=args.seed,mode=args.mode,placement=args.placement,
                 latency=args.latency,jitter=args.jitter,drop=args.drop,timing=args.timing,**rig,
                 wind=(*args.wind,0.),solver_ms=args.solver_ms,height_mode=args.height_mode,
                 partner=args.partner,opening=args.opening,landing_test=args.landing_test,
                 swing=args.swing,inference_ms=args.inference_ms,imu_ms=args.imu_ms,
                 stability=not args.no_stability,boundary_guard=args.guard,tuned_home=args.tuned_home,
                 impact_monitor=args.impact_monitor,stretch=args.stretch,
                 early=not args.no_early,return_home=not args.no_return,home=tuple(args.home),lift=args.lift)
    from dataclasses import replace
    if args.progressive:
        cfg=replace(cfg,**progressive_options(args.progressive))
    for group in range(args.groups):
        current=replace(cfg,seed=cfg.seed+group)
        name=args.name+(f'_{group+1:02d}' if args.groups>1 else '')
        feeds=program(args.program,args.shots,current.seed)
        result=simulate(feeds,current,verbose=True)
        result.diagnostics.update(program=args.program,group=group+1)
        result.save(RESULTS/name)
        print(f'{name}: {result.status}')


if __name__=='__main__':
    main()
