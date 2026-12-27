"""Controller boundary: only timestamped images/fixes, IMU and proprioception."""
from collections import deque
import numpy as np

from . import HOME,PACKAGE
from .control import Motion,plan,approach_cost
from .drive import Swerve
from .networks import Networks
from .perception import StrokeDetector,Localization
from .prediction import Predictor,Intercept
from .scene import BASELINE,L1,L2,L3


def wrist_impulse(rate_before,rate_now,command_delta,remaining_ms,elbow_residual=0.,late_ms=27):
    """Check for abrupt recoil on the two joints that generate bat speed.

    In a lateral reach the wrist is oblique and the elbow can see more of
    the impulse. A joint braking under command should not open recovery.
    """
    residual=rate_now-rate_before-command_delta
    coupled=residual>.16 and elbow_residual>.12 and residual+elbow_residual>.35
    return -late_ms<=remaining_ms<=27 and rate_before<-.85 and (residual>.335 or coupled)


class Robot:
    def __init__(self,home=HOME,mode='paper',early=True,return_home=True,lift=12.,
                 control_ms=4,solver_ms=8,placement='fixed',height_mode='adaptive',baseline=BASELINE,
                 robust_depth=False,narrow_net=False,controller='nmpc',boundary_guard=False,stretch=False):
        self.home=np.asarray(home)
        self.mode=mode
        self.early=early
        self.return_home=return_home
        self.lift=lift
        self.placement=placement
        self.height_mode=height_mode
        self.nets = None
        if early or mode in ('paper', 'hybrid'):
            weights = PACKAGE / ('weights_narrow.npz' if narrow_net else 'weights.npz')
            if not weights.is_file():
                raise FileNotFoundError(
                    f'Generate {weights.name} using the training steps in README.md '
                    'or run --mode physics --no-early.'
                )
            self.nets = Networks(weights)
        self.local=Localization(home,baseline)
        self.detector=StrokeDetector(baseline,robust_depth)
        self.imu=deque(maxlen=350)
        self.drive=Swerve()
        self.guard=self.drive.boundary_guard=boundary_guard
        self.stretch=stretch
        self.stretches=[]
        if controller=='progressive':
            from .progressive import Progressive
            self.motion=Progressive(control_ms)
        else:
            self.motion=Motion(control_ms,solver_ms)
        self.motion.mpc.guarded=boundary_guard
        self.control_ms=control_ms
        self.observations=deque()
        self.pulse=False
        self.impact=None
        self.stage='READY'
        self.goal=self.home.copy()
        self.samples=[]
        self.shot=None
        self.active=False
        self.log=[]
        self.last_hit=-10000
        self.last_fix=-10000
        self.strike=-10000
        self.predicted=None
        self.last_detect=-10000
        self.aims=[]
        self.previous_wrist_rate=0.
        self.previous_reference=0.
        self.previous_elbow_error=0.

    def record(self,t,event,**data):
        self.log.append(dict(ms=int(t),event=event,**data))

    def update(self,t,obs):
        self.local.correct(obs)
        p,event=self.detector.push(obs)
        if event and not self.active:
            stamp,pre,after=event
            # The change-point fit can put a borderline sample from just
            # BEFORE impact in its outgoing segment. Count the confirming
            # exposure as fix 1; never backfill the late fit from that window.
            self.samples=[(obs.stamp,p)]
            self.opponent_y=pre[1]
            self.strike=stamp
            self.last_detect=t
            self.last_fix=t
            self.next_fit=t
            self.pred=Predictor(self.nets,self.mode,self.detector.rays)
            if self.mode=='ekf':
                from .ekf import ShuttleFilter
                self.pred.ekf=ShuttleFilter(self.detector.baseline)
            self.predicted=None
            self.active=True
            self.early_zone=None
            self.shot=None
            self.goal=self.local.xy.copy()
            self.stage='OBSERVE'
            self.record(t,'detect',estimated_ms=int(stamp),pre=pre.tolist(),
                        observation_ms=obs.stamp,after=1,turn_points=len(after))
            packets=[(time,value) for time,value in self.imu if abs(time-stamp)<=6]
            readings=[value for _,value in packets]
            if self.early and readings:
                imu=np.mean(readings,axis=0)
                zone,area=self.nets.zone(pre,imu)
                self.early_zone=zone.copy()
                self.stage='SEPNet'
                # §3.1 stationary if already within R of predicted zone.
                if np.linalg.norm(zone-self.local.xy)>.5425:
                    self.goal=np.clip(zone,[.65,-2.5],[6.15,2.5])
                self.record(t,'zone',xy=zone.tolist(),area=area,imu=imu.tolist(),
                            imu_first_ms=packets[0][0],imu_last_ms=packets[-1][0])
            elif self.early:
                # A stale wireless packet cannot support an early decision.
                self.record(t,'imu_unavailable',estimated_ms=int(stamp))
            return
        if not self.active or p is None or obs.stamp<=self.strike: return
        if self.shot is not None and self.shot.at-t*.001<.040: return
        self.samples.append((obs.stamp,p))
        self.last_fix=t
        if len(self.samples)<self.pred.minimum or t<self.next_fit: return
        style=None if self.shot is None else (self.shot.pose[0],self.shot.pose[1]+self.shot.pose[2])
        # The first stereo depth may be badly conditioned. When SEPNet
        # indicates a central ball, wait for the ordinary arm solution.
        stretch=self.stretch and (self.early_zone is None or
                                  np.max(abs(self.early_zone-self.home))>L1+L2+L3)
        if self.shot is not None and self.shot.extended:
            style=(*style,True)
        elif (stretch and self.shot is not None and len(self.samples)<40 and
              .56<self.shot.at-t*.001<1.18 and abs(self.shot.goal[1])>1.80):
            style=None
        elif (self.guard and self.shot is not None and
                ((self.shot.at-t*.001>.67 and (self.shot.goal[0]<1.09 or self.shot.point[0]<1.31)) or
                 (len(self.samples)<40 and self.shot.at-t*.001>.43 and abs(self.shot.pose[0])>1.45))):
            # A noisy first fit can select a folded, backward stroke. While
            # height is still variable, reconsider it with fresh observations.
            style=None
        def rank(guess,remaining):
            target,lift=self.choose_return(guess) if self.shot is None else (self.return_xy,self.stroke_lift)
            return approach_cost(guess,self.local.xy,self.measured_speed,remaining,target,lift,style,
                                 self.guard,stretch)
        previous_height=self.pred.height
        hit=self.pred.update(t,self.strike,self.samples,self.local.xy,
                             rank if self.height_mode=='adaptive' else None)
        if hit is None or not .025<hit.at-t*.001<2.6: return
        if self.shot is None:
            self.record(t,'track',fixes=len(self.samples),first_exposure_ms=self.samples[0][0],
                        last_exposure_ms=obs.stamp)
            self.return_xy,self.stroke_lift=self.choose_return(hit)
            self.record(t,'placement',xy=list(self.return_xy),lift=self.stroke_lift)
        remain=hit.at-.001*t
        if self.predicted is not None and previous_height==self.pred.height:
            prev=self.predicted
            weight=.44 if remain>.34 else .65
            hit=Intercept(prev.p+weight*(hit.p-prev.p),prev.v+weight*(hit.v-prev.v),
                          prev.at+weight*(hit.at-prev.at))
        self.predicted=hit
        previous=self.shot
        self.shot=plan(hit,return_xy=self.return_xy,lift=self.stroke_lift,base=self.local.xy,velocity=self.measured_speed,
                       remaining=hit.at-t*.001,style=style,guard=self.guard,stretch=stretch)
        if self.shot.extended and (previous is None or not previous.extended):
            self.stretches.append(dict(ms=t,pose=self.shot.pose.tolist(),goal=self.shot.goal.tolist()))
        self.goal=self.shot.goal
        self.aims.append((t,*hit.p,hit.at*1000,*hit.v,self.pred.weight))
        self.stage='TRACK'
        self.next_fit=t+(10 if self.mode=='ekf' else 24 if remain>.45 else 12)

    def choose_return(self,hit):
        """A recovery-aware tactic based only on the current observation.

        From the corners, lift high to create time to recover. From central
        positions play a quicker drive. The opposite half is targeted using
        the previous observed contact, never the opponent's next intention.
        """
        if self.placement=='fixed':
            return (-3.,0.),self.lift
        x,y=hit.p[:2]
        depth=-3.18+.14*np.clip(x-self.home[0],-1.8,1.8)
        width=np.clip(-.48*y-.55*self.opponent_y,-1.3,1.3)
        distance=np.linalg.norm(hit.p[:2]-self.home)
        adjust=np.interp(distance,[0,.65,1.5,2.,2.65,3.5],[-5.1,-3.75,-1.5,.23,1.50,2.])
        return (float(depth),float(width)),float(max(4.8,self.lift+adjust))

    def reset(self,t,reason):
        if self.shot is not None and self.shot.extended:
            self.motion.retraction_at=t
        self.active=False
        self.shot=None
        self.predicted=None
        self.goal=self.home.copy() if self.return_home else self.local.xy.copy()
        self.motion.cancel()
        if reason!='racket_pulse': self.motion.last_swing=-1.
        self.last_hit=t
        self.stage='RECENTER' if self.return_home else 'HOLD'
        detail={} if self.impact is None else {'impulse_sample_ms':self.impact[0],
                                               'estimated_Ns':self.impact[1]}
        self.record(t,reason,goal=self.goal.tolist(),base=self.local.xy.tolist(),**detail)
        self.impact=None

    def tick(self,t,s,imu,obs):
        self.imu.append(imu)
        self.measured_speed=s.velocity
        self.local.step(t,s.velocity,s.attitude)
        # Detect reaction torque from the change in measured wrist velocity.
        # A missed stroke still recovers via the independent swing timeout.
        expected=self.motion.vel[3]-self.previous_reference
        elbow_error=s.rates[2]-self.motion.vel[2]
        if obs is not None:
            self.observations.append(obs)
        # A 1 kHz low-level joint monitor latches a pulse for the next
        # whole-body control cycle. It does not receive the contact event.
        if self.stage=='SWING' and not self.pulse:
            left=self.shot.at*1000-t
            if s.bed_impulse is not None:
                if -55<=left<=85 and s.bed_impulse>=.018:
                    self.pulse=True
                    self.impact=(t,s.bed_impulse)
            elif wrist_impulse(self.previous_wrist_rate,s.rates[3],expected,left,
                               elbow_error-self.previous_elbow_error,55 if self.guard else 27):
                self.pulse=True
        self.previous_wrist_rate=s.rates[3]
        self.previous_reference=self.motion.vel[3]
        self.previous_elbow_error=elbow_error
        if t%self.control_ms==0:
            if self.pulse:
                self.reset(t,'racket_pulse')
                self.pulse=False
            while self.observations:
                self.update(t,self.observations.popleft())
            self.state_machine(t,s)
        ref=self.motion.tick(t,s,self.local.xy,self.shot)
        left=None if self.shot is None else max(0.,self.shot.at-t*.001)
        wheels=self.drive.step(s,self.local.xy,self.goal,self.motion.base_command,left,
                               returning=self.stage=='RECENTER')
        return ref,wheels

    def state_machine(self,t,s):
        if self.active:
            if self.stage=='SEPNet' and self.shot is None and t-self.last_detect>=135:
                self.stage='OBSERVE'
                self.goal=self.local.xy.copy()
                self.record(t,'zone_expired')
            if self.shot is not None:
                remain=self.shot.at-t*.001
                if remain<(-.058 if self.guard else -.03): self.reset(t,'miss_timeout')
                elif remain<=.254: self.stage='SWING'
            if self.active and t-self.last_fix>135: self.reset(t,'vision_timeout')
            if self.active and t-self.strike>2550: self.reset(t,'flight_timeout')
        elif self.stage=='RECENTER' and t-self.last_hit>.15*1000:
            if np.linalg.norm(self.local.xy-self.home)<.09 and np.linalg.norm(s.velocity)<.28:
                self.stage='READY'
                self.record(t,'ready',base=self.local.xy.tolist())
