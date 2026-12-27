"""Regression tests for the unassisted, observation-driven experiment."""
import inspect
import unittest
from dataclasses import replace
from unittest.mock import patch
from itertools import product

import numpy as np
import mujoco as mj

from mvbmr import HOME,COR,CONTACT,DRAG,TERMINAL
from mvbmr.scene import model,READY,H,L1,L2,L3,MARKERS
from mvbmr.flight import descend,shoot
from mvbmr.drive import Encoders,ArmServo
from mvbmr.control import fk,rollout,ACC
from mvbmr.physics import contact,net_crossing,Feed,aero,com_state
from mvbmr.perception import project,triangulate,Observation,base_from_tags,tag_span_fix,StrokeDetector
from mvbmr.depth import RayFilter
from mvbmr.rally import NINE,Settings,simulate,program
from mvbmr.robot import Robot,wrist_impulse
from mvbmr.prediction import Predictor
from mvbmr.networks import Networks


class ModelTests(unittest.TestCase):
    def test_coordinates(self):
        m=model()
        d=mj.MjData(m)
        rng=np.random.default_rng(31)
        for _ in range(12):
            d.qpos[7:12]=READY+rng.normal(0,.26,5)
            mj.mj_forward(m,d)
            p,n=fk(np.r_[d.qpos[:2],d.qpos[7:12]])
            bed=d.geom('racket_collision')
            np.testing.assert_allclose(p,bed.xpos,atol=1e-8)
            np.testing.assert_allclose(n,bed.xmat.reshape(3,3)[:,1],atol=1e-8)
        self.assertAlmostEqual(d.xanchor[m.joint('j2').id,2],H)
        self.assertAlmostEqual(L1,.6)
        self.assertAlmostEqual(L2,.18)
        self.assertAlmostEqual(L3+.135,.90)
        self.assertEqual(m.nu,13)

    def test_equation_7(self):
        v=np.zeros(7)
        q=np.r_[HOME,READY]
        speed=np.full((3,7),.21)
        end,rate,viol=rollout(q,v,speed,.05)
        ramp=.21/ACC
        ramp[:2]*=np.sqrt(2)
        np.testing.assert_allclose(end,q+.15*.21-.5*.21*ramp)
        np.testing.assert_allclose(rate,speed[-1])
        self.assertEqual(viol.max(),0.)
        _,_,bad=rollout(q,v,np.full((3,7),-100.),.6)
        self.assertGreater(bad.max(),0.)

    def test_stereo_round_trip(self):
        for point in [np.array([-3.,.05,1.2]),np.array([1.8,1.9,1.55]),np.array([5.3,-2.,1.4])]:
            np.testing.assert_allclose(triangulate(project(point)),point,atol=1e-9)
        self.assertIsNone(triangulate(np.array([[100.,60.],[100.,60.]])))

    def test_corner_height_coverage_and_localization(self):
        for x,y,z in product((.1,6.69),(-2.59,2.59),(.6,1.8)):
            point=np.array([x,y,z])
            self.assertIsNotNone(project(point))
            np.testing.assert_allclose(triangulate(project(point)),point,atol=1.e-8)
        for yaw in (-.29,0.,.16):
            c,s=np.cos(yaw),np.sin(yaw)
            yaw_matrix=np.array([[c,-s,0],[s,c,0],[0,0,1]])
            true=np.array([4.82,-1.78,.27])
            tags={i:triangulate(project(true+yaw_matrix@delta)) for i,delta in MARKERS.items()}
            np.testing.assert_allclose(base_from_tags(tags),true[:2],atol=1.e-8)
            self.assertIsNone(base_from_tags({17:tags[17]}))

    def test_terminal_speed_turnover_and_obstacles(self):
        m=model()
        d=mj.MjData(m)
        mj.mj_forward(m,d)
        d.qvel[19:22]=[0.,0.,-TERMINAL]
        aero(d,DRAG,np.zeros(3))
        self.assertAlmostEqual(d.qfrc_applied[21],.005*9.81,places=8)
        # The skirt feels a restoring torque when the airflow is transverse.
        self.assertGreater(abs(d.qfrc_applied[23]),1.e-4)
        self.assertGreater(d.qfrc_applied[22],0.)
        d.qvel[24]=30.
        self.assertAlmostEqual(np.linalg.norm(com_state(d)[1]-d.qvel[19:22]),.27,places=8)
        for collider in ('net','floor','racket_rim_00','racket_handle','chassis','wheel_fl'):
            self.assertTrue(m.geom_conaffinity[m.geom('cork').id]&m.geom_contype[m.geom(collider).id])
        self.assertFalse(m.geom_contype[m.geom('racket_collision').id])
        d.qpos[20:23]=d.geom('chassis').xpos+[.0,.0,.05]
        mj.mj_forward(m,d)
        solids={m.geom('cork').id,m.geom('chassis').id}
        self.assertTrue(any({c.geom1,c.geom2}==solids for c in d.contact))

    def test_rim_outside_string_bed(self):
        m=model()
        d=mj.MjData(m)
        d.qpos[7:12]=READY
        mj.mj_forward(m,d)
        face=d.geom('racket_collision')
        R=face.xmat.reshape(3,3)
        d.qpos[20:23]=face.xpos+R@np.array([.136,.010,0.])
        d.qvel[19:22]=-8*R[:,1]
        mj.mj_forward(m,d)
        self.assertIsNone(contact(m,d,face.xpos,R,'robot',.1))
        self.assertTrue(any(m.geom_contype[c.geom1]&32 or m.geom_contype[c.geom2]&32 for c in d.contact))

    def test_reject_invalid_sensor_config(self):
        for kw in (dict(home=(8.,0.)),dict(lift=0.),dict(marker_interval=0),
                   dict(timing='instant'),
                   dict(solver_ms=-4),dict(drop=1.1),dict(latency=-1),dict(vision='world')):
            with self.subTest(kw=kw),self.assertRaises(ValueError):
                Settings(**kw)

    def test_measured_solver_keeps_old_command_until_delivery(self):
        from types import SimpleNamespace
        from mvbmr.control import Motion
        m=Motion(period_ms=4,latency_ms=8)
        m.use_measured_time=True
        s=SimpleNamespace(arm=READY.copy(),velocity=np.zeros(2),rates=np.zeros(5),yaw=0.,yaw_rate=0.)
        shot=SimpleNamespace(at=1.)
        with patch.object(m.mpc,'solve',return_value=np.ones(7)),patch(
                'mvbmr.control.time.perf_counter',side_effect=[0.,.0132,.016,.022]):
            for t in (0,4,8,12):
                m.decide(t,s,np.asarray(HOME),shot)
                self.assertIsNone(m.base_command)
            m.decide(16,s,np.asarray(HOME),shot)
            np.testing.assert_array_equal(m.base_command,[1.,1.])
            self.assertEqual(m.applied,[(0,16)])
            self.assertEqual([item[2] for item in m.solves],[14,8])

    def test_narrow_rig_and_attitude_compensated_board(self):
        b=.17
        m=model(b)
        d=mj.MjData(m)
        mj.mj_forward(m,d)
        self.assertAlmostEqual(float(np.linalg.norm(d.cam_xpos[0]-d.cam_xpos[1])),b)
        for v in ([-3.,1.5,2.],[5.2,-1.6,1.32],[.4,.3,3.]):
            np.testing.assert_allclose(triangulate(project(v,b),b),v,atol=1.e-9)
        quat=np.array([1.,0.,0.,0.])
        mj.mju_quatIntegrate(quat,np.array([.04,.012,-.1]),1.)
        rotation=np.empty((3,3))
        mj.mju_quat2Mat(rotation.ravel(),quat)
        origin=np.array([4.9,-1.21,.27])
        pair=np.stack([origin+rotation@MARKERS[k] for k in (17,33)])
        fix=tag_span_fix(pair,quat,b)
        np.testing.assert_allclose(fix,origin[:2],atol=1.e-9)
        self.assertIsNone(tag_span_fix(pair[::-1],quat,b))

    def test_depth_rejects_disparity_outlier_without_changing_rays(self):
        filt=RayFilter(.17)
        t=np.arange(20)/160
        rays=np.column_stack((80+20*t,30-150*t))
        exact=18+6*t+4*t*t
        dp=exact.copy()
        dp[7]+=1.2
        x=filt.origin+(np.column_stack((rays/filt.f,np.ones(len(t))))*(filt.bf/dp)[:,None])@filt.R.T
        recovered,clean=filt.features(filt.positions(t,x))
        np.testing.assert_allclose(recovered,rays,atol=1.e-8)
        self.assertLess(abs(clean-exact).max(),.04)

    def test_angular_trigger_suppresses_pre_strike_depth_jitter(self):
        detector=StrokeDetector(.17,True)
        events=[]
        # The cork descends while travelling away. Inject disparity changes
        # well above the threshold that would fool an x-velocity sign test.
        for k in range(-40,9):
            t=k/160
            point=np.array([-3.+(-3.2 if k<0 else 13.)*t,.3,1.5+(-4. if k<0 else 6.3)*t])
            uv=project(point,.17)
            uv[:,0]+=np.array([.12,-.12])*(-1)**k
            _,event=detector.push(Observation(500+round(1000*t),uv,None))
            if event: events.append((k,event[0]))
        self.assertEqual(len(events),1)
        self.assertGreaterEqual(events[0][0],2)
        self.assertLessEqual(abs(events[0][1]-500),3)

    def test_momentum_and_restitution(self):
        m=model()
        d=mj.MjData(m)
        d.qpos[7:12]=READY
        mj.mj_forward(m,d)
        r=d.geom('racket_collision')
        R=r.xmat.reshape(3,3)
        n=R[:,1]
        d.qpos[20:23]=r.xpos+n*CONTACT
        d.qvel[19:22]=-10*n
        mj.mj_forward(m,d)
        mass=np.empty((m.nv,m.nv))
        mj.mj_fullM(m,d,mass)
        before=mass@d.qvel
        h=contact(m,d,r.xpos,R,'robot',1.)
        after=mass@d.qvel
        self.assertIsNotNone(h)
        self.assertLess(abs(h.restitution_residual),1e-9)
        np.testing.assert_allclose((after-before)[:3],-(after-before)[19:22],atol=1e-8)
        self.assertLess(d.qvel@after,100*.005)
        self.assertGreater(np.linalg.norm(d.qvel[6:11]),.1)
        self.assertIsNone(contact(m,d,r.xpos,R,'robot',1.001))

    def test_net_and_shooting(self):
        self.assertLess(net_crossing(np.array([-1.,0.,1.49]),np.array([1.,0.,1.49]))[1],0)
        self.assertGreater(net_crossing(np.array([1.,0.,1.62]),np.array([-1.,0.,1.62]))[1],0)
        p=np.array([-3.,.2,1.5])
        for target in ((1.8,1.9),(5.4,-1.9)):
            v=shoot(p,target,12)
            point,_,_=descend(p,v,1.5)
            np.testing.assert_allclose(point[:2],target,atol=.003)


class BalanceTests(unittest.TestCase):
    def test_height_and_contact_geometry(self):
        from mvbmr.audit import ground_margin
        rng=np.random.default_rng(1651)
        m=model()
        d=mj.MjData(m)
        for _ in range(14):
            d.qpos[12:20:2]=rng.uniform(-np.pi,np.pi,4)
            d.qpos[3:7]=[1.,*rng.uniform(-.15,.15,3)]
            d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
            mj.mj_forward(m,d)
            tilt,gap=ground_margin(d.qpos[None,:])
            self.assertAlmostEqual(tilt[0],np.degrees(np.arccos(d.body('base').xmat[-1])))
            for i,wheel in enumerate(('fl','fr','rl','rr')):
                g=d.geom('wheel_'+wheel)
                axis=g.xmat[-1]
                radius,half,_=m.geom('wheel_'+wheel).size
                desired=g.xpos[2]-abs(axis)*half-radius*np.sqrt(1.-axis*axis)
                self.assertAlmostEqual(desired,gap[0,i],places=6)

    def test_balancing_reduces_overturning_torque_only(self):
        from types import SimpleNamespace
        from mvbmr.drive import Swerve
        drive=Swerve()
        attitude=np.array([np.cos(.021),np.sin(.021),0.,0.])
        s=SimpleNamespace(attitude=attitude,gyro=np.array([.35,0.,0.]),
                          steering=np.full(4,np.pi/2),spin=np.zeros(4))
        drive.ctr[1::2]=14.
        drive.balance(s)
        self.assertTrue(np.all(drive.ctr[1::2]<0))
        self.assertEqual(drive.limited,1)
        drive.ctr[1::2]=-12.
        drive.balance(s)
        np.testing.assert_allclose(drive.ctr[1::2],-12.)
        self.assertEqual(drive.limited,1)

class ControllerTests(unittest.TestCase):
    def test_ekf_projection_jacobian(self):
        from mvbmr.ekf import ShuttleFilter
        ekf=ShuttleFilter(.17)
        p=np.array([.54,.92,2.52])
        info,h=ekf.project(p)
        uv=project(p,.17)
        np.testing.assert_allclose(info,np.r_[uv.mean(0)-[960,600],uv[0,0]-uv[1,0]])
        jac=np.array([(ekf.project(p+d*1.e-6)[0]-info)/1.e-6 for d in np.eye(3)]).T
        np.testing.assert_allclose(jac,h[:,:3],atol=1.e-5)

    def test_ekf_uses_only_new_exposures(self):
        from mvbmr.ekf import ShuttleFilter
        ekf=ShuttleFilter(.17)
        path=[np.array([-2.94,.3,1.52,12.,-.8,7.])]
        for _ in range(40): path.append(ekf.dynamics(path[-1],.01))
        t=np.arange(len(path))*.01
        xy=np.array(path)[:,:3]
        ekf.step(t[:10],xy[:10],t[9])
        p,v=ekf.step(t[:40],xy[:40],t[40])
        self.assertLess(np.linalg.norm(p-xy[-1]),.025)
        self.assertLess(np.linalg.norm(v-path[-1][3:]),.15)
        self.assertEqual(ekf.used,40)
        saved=ekf.cov.copy()
        ekf.step(t[:40],xy[:40],t[40]+.003)
        np.testing.assert_equal(saved,ekf.cov)
        self.assertGreater(np.linalg.eigvalsh(saved).min(),0.)

    def test_progressive_platform_braking_and_power(self):
        from mvbmr.progressive import platform_request,predict_platform,advance_power
        v=np.array([1.,0.])
        goal=np.array([.01,0.])
        np.testing.assert_allclose(platform_request(goal,v,1.,False),0.)
        self.assertLess(platform_request(goal,v,.05,True)[0],0.)
        self.assertGreater(platform_request(goal,v,.151,False)[0],0.)
        np.testing.assert_allclose(predict_platform(np.zeros(2),v,goal,.01),[.01,0.])
        np.testing.assert_allclose(advance_power(np.zeros(2),v,v,.13),[.13,0.])
        np.testing.assert_allclose(advance_power(np.zeros(2),np.zeros(2),v,.001),[.5*ACC[4]*1.e-6,0.])

    def test_progressive_receive_has_no_nmpc_or_early_lookahead(self):
        from mvbmr.rally import progressive_options,narrow_options
        from mvbmr.audit import analyze
        from dataclasses import asdict
        cfg=Settings(placement='varied',swing='pivot',inference_ms=1,
                     **narrow_options(),**progressive_options(100))
        with patch('mvbmr.control.MPC.solve',side_effect=AssertionError('unexpected NMPC')):
            r=simulate(program('mixed',1,45),cfg)
        d=r.diagnostics
        self.assertEqual(d['mpc_calls'],0)
        self.assertEqual(len(d['power_launches']),1)
        self.assertGreater(d['ik_adjustments'],0)
        self.assertFalse(any(x['event']=='zone' for x in d['log']))
        self.assertTrue(all(x[0]==i*10 for i,x in enumerate(d['captures'])))
        self.assertEqual(next(k['fixes'] for k in d['log'] if k['event']=='track'),10)
        self.assertEqual(r.status,'landed')
        meta=dict(config=asdict(cfg),events=[asdict(e) for e in r.events],
                  status=r.status,feeds=r.feeds,net=r.net,**d)
        out,_=analyze(meta,r.arrays())
        self.assertEqual(out['problems'],[])


class CourtTests(unittest.TestCase):
    def test_shoulder_branches_preserve_the_landed_target(self):
        from mvbmr.prediction import Intercept
        from mvbmr.control import plan
        for sign in (-1,1):
            ball=Intercept(np.array([2.14,sign*2.28,1.42]),np.array([3.6,sign*1.6,-3.8]),2.)
            poses=[plan(ball,base=np.asarray(HOME),velocity=np.zeros(2),remaining=.81,
                        guard=True,stretch=enabled) for enabled in (False,True)]
            self.assertFalse(poses[0].extended)
            self.assertTrue(poses[1].extended)
            for task in poses:
                p,n=fk(np.r_[task.goal,task.pose])
                np.testing.assert_allclose(p,task.point,atol=1.e-9)
                np.testing.assert_allclose(n,task.normal,atol=1.e-9)
                self.assertGreater(sign*task.pose[0],0.)
            self.assertLess(abs(poses[1].goal[1]),abs(poses[0].goal[1])-.5)
            np.testing.assert_array_equal(poses[0].point,poses[1].point)
            np.testing.assert_array_equal(poses[0].normal,poses[1].normal)
        with self.assertRaises(ValueError): Settings(stretch=True)

    def test_combined_stop_with_asymmetric_actuator_rates(self):
        from mvbmr.control import brake_fold,FOLD_MAX
        q=np.array([0.,-2.86,2.34,.68,1.5])
        old=np.array([0.,0.,.4,7.8,0.])
        cap=ACC[2:]*.001
        for _ in range(160):
            request=np.array([0.,0.,-6.5,13.,0.])
            nxt=brake_fold(q,old,np.clip(request,old-cap,old+cap))
            self.assertTrue((abs(nxt-old)<=cap+1.e-12).all())
            q+=.0005*(old+nxt)
            self.assertLessEqual(q[2]+q[3],FOLD_MAX+1.e-9)
            old=nxt

    def test_measured_impulse_only_sees_proprioception(self):
        from mvbmr.drive import Odometry
        m=model()
        servo=ArmServo(m)
        d=mj.MjData(m)
        d.qpos[7:12]=READY
        mj.mj_forward(m,d)
        s=Odometry(np.random.default_rng(448)).read(d)
        self.assertEqual(servo.observe_impulse(s),0.)
        servo.step(s,(s.arm,s.rates,np.zeros(5)))
        self.assertEqual(list(inspect.signature(servo.observe_impulse).parameters),['s'])
        s.inertial_delta=np.zeros(3)
        self.assertEqual(servo.observe_impulse(s),0.)
        jac=np.zeros((3,m.nv))
        mj.mj_jacGeom(m,servo.estimate,jac,None,servo.bed)
        normal=servo.estimate.geom_xmat[servo.bed].reshape(3,3)[:,1]
        impulse=.083
        response=np.zeros((1,m.nv))
        mj.mj_solveM(m,servo.estimate,response,(-impulse*(normal@jac))[None])
        delta=response[0]
        s.inertial_delta=delta[:3]
        s.gyro=s.gyro+delta[3:6]
        s.rates=s.rates+delta[6:11]
        self.assertAlmostEqual(servo.observe_impulse(s),impulse,places=5)
        # Changing the plant and moving the shuttle in the inverse model
        # cannot affect the joint observer.
        d.qpos[:3]=[4.,.7,.4]
        servo.estimate.qpos[20:23]=[-5.,2.2,1.4]
        self.assertAlmostEqual(servo.observe_impulse(s),impulse,places=5)

    def test_windup_clearance_and_reversal(self):
        from mvbmr.control import safe_preparation,rollout,FOLD_MAX,WRIST_MAX
        original=np.array([0.,-.5,2.42,1.8,.6])
        pose=safe_preparation(original)
        self.assertLessEqual(pose[2]+pose[3],FOLD_MAX+1.e-10)
        self.assertEqual(original[3],1.8)
        self.assertGreaterEqual(safe_preparation(-original)[3],-WRIST_MAX)
        q=np.array([2.,1.,0.,-.5,2.28,.92,1.])
        v=np.array([0.,0.,0.,0.,0.,4.,0.])
        # Even when the final pose is within limits, stopping takes time.
        motion=np.array([[0.,0.,0.,0.,0.,-2.,0.]])
        self.assertGreater(rollout(q,v,motion,.1,guard=True)[2][5],.03)
        self.assertEqual(rollout(q,v,motion,.1,guard=False)[2][5],0)

    def test_braking_depends_on_local_state_only(self):
        from mvbmr.drive import Swerve
        s=Swerve()
        req=np.array([-2.9,2.6])
        req.setflags(write=False)
        velocity=np.array([-2.7,2.5])
        normal=s.boundary_brake([3.35,0.],velocity,req)
        np.testing.assert_array_equal(normal,req)
        brake=s.boundary_brake([.56,2.579],velocity,req)
        self.assertGreater(brake[0],0)
        self.assertLess(brake[1],0)
        np.testing.assert_array_equal(req,[-2.9,2.6])
        self.assertEqual(s.boundary_ticks,1)
        retreat=-req
        np.testing.assert_array_equal(s.boundary_brake([.56,2.579],velocity,retreat),retreat)

class CurrentPacketTests(unittest.TestCase):
    def test_stereo_refinement_is_symmetric_and_uses_sensor_coordinates(self):
        from mvbmr.stereo import refine
        for fractional in (-.37,-.17,.18,.41):
            uv=np.array([[636.5+fractional,312.5],[608.5,312.5]])
            origins=np.array([[604,281],[572,277]])
            y,x=np.indices((64,64))
            images=np.stack([np.uint8(20+223*np.exp(-((x+.5-a)**2+(y+.5-b)**2)/5.5))
                             for a,b in uv-origins])
            crops=np.repeat(images[:,:,:,None],3,axis=3)
            guess=uv+np.array([[.12,0.],[-.12,0.]])
            boxes=np.column_stack([guess-origins,np.ones((2,2))])
            refined=refine(crops,boxes,guess)
            np.testing.assert_allclose(refined.mean(axis=0),uv.mean(axis=0),atol=1e-12)
            np.testing.assert_array_equal(refined[:,1],guess[:,1])
            self.assertLess(np.max(abs(refined-uv)),.05)
            np.testing.assert_allclose(guess-uv,[[.12,0],[-.12,0]],atol=1e-12)

    def test_stereo_rejects_textureless_clipped_and_mismatched_windows(self):
        from mvbmr.stereo import refine
        pair=np.array([[965.,453.],[950.,453.]])
        boxes=np.tile([32.,32.,4.,.9],(2,1))
        patches=np.full((2,64,64,3),126,dtype=np.uint8)
        np.testing.assert_array_equal(refine(patches,boxes,pair),pair)
        patches[0,:,32:]=255
        bad=pair.copy()
        bad[0,1]+=2
        np.testing.assert_array_equal(refine(patches,boxes,bad),bad)
        boxes[0,0]=3.
        np.testing.assert_array_equal(refine(patches,boxes,pair),pair)
        with self.assertRaises(ValueError):Settings(vision='rgb')

    def test_allcourt_opponent_draws_one_unique_sector_at_a_time(self):
        from mvbmr.audit import cell
        for seed in (17,89,272):
            sequence=program('allcourt',27,seed)
            self.assertEqual(sequence,[None]*27)
            rng=np.random.default_rng(seed)
            previous=[]
            for _ in range(27):
                previous.append(sequence.choose(rng,previous))
            for j in (0,9,18):
                self.assertEqual({cell(f.x,f.y) for f in previous[j:j+9]},
                                 {r+c for r in 'FMB' for c in '123'})
            self.assertEqual(len({f.x for f in previous}),27)
            self.assertEqual(sequence,[None]*27)

    def test_opponent_resolves_placeholder_only_after_last_observation(self):
        from mvbmr.physics import Opponent
        opponent=Opponent('pivot')
        rng=np.random.default_rng(12)
        events=[]
        def request(now,count):
            events.append((now,count,len(opponent.samples),opponent.samples[-1][0]))
            return NINE[0]
        with patch.object(opponent,'plan',return_value=False):
            for i in range(16):
                self.assertEqual(events,[])
                opponent.observe(i*.01,np.array([-1.-i*.04,0,2.45-i*.01]),rng,request)
        self.assertEqual(events,[(.15,16,16,.15)])

if __name__ == '__main__':
    unittest.main()
