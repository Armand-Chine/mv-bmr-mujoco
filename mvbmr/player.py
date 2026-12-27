"""A kinematically posed training partner. The player is visible in both cameras.

The striker is external to the receiver. Only the racquet collides with the
shuttle. This figure models occlusion and plausible joint and foot positions,
not human muscle dynamics. No receiver or next-feed state is used here.
"""
import math
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj

from .hardware import part

SKIN='.57 .32 .204 1'
SHIRT='.78 .113 .058 1'
LIGHT='.95 .46 .15 1'
HAIR='.043 .037 .043 1'
DARK='.055 .082 .131 1'
SHOE='.65 .74 .78 1'
SOLE='.07 .29 .35 1'
IDENTITY=np.array([1.,0,0,0])
SIDE=np.array([0.,1.,0.])


def add_player(world):
    def segment(name):
        return ET.SubElement(world,'body',name='coach_'+name,mocap='true',pos='0 0 -8')
    def ell(obj,p,size,color):
        part(obj,'ellipsoid',p,size,color)
    def capsule(obj,z,r,half,color):
        part(obj,'capsule',(0,0,z),(r,half),color)
    # The ordering here is the ordering in Player.pose.
    pelvis=segment('pelvis')
    ell(pelvis,[0,0,0],[.111,.162,.105],DARK)
    torso=segment('shirt')
    ell(torso,[0,0,.058],[.122,.19,.234],SHIRT)
    ell(torso,[0,0,-.094],[.112,.156,.179],SHIRT)
    capsule(torso,.274,.061,.059,SKIN)
    for y in (-.109,.109):
        part(torso,'capsule',[.071,y,.179],[.011,.055],LIGHT,euler='1.570796 0 0')
    head=segment('head')
    ell(head,[.015,0,-.012],[.107,.088,.129],SKIN)
    ell(head,[-.008,0,.05],[.113,.096,.095],HAIR)
    ell(head,[.036,0,.057],[.106,.092,.027],DARK)
    for y in (-.087,.087): ell(head,[.006,y,-.012],[.017,.014,.029],SKIN)
    for y in (-.041,.041): ell(head,[.111,y,.002],[.006,.01,.006],HAIR)
    ell(head,[.119,0,-.023],[.017,.014,.02],SKIN)
    for side in ('right','left'):
        upper=segment(side+'_upper')
        capsule(upper,0,.052,.151,SKIN)
        capsule(upper,-.102,.071,.067,SHIRT)
        part(upper,'cylinder',(0,0,-.019),(.071,.012),LIGHT)
        fore=segment(side+'_forearm')
        capsule(fore,-.031,.042,.131,SKIN)
        part(fore,'cylinder',(0,0,.097),(.043,.025),DARK)
        ell(fore,[0,0,.152],[.051,.048,.073],SKIN)
        thigh=segment(side+'_thigh')
        capsule(thigh,0,.073,.213,SKIN)
        capsule(thigh,-.081,.095,.142,DARK)
        part(thigh,'cylinder',(0,0,.077),(.091,.025),DARK)
        shin=segment(side+'_shin')
        capsule(shin,0,.054,.207,SKIN)
        ell(shin,[0,0,-.064],[.064,.058,.123],SKIN)
        part(shin,'cylinder',(0,0,.15),(.052,.083),SHOE)
        part(shin,'cylinder',(0,0,.082),(.054,.013),SOLE)
        foot=segment(side+'_foot')
        ell(foot,[.043,0,-.041],[.145,.063,.055],SHOE)
        ell(foot,[.046,0,-.07],[.148,.065,.024],SOLE)
        ell(foot,[0,0,-.013],[.074,.06,.056],SHOE)
        for y in (-.061,.061):
            part(foot,'box',(.055,y,-.039),(.049,.004,.009),SOLE,euler='0 .25 0')


def hinge(start,end,l1,l2,pole):
    """Two-bone IK, flexion toward a bend pole in the limb's plane."""
    u=end-start
    d=max(1e-6,math.sqrt(u@u))
    u=u/d
    a=np.clip((l1*l1-l2*l2+d*d)/(2*d),-l1,l1)
    b=math.sqrt(max(0.,l1*l1-a*a))
    n=pole-u*(pole@u)
    return start+a*u+n*(b/max(math.sqrt(n@n),1.e-6))


class Player:
    def __init__(self):
        self.feet=None
        self.step=None
        self.offsets=np.array([[.13,-.217,.096],[-.14,.217,.096]])
        self.max_arm_span=0.
        self.max_leg_span=0.
        self.steps=0
        self.q=np.empty(4)

    def footwork(self,t,stance,velocity):
        desired=self.offsets.copy()
        desired[:,:2]+=stance
        if self.feet is None: self.feet=desired.copy()
        if self.step is not None:
            start,k,initial,target,duration=self.step
            u=min(1.,(t-start)/duration)
            self.feet[k]=initial+(target-initial)*(u*u*(3-2*u))
            self.feet[k,2]+=.065*math.sin(math.pi*u)
            if u>=1: self.step=None
        if self.step is None:
            error=np.linalg.norm(desired-self.feet,axis=1)
            k=int(error.argmax())
            if error[k]>.12:
                duration=max(.126,.201-.021*np.linalg.norm(velocity))
                target=desired[k].copy()
                target[:2]+=1.45*duration*velocity
                shift=target-self.feet[k]
                target=self.feet[k]+shift*min(1.,.96/np.linalg.norm(shift))
                self.step=t,k,self.feet[k].copy(),target,duration
                self.steps+=1

    def pose(self,d,t,player):
        positions,rotations=d.mocap_pos,d.mocap_quat
        def place(k,p):
            positions[k]=p
            rotations[k]=IDENTITY
        def link(k,a,b):
            positions[k]=(a+b)*.5
            v=b-a
            mj.mju_quatZ2Vec(self.q,v/max(1.e-7,math.sqrt(v@v)))
            rotations[k]=self.q
        body=player.stance
        self.footwork(t,body,player.foot_speed)
        grip=player.center-.452*player.R[:,0]
        # Knees bend when the hand drops. A reach correction keeps the
        # shoulder within arm's length while leaving the planted foot fixed.
        hip=np.array([body[0],body[1],.89-.19*max(0.,1.26-grip[2])])
        # A planted leg constrains the hip during a long cross-over step.
        for i,side in enumerate((-1,1)):
            lateral=hip[:2]-self.feet[i,:2]+[0,.104*side]
            span=math.hypot(*lateral)
            if span>.68:
                hip[:2]-=lateral*((span-.68)/span)
        for i,side in enumerate((-1,1)):
            horizontal=hip[:2]-self.feet[i,:2]+[0,.104*side]
            hip[2]=min(hip[2],self.feet[i,2]+math.sqrt(max(.24,.872**2-horizontal@horizontal)))
        top=hip+[.071,0,.497]
        shoulder_target=grip+.192*SIDE
        if np.linalg.norm(top-shoulder_target)>.638:
            top=hinge(hip,shoulder_target,.502,.638,np.array([.071,0.,.497]))
        place(1,hip)
        link(2,hip,top)
        place(3,top+[.047,0,.206])
        for i,side in enumerate((-1,1)):
            k=4+5*i
            shoulder=top+.192*side*SIDE
            hand=grip if i==0 else top+np.array([.34,.278,-.205])
            self.max_arm_span=max(self.max_arm_span,np.linalg.norm(hand-shoulder))
            elbow=hinge(shoulder,hand,.318,.341,np.array([-.24,.69*side,-1.]))
            link(k,shoulder,elbow)
            link(k+1,elbow,hand)
            socket=hip+.104*side*SIDE
            ankle=self.feet[i]
            self.max_leg_span=max(self.max_leg_span,np.linalg.norm(ankle-socket))
            knee=hinge(socket,ankle,.441,.443,np.array([1.,side*.23,0.]))
            link(k+2,socket,knee)
            link(k+3,knee,ankle)
            place(k+4,ankle)
