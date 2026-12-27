"""Separate MV-BMR variant of the local free-base, four-module swerve model."""
import copy
from xml.etree import ElementTree as ET

import cv2
import mujoco as mj
import numpy as np

from . import ROOT, HOME
from .hardware import cover
from .player import add_player

H=0.665             # Fig. 7
L1,L2,L3=.60,.18,.90-.135  # last link measured to ellipse centre
READY=np.array([0.,-2.43,1.14,.73,np.pi/2])
MARKERS={17:np.array([.431,-.284,.154]), 33:np.array([.431,.284,.154])}
TAG_SIZE=.174
CAMERA_X=13.85
CAMERA_Z=3.55
BASELINE=2.6
WIDTH,HEIGHT=1920,1200
# §4 supplies the focal length and optical format, but no active sensor
# dimensions or extrinsics. Assume an 11 mm diagonal for this 2/3" format.
FOCAL_MM=8.
DIAGONAL_MM=11.
FOV=np.degrees(2*np.arctan(DIAGONAL_MM*HEIGHT/(2*FOCAL_MM*np.hypot(WIDTH,HEIGHT))))


def numbers(x):
    return ' '.join(f'{v:.9g}' for v in x)


def box(parent, pos, halfwidths, rgba, **kw):
    return ET.SubElement(parent,'geom',type='box',pos=numbers(pos),size=numbers(halfwidths),
                         contype='0',conaffinity='0',rgba=rgba,mass='0',**kw)


def add_markers(base):
    # Black/white marker cells are geometry in the rendered images.
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    step=TAG_SIZE/6
    for tag,offset in MARKERS.items():
        corners=cv2.aruco.generateImageMarker(dictionary,tag,6)
        box(base,offset-[.005,0,0],[.004,.105,.105],'1 1 1 1')
        for row,col in zip(*np.nonzero(corners==0)):
            pos=offset+np.array([0.,(col-2.5)*step,(2.5-row)*step])
            box(base,pos,[.001,step*.502,step*.502],'.004 .004 .004 1')


def model(baseline=BASELINE):
    tree=ET.parse(ROOT/'model'/'swerve.xml')
    tree.getroot().set('model','MV-BMR  /  Badminton')
    world=tree.find('worldbody')
    for mesh in tree.findall('asset/mesh'):
        mesh.set('file',str(ROOT/'model'/mesh.get('file')))
    def body(name):
        return tree.find(f".//body[@name='{name}']")
    def geom(name):
        return tree.find(f".//geom[@name='{name}']")
    base=body('base')
    base.set('pos',numbers([*HOME,.27]))
    body('shoulder').set('pos','0 0 .315')
    body('racket').set('pos','.33 0 0')
    tree.find(".//joint[@name='j2']").set('range','-3.08 1.55')
    # Preserve the chassis/wheel suspension clearance under an 86 cm deck.
    cover(tree,body)
    ET.SubElement(body('wrist_roll'),'geom',type='cylinder',pos='.265 0 0',
                  size='.017 .068',euler='0 1.570796 0',rgba='.10 .14 .16 1',mass='.026')
    add_markers(base)
    for motor,torque in zip(tree.findall('actuator/motor')[:5],[100,170,90,46,16]):
        u=torque/float(motor.get('gear'))
        motor.set('ctrlrange',numbers([-u,u]))
    for camera,y in zip(['left','right'],[-baseline/2,baseline/2]):
        c=tree.find(f".//camera[@name='{camera}']")
        c.set('pos',numbers([CAMERA_X,y,CAMERA_Z]))
        c.set('xyaxes','0 1 0 -.135 0 1')
        c.set('fovy',str(FOV))
    # The free-joint origin is the cork. Keep the model's 9 mm inertial
    # offset so off-axis impacts also turn the shuttle. Discrete string contact
    # is solved in physics.py only. Never also solve it in MuJoCo.
    ball=body('shuttlecock')
    for g in ball.findall('geom'):
        g.attrib.update(contype='0',conaffinity='0')
    for name in ('cork','skirt_collision'):
        # Existing solid arm links, wheel hubs and shaft use bit 1. The
        # skirt is flexible; only the cork makes a rigid frame impact (32).
        mask=1|8|16|(32 if name=='cork' else 0)
        geom(name).attrib.update(conaffinity=str(mask),solref='.006 .65')
        ET.SubElement(tree.find('contact'),'pair',geom1='floor',geom2=name,condim='3',
                      friction='.5 .5 .001 .0001 .0001',solref='.005 .60')
    geom('cork').set('rgba','.96 .96 .94 1')
    tree.find('contact').remove(tree.find(".//pair[@geom2='cork']"))
    # A stiff rubber contact and higher tangential impedance limit the
    # artificial sliding of a driven wheel on the default soft floor.
    tree.find('option').set('impratio','5')
    for pair in tree.findall("contact/pair[@geom1='floor']"):
        pair.attrib.update(solref='.006 1',solimp='.96 .995 .001')
    geom('racket_collision').attrib.update(contype='0',conaffinity='0')
    for g in body('racket').findall('geom'):
        if g.get('name','').startswith('racket_rim_'):
            g.attrib.update(contype='32',conaffinity='0',solref='.003 .55')
    for g in base.findall('geom'):
        # Sheet metal and pedestal are solids for a missed shuttle. They
        # add no mass and cannot collide with the existing suspension.
        if g.get('mass')=='0' and g.get('type') in ('box','mesh') and g.get('contype')=='0':
            g.set('contype','16')
    for g in world.findall('geom'):
        if g.get('type')=='cylinder' and g.get('pos') in ('0 -3.05 0.78','0 3.05 0.78'):
            g.attrib.update(contype='8',conaffinity='0')
    # Replace decorative court lines and the straight top cord by
    # regulation-width markings and a gently sagging line of tape.
    geom('net_tape').set('rgba','1 1 1 0')
    geom('net_tape').attrib.update(contype='0',conaffinity='0')
    # A compliant static net and individual tape segments have their own
    # collision bit. Neither the ball nor the net can trigger a racket hit.
    geom('net').attrib.update(contype='8',conaffinity='0',pos='0 0 1.14',
                              size='.004 3.05 .37',solref='.007 1')
    for g in world.findall('geom'):
        if g.get('type')=='box' and g.get('pos','').endswith(' 0.003'):
            g.set('rgba','.935 .955 .94 1')
    for k in range(32):
        y1,y2=-3.05+k*6.1/32,-3.05+(k+1)*6.1/32
        z1,z2=[1.524+.026*(y/3.05)**2-.019 for y in (y1,y2)]
        obj=box(world,[0,(y1+y2)/2,(z1+z2)/2],[.007,.0954,.019],'.96 .98 1 1')
        obj.attrib.update(contype='8',conaffinity='0',solref='.005 .95')
        obj.set('euler',numbers([np.arctan2(z2-z1,y2-y1),0,0]))
    # Matte indoor back wall gives an unmarked shuttle a realistic background.
    box(world,[-10.55,0,4.75],[.05,6.05,4.75],'.072 .125 .169 1')
    for y in range(-6,7,2):
        box(world,[-10.48,y,4.75],[.02,.015,4.75],'.097 .155 .19 1')
    box(world,[0,6.02,4.75],[10.6,.04,4.75],'.06 .11 .16 1')
    box(world,[0,5.96,1.1],[10.6,.024,.025],'.05 .56 .52 1')
    # Opponent is an externally driven racket. Its motion never reaches the
    # receiver except through vision and delayed inertial telemetry.
    player=ET.SubElement(world,'body',name='player',mocap='true')
    for g in body('racket').findall('geom'):
        if g.get('name')=='racket_collision': continue
        obj=copy.deepcopy(g)
        name=obj.attrib.pop('name',None)
        if name and 'rim' in name: obj.set('rgba','.96 .16 .08 1')
        obj.attrib.update(contype='32' if name and 'rim' in name else '0',conaffinity='0')
        player.append(obj)
    ET.SubElement(player,'geom',type='capsule',fromto='-.18 0 0 0 0 0',
                  size='.016',rgba='.15 .18 .22 1',contype='0',conaffinity='0')
    box(player,[0,.014,0],[.023,.011,.012],'.04 .48 .42 1')
    add_player(world)
    m=mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'))
    m.vis.global_.offwidth=WIDTH
    m.vis.global_.offheight=HEIGHT
    m.vis.quality.offsamples=4
    assert (m.nq,m.nv,m.nu)==(27,25,13)
    return m
