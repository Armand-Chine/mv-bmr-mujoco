"""Non-contact exterior surfaces from the layout visible in MV-BMR Fig. 7.

All inertias and tyre contact geometry reside in the mechanical model. Visual
fixtures are attached to the appropriate moving bodies and have zero mass.
"""
from xml.etree import ElementTree as ET
import math

CARBON='.047 .058 .078 1'
METAL='.46 .53 .57 1'
PAINT='.74 .77 .79 1'
BRASS='.78 .42 .063 1'
BLACK='.012 .016 .02 1'
RED='.74 .04 .055 1'


def fmt(x):
    return ' '.join(f'{v:.8g}' for v in x)


def part(body,typ,pos,size,color,**etc):
    return ET.SubElement(body,'geom',type=typ,pos=fmt(pos),size=fmt(size),
                         rgba=color,contype='0',conaffinity='0',mass='0',**etc)


def cover(tree,body):
    base=body('base')
    def box(p,size,color,**kw): return part(base,'box',p,size,color,**kw)
    def motor(parent,p,r,h,color): return part(parent,'cylinder',p,(r,h),color)
    # Extrusions support the steering motors, leaving clearance for the forks.
    box([0,0,.046],[.32,.25,.013],METAL)
    box([0,0,.068],[.315,.237,.012],CARBON)
    for side in (-1,1):
        for dy in (-.04,.04):
            x=side*.34+dy
            box([x,0,.006],[.021,.41,.021],CARBON)
            box([x,0,.028],[.005,.41,.001],BLACK)
        y=side*.257
        box([0,y,.046],[.36,.015,.021],METAL)
        box([0,y+side*.016,.045],[.33,.001,.006],CARBON)
        for x in (-.22,-.115,0,.115,.22):
            box([x,y+side*.018,.045],[.007,.002,.009],METAL)
        box([0,side*.284,.005],[.43,.012,.011],CARBON)
        box([side*.405,0,.029],[.018,.393,.025],PAINT)
        # Battery, power distribution and the recessed back of the housing.
        box([side*.288,0,.107],[.079,.196,.046],PAINT)
        box([side*.289,0,.154],[.054,.121,.0015],METAL)
        box([side*.289,0,.17],[.007,.058,.007],CARBON)
        for dy in (-.057,.057):
            box([side*.289,dy,.162],[.007,.007,.009],BLACK)
    motor(base,(.317,.155,.164),.021,.013,CARBON)
    motor(base,(.317,.155,.184),.017,.012,RED)
    # Four independent wheel modules. Only the lower yoke turns in yaw.
    for label,x,y in (('fl',.34,.31),('fr',.34,-.31),('rl',-.34,.31),('rr',-.34,-.31)):
        parent=body('wheel_'+label+'_fork')
        motor(base,(x,y,.043),.061,.018,CARBON)
        motor(base,(x,y,.093),.045,.036,BRASS)
        motor(base,(x,y,.132),.041,.006,METAL)
        motor(base,(x,y,.156),.032,.019,CARBON)
        for s in (-1,1):
            box([x+s*.054,y,.078],[.006,.049,.051],PAINT)
            part(parent,'box',(0,s*.069,.066),(.021,.008,.067),METAL)
        part(parent,'box',(0,0,.129),(.05,.081,.011),CARBON)
        part(parent,'box',(0,-.086,.024),(.043,.015,.052),CARBON)
        for dz in (0,.02,.04,.06):
            part(parent,'box',(0,-.103,dz),(.034,.003,.002),BLACK)
    # Trapezoidal stiffeners on both sides of the arm pedestal.
    asset=tree.find('asset')
    vertices=[(x,y,z) for y in (-.008,.008) for x,z in
              ((-.234,.07),(.234,.07),(.09,.268),(-.09,.268))]
    ET.SubElement(asset,'mesh',name='pedestal_plate',vertex=fmt(c for v in vertices for c in v))
    box([0,0,.168],[.118,.136,.096],CARBON)
    for side in (-1,1):
        part(base,'mesh',(0,side*.142,0),(1,),CARBON,mesh='pedestal_plate')
        box([side*.155,0,.17],[.011,.136,.118],PAINT,
            euler=fmt([0,-side*math.atan(.72),0]))
        box([side*.088,0,.261],[.01,.152,.012],METAL)
        for x,z in [(-.2,.092),(.2,.092),(-.076,.245),(.076,.245)]:
            part(base,'cylinder',(x,side*.151,z),(.007,.003),METAL,euler='1.570796 0 0')
    box([0,0,.266],[.107,.125,.012],BLACK)
    motor(base,(0,0,.282),.086,.008,METAL)
    # Thin red perimeter and off-white string bed on the robot's own racket.
    for g in body('racket').findall('geom'):
        name=g.get('name','')
        if name.startswith('racket_rim'):
            g.set('rgba',RED if int(name[-2:])%10<8 else CARBON)
        elif name=='racket_collision':
            g.set('rgba','.80 .82 .79 .18')
