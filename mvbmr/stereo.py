"""Subpixel refinement of a matched cork, using only two noisy RGB crops.

The detector and crop coordinates determine the epipolar windows. Both
coordinates move by half of the disparity residual, preserving the mean ray.
All inputs refer to the current stereo packet. No simulator or time argument.
"""
import math
import numpy as np


def window(r):
    a=np.arange(-r,r+1,dtype=np.float32)
    return np.exp(-.5*(a[:,None]**2+a[None,:]**2)/(.60*r)**2)


WEIGHTS={r:window(r) for r in (6,12,24)}


def refine(crops,boxes,pair,scale=1):
    """Symmetric Lucas-Kanade disparity step on the native-resolution images.

    Boxes use coordinates in the network input at scale 1/scale. The pair
    uses full sensor coordinates and has already passed detection checks.
    If an edge clips the support or the match is unreliable, keep the boxes.
    """
    if scale not in (1,2,4): raise ValueError('Expected a 1, 2 or 4-fold crop')
    if (len(crops)!=2 or boxes.shape[0]!=2 or abs(pair[0,1]-pair[1,1])>1.6
            or min(boxes[:,3])<.11): return pair
    x,y=boxes[0,:2]*scale-.5
    u,v=boxes[1,:2]*scale-.5
    # The vertical translation is exactly the difference between crop
    # origins. Rectification fixes it, unlike the horizontal disparity.
    k=int(round(float(y-v-pair[0,1]+pair[1,1])))
    dx=float(x-u)
    j=round(dx)
    cx=round(float(x+u+j)*.5)
    cy=round(float(y+v+k)*.5)
    h,w=crops[0].shape[:2]
    r=min(24,6*scale)
    if min(cx,cy,cx-j,cy-k,w-1-cx,h-1-cy,w-1-cx+j,h-1-cy+k)<=r+1: return pair
    # Soft emphasis on the bright cork. The common intensity across colour
    # channels is less sensitive to the orange shirt and coloured floor.
    L=crops[0][cy-r:cy+r+1,cx-r-1:cx+r+2].min(axis=2).astype(np.float32)
    R=crops[1][cy-k-r:cy-k+r+1,cx-j-r-1:cx-j+r+2].min(axis=2).astype(np.float32)
    grad=.25*((L[:,2:]-L[:,:-2])+(R[:,2:]-R[:,:-2]))
    step=R[:,1:-1]-L[:,1:-1]
    weighted=WEIGHTS[r]*grad
    energy=float((weighted*grad).sum())
    if energy<1100.:return pair
    # Damping compensates finite differences at a sub-pixel step edge.
    motion=.83*float((weighted*step).sum())/energy
    correction=j-dx+motion
    if not math.isfinite(correction) or abs(motion)>1.3: return pair
    # Retain some detector evidence even on textured background edges.
    change=.40*min(.78,max(-.78,correction))
    if pair[0,0]-pair[1,0]+2*change<=0:return pair
    refined=pair.copy()
    refined[0,0]+=change
    refined[1,0]-=change
    return refined
