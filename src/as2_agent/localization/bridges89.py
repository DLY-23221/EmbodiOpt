"""Straight global passage edges, retaining the live opening and swept box tests."""
import math
import cv2
import numpy as np

from as2_agent.navigation.grid50 import Scene, M, D, L, B
from as2_agent.navigation.footprint50 import separation
from as2_agent.navigation.lattice50 import sweep, dense
from as2_agent.navigation.passage65 import openings
from as2_agent.navigation.tune63 import NARROW_WIDTH, NARROW_MAX_GAP


def bridges(floor, measured, distance, clearance):
    # A bridge is indivisible in A*. No turns or goals halfway through it.
    # Require enough space to align the entire body at both ends.
    wide=distance>=clearance
    if not measured.any() or not wide.any():
        return {}
    turn=distance>=math.hypot(L,B)+math.sqrt(2)*D
    observed=np.pad(measured.astype(bool),M)
    blocked=np.pad(~floor.astype(bool),M,constant_values=True)
    edges={}
    for step in (np.array([1,0]),np.array([0,1]),np.array([1,1]),np.array([1,-1])):
        axis=step/np.linalg.norm(step)
        yaw=math.atan2(axis[1],axis[0])
        # Prefilter only. Unknown space and room boundaries count as obstacles.
        offsets=np.moveaxis(np.mgrid[-11:12,-11:12],0,-1)*D
        kernel=separation(offsets@axis,offsets@np.array([-axis[1],axis[0]]),
                          yaw,half=NARROW_WIDTH/2)<=0.
        fits=cv2.erode(floor,kernel.astype(np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        slots=fits&~wide
        for mid in np.argwhere(slots&~np.roll(slots,step,axis=(0,1))):
            ends=[]
            for sign in (-1,1):
                p=mid.copy()
                while fits[tuple(p)] and not turn[tuple(p)]:
                    p+=step*sign
                if turn[tuple(p)]:
                    ends.append(p)
            if len(ends)!=2:
                continue
            a,b=ends
            if tuple(b) in edges.get(tuple(a),{}):
                continue
            # Detect jambs from real structure only. Unknown cells cannot
            # manufacture a doorway or trigger the narrow envelope.
            back=min(int(abs(mid-a).max()),round(.75/(D*np.linalg.norm(step))))
            center=mid-step*back
            i,j=center
            roi=np.s_[i:i+2*M+1,j:j+2*M+1]
            scene=Scene(observed[roi],~blocked[roi],yaw)
            candidates=openings(scene,axis*2.,minimum=NARROW_WIDTH)
            gaps=[o for o in candidates if abs((o.center-(mid-center)*D)@axis)<.45
                  and abs(o.center@np.array([-axis[1],axis[0]]))<=D
                  and math.cos(o.angle-yaw)>.94 and o.width>=NARROW_WIDTH]
            if not gaps:
                continue
            width=min(o.width for o in gaps)
            half=NARROW_WIDTH/2 if width<=NARROW_MAX_GAP else B
            # Full padded map, including both ends of long corridors.
            lo=np.minimum(a,b)-12
            hi=np.maximum(a,b)+13
            pts=np.argwhere(blocked[tuple(slice(x+M,y+M) for x,y in zip(lo,hi))])
            scene.hits=(pts+lo-a)*D
            poses=dense(np.array([[0.,0.,yaw],[*((b-a)*D),yaw]]))
            if sweep(scene,poses,half_width=half)!="CLEAR":
                continue
            line=[tuple(p) for p in a+np.arange(int(abs(b-a).max())+1)[:,None]*step]
            edges.setdefault(line[0],{})[line[-1]]=line
            edges.setdefault(line[-1],{})[line[0]]=line[::-1]
    return edges
