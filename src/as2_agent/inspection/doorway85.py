"""Select a temporary exterior camera position from a measured entrance.

This detector measures the gap in the current binding. MeetingVisit can
verify it against other structures before re-anchoring the odometry frame.
"""
import math
from collections import deque

import numpy as np

from as2_agent.navigation.grid50 import D, rot
from path6 import MID


def pending_cells(evidence):
    """Extra samples for matching the surveyed jambs, never occupied cells."""
    # The third column is the cluster's streak. A cell may occur more than once.
    rows=((evidence or {}).get("evidence19") or {}).get("pending",[])
    points=np.asarray(rows,float).reshape(-1,3)
    return np.unique(points[points[:,2]>0,:2],axis=0)*D


def through_floor(live):
    """Use measured ground only. Neither add nor erase ground based on pending returns."""
    free=live.observed63 & ~(live.occupied63|live.warning63)
    return (np.argwhere(free)-MID)*D


def measured_jambs(door,outline,hits,*,anchored=False):
    """Corroborate fresh returns on both sides with the pre-overlay contour."""
    ends=[]
    for side in (-door.width/2,door.width/2):
        def near(points,pad=0.):
            u,v=points.T
            return points[(abs(u-side)<.10+pad)&(abs(v)<.20+pad)]
        edge=near(hits)
        if len(edge)<3 or len(near(outline,D/math.sqrt(2)))<3:
            return None
        # Measure at the surveyed plane. The open leaf, furniture and the
        # approach wall at other depths cannot shrink the aperture here.
        band=edge[abs(edge[:,1])<=D*1.3]
        # An existing registration needs corroboration, not a fresh fit.
        # Still require current evidence and a local outline on BOTH sides.
        if len(band)<(1 if anchored else 2):
            return None
        ends.append(np.median(band,axis=0))
    return np.array(ends)


class DoorView:
    def __init__(self,door,goal,*,source_pose=None,exiting=False):
        ends=np.asarray(door,float)
        self.mid=ends.mean(axis=0)
        self.width=math.dist(*ends)
        self.along=(ends[1]-ends[0])/self.width
        self.out=np.array([self.along[1],-self.along[0]])
        self.goal=np.array(goal,float)
        # out points toward the sensor side. An exit goal lies across the door.
        self.exiting=exiting
        if ((self.goal[:2]-self.mid)@self.out<0)!=exiting:
            self.out*=-1
        self.axes=np.column_stack((self.along,self.out))
        self.offset=(self.goal[:2]-self.mid)@self.axes
        # A relocated photo stop supersedes the original field position.
        # Compare projections so reversing the jamb order has no effect.
        self.toward_old=0. if source_pose is None else float(
            (np.asarray(source_pose[:2])-self.goal[:2])@self.along)
        self.samples=deque(maxlen=6)
        self.lock=None
        self.target=self.goal.copy()

    def candidate(self,live,pose):
        """Match a unique pair of supported jambs before any atlas overlay."""
        if not all(hasattr(live,k) for k in ('observed63','occupied63','warning63')):
            return None
        base=(pose[:2]-self.mid)@self.axes
        body=rot(pose[2]).T@self.axes
        outline=live.relative(live.boundary())@body+base
        u,v=outline.T
        band=outline[(abs(u)<self.width+.95)&(v>=-.20)&(v<=.65)]
        if len(band)<8:
            return None
        band=band[band[:,0].argsort()]
        # The limits apply to the camera waypoint only, never to passage width.
        gaps=np.flatnonzero(abs(np.diff(band[:,0])-self.width)<=.16)
        matches=[]
        for j in gaps:
            a,b=band[j:j+2]
            centre=(a+b)*.5
            if abs(centre[0])>.55 or abs(a[1]-b[1])>.20:
                continue
            def supported(edge,sign):
                run=(band[:,0]-edge[0])*sign
                side=run[(run>=0)&(run<.5)&(abs(band[:,1]-edge[1])<.16)]
                return len(side)>=4 and side.max()>=.14
            if supported(a,-1) and supported(b,1):
                matches.append((centre,b[0]-a[0]))
        if len(matches)!=1:
            return None
        centre,width=matches[0]
        # A hole in the rolling map is insufficient. Require independent
        # current hits on the frame and real floor beyond the opening.
        def points(mask):
            return ((np.argwhere(mask)-MID)*D)@body+base-centre
        u,v=points(live.occupied63).T
        if np.count_nonzero((abs(abs(u)-width*.5)<.32)&(abs(v)<.20))<3:
            return None
        u,v=points(live.observed63 & ~live.occupied63 & ~live.warning63).T
        floor=u[(abs(u)<width*.33)&(v<-.18)&(v>-.90)]
        if len(floor)<8 or np.ptp(floor)<.15:
            return None
        return np.r_[centre,width]

    def surveyed_candidate(self,live,pose,evidence):
        """Recover a frame fragmented by returns at other depths. Never clear an obstacle."""
        base=(pose[:2]-self.mid)@self.axes
        body=rot(pose[2]).T@self.axes
        outline=live.relative(live.boundary())@body+base
        u,v=outline.T
        band=u[abs(v)<=D]
        left,right=band[band<0],band[band>=0]
        if not len(left) or not len(right) or abs(right.min()-left.max()-self.width)>.16:
            return None
        pending=pending_cells(evidence)
        hits=np.vstack(((np.argwhere(live.occupied63)-MID)*D,pending))
        ends=measured_jambs(self,outline,hits@body+base)
        if ends is None:
            return None
        centre=ends.mean(axis=0)
        width=ends[1,0]-ends[0,0]
        if abs(width-self.width)>.16 or abs(centre[0])>.10:
            return None
        u,v=(through_floor(live)@body+base-centre).T
        beyond=u[(abs(u)<width*.33)&(v<-.18)&(v>-.90)]
        if len(beyond)<8 or np.ptp(beyond)<.15:
            return None
        return np.r_[centre,width]

    def observe(self,live,pose,stamp,evidence=None):
        if self.lock is not None:
            return False
        if self.exiting:
            along,depth=(pose[:2]-self.mid)@self.axes
            if not 0.<depth<=1.85 or abs(along)>1.25:
                return False
        elif math.dist(pose[:2],self.goal[:2])>1.25:
            return False
        if self.samples and stamp<=self.samples[-1][0]:
            return False
        if evidence is not None and (not evidence.get("registered") or evidence.get("scan_ns")!=stamp):
            self.samples.clear()
            return False
        sample=self.candidate(live,pose)
        if sample is None and evidence is not None and all(hasattr(live,k) for k in
                                                          ("observed63","occupied63","warning63")):
            sample=self.surveyed_candidate(live,pose,evidence)
        if sample is None:
            self.samples.clear()
            return False
        if self.samples and np.linalg.norm(sample[:2]-self.samples[-1][1][:2])>=.08:
            self.samples.clear()
        self.samples.append((stamp,sample))
        recent=[v for t,v in self.samples if stamp-t<=800_000_000
                and np.linalg.norm(v[:2]-sample[:2])<.08]
        if len(recent)<3:
            return False
        along,depth,width=np.median(recent,axis=0)
        # Prefer the most complete view as the second jamb comes into sight.
        if abs((pose[:2]-self.mid)@self.along-along)>.65:
            return False
        return self.restore(dict(along_m=float(along),depth_m=float(depth),
                                 width_m=float(width),frames=len(recent)))

    def restore(self,measurement):
        """Reconstruct the goal from the original station and bounded evidence."""
        if not isinstance(measurement,dict):
            return False
        fields=[measurement.get(k) for k in ('along_m','depth_m','width_m','frames')]
        if not all(type(x) in (int,float) and math.isfinite(x) for x in fields):
            return False
        u,v,width,frames=fields
        # Keep the original bound on jamb displacement for exit scans.
        # No indoor camera position is needed to register the doorway.
        stand=(.60 if self.exiting else self.offset[1])-v
        if (type(frames)!=int or not 3<=frames<=self.samples.maxlen or abs(u)>.55
                or not -.20<=v<=.65 or abs(width-self.width)>.16 or stand<.48):
            return False
        if self.exiting:
            self.centre=self.mid+self.axes@[u,v]
            self.lock=measurement.copy()
            return True
        # Intersect the taught camera direction with the measured door plane.
        forward=rot(self.goal[2])[:,0]
        if forward@self.out>-.85:
            return False
        shift=float(u-self.offset[0]+stand*(forward@self.along)/(forward@self.out))
        if abs(shift)>.60:
            return False
        if shift*self.toward_old>0:
            # Aim at the measured opening from the earlier stop without
            # sending the robot back down the wall towards the old stop.
            shift=0.
        self.target[:2]=self.goal[:2]+self.along*shift
        self.centre=self.mid+self.axes@[u,v]
        self.lock=measurement.copy()
        return True

    def heading(self,pose):
        return math.atan2(*(self.centre-pose[:2])[::-1])
