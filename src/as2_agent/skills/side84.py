"""Live LiDAR support for unresolved lateral visual detections in active missions."""
import math
from collections import deque

import cv2
import numpy as np

from bearing44 import ray
from depth43 import TL, TC, RC, K, D, R2MAX, X_BIAS, X_SCALE
from as2_agent.navigation.grid50 import rot
from identity43 import overlap as box_overlap
from as2_agent.navigation.proof57 import side_observation_reason, side_review_reason
from as2_agent.navigation.proof57 import PERSON_REVIEW_MIN, PERSON_TRACK_MIN, tiny_box

STEP = 3
BINS = 180//STEP
LAYER_CONFLICTS = frozenset(("MIXED_DEPTH","TWO_LAYERS","WIDE_DEPTH"))
# Limit of the monotone radial branch in depth43.project_pair, including
# both integer pixel roundings. A clamped bearing does not extend coverage.
_reach_px=K[0,0]*math.sqrt(R2MAX)*(1+D[0]*R2MAX+D[1]*R2MAX**2)
_primary_limits=np.rint(K[0,2]+np.array([-_reach_px,_reach_px]))
_alternate_limits=np.rint((_primary_limits-960)*X_SCALE+960+X_BIAS)
_left,_right=min(_primary_limits[0],_alternate_limits[0]),max(_primary_limits[1],_alternate_limits[1])


def sector(box,*,station=False):
    """Enclose both sides of the box, widening for the camera edge and the baseline."""
    l,t,r,b = box
    side = 1 if r<=700 else -1 if l>=1240 else 0
    if not side and station:
        side = 1 if l+r<=1920 else -1
    if not side or not (0<=l<r<=1920 and 0<=t<b<=1080):
        return None
    angles = [ray(u,v) for u in (l,r) for v in (t,(t+b)/2,b)]
    if None in angles:
        return None
    lo = STEP*math.floor((min(side*a for a in angles)-12)/STEP)
    hi = STEP*math.ceil((max(side*a for a in angles)+12)/STEP)
    # Clipped image edges have no outer visual endpoint. Cover the full side.
    if l<=3 or r>=1917:
        hi = 90
    if lo<(-90 if station else 10) or hi>90:
        return None
    return side,lo,hi


def profile(body,scene,points=None,*,projected=None):
    """Live ray coverage. Static map cells have no camera correspondence."""
    xyz = body - TL
    x,y,z = xyz.T
    dist = np.hypot(x,y)
    # Require rays crossing the near field in two height bands. Distant floor
    # and ceiling endpoints can prove coverage but are not near obstacles.
    # Asymmetric about the sensor: at 1.05 m, sample from -0.17 m to
    # +0.50 m in body coordinates, above the floor and below the upper envelope.
    keep = (x>0)&(dist>=1.05)&(z>=-.24*dist)&(z<=.40*dist)
    def indices(x,y):
        return np.floor((np.degrees(np.arctan2(y,x))+90)/STEP).astype(int).clip(0,BINS-1)
    k = indices(x[keep],y[keep])
    d,h = dist[keep],z[keep]
    below = np.bincount(k[h<-.02*d],minlength=BINS)
    above = np.bincount(k[h>.02*d],minlength=BINS)
    nearest = np.full(BINS,8.)
    np.minimum.at(nearest,k,d)
    if projected is not None:
        # A nearer surface can be unrelated to the silhouette. Only let the
        # image separate it when independent rays reach the far side of the
        # probe in BOTH height bands. Never infer clear space from missing data.
        far=d>=2.
        through=np.minimum(np.bincount(k[far&(h<-.02*d)],minlength=BINS),
                           np.bincount(k[far&(h>.02*d)],minlength=BINS))>=3
        nearest[through]=8.
        np.minimum.at(nearest,k[far],d[far])
        candidates=~far & through[k]
        if points is not None and candidates.any():
            projected.append(body[keep][candidates]*1000.)
    # Include *unconfirmed* candidates after chassis, joint and ground filtering.
    # Raw close points include the lidar housing. Never count those as clear rays.
    if points is not None:
        local = points[:,:2]*.001
    else:
        raw=(x>0)&(body[:,2]>-.20)&(body[:,2]<.65)
        if projected is not None:
            # A mission without points64 must still check pixel height.
            # Keep the independent two-band coverage requirement above.
            short=(raw|keep)&(dist<2.)
            if short.any():
                projected.append(body[short]*1000.)
            raw &= ~short
        local = body[raw,:2]
    if len(local):
        x,y = (local-TL[:2]).T
        front = x>0
        np.minimum.at(nearest,indices(x[front],y[front]),np.hypot(x[front],y[front]))
    return nearest,np.minimum(above,below)


def near_pixels(points):
    """Associate short-range returns with the image, never infer a metric
    person position here. Keep ambiguous/unprojectable returns in the sector."""
    if not len(points):
        return None
    xyz = points[:,:3]*.001
    cam = (xyz-TC) @ RC
    x,y = (xyz[:,:2]-TL[:2]).T
    az = np.degrees(np.arctan2(y,x))
    dist = np.hypot(x,y)
    uv = np.full((len(points),2),np.nan)
    ok = (cam[:,2]>.05)&((cam[:,:2]**2).sum(axis=1)<R2MAX*cam[:,2]**2)
    xy = cam[ok,:2]/cam[ok,2,None]
    r2 = (xy**2).sum(axis=1)
    uv[ok] = xy*(1+D[0]*r2+D[1]*r2**2)[:,None]*K.diagonal()[:2]+K[:2,2]
    return az,dist,uv[:,0],uv[:,1]


def head_matches(points,reference):
    """Identify likely head echoes without clearing any mapped obstacles."""
    match=np.zeros(len(points),bool)
    if reference is None or not len(points) or points.shape[1]!=5:
        return match
    x,y,_,height,sign=points.T
    ids=np.flatnonzero((sign>0)&(x>=350)&(x<=480)&(abs(y)<=100)&
                       (height>=330)&(height<=460))
    if not len(ids):
        return match
    xyz=points[ids,:3]
    vec=xyz-1000.*TL
    length=np.linalg.norm(vec,axis=1)
    unit=vec/length[:,None]
    # Both independently recorded blank references must support the head
    # direction AND the position. No learning from a stationary obstacle.
    deviation=np.maximum(*(tree.query(unit)[0] for tree in reference.head_rays))
    separation=np.maximum(*(tree.query(xyz)[0] for tree in reference.xyz_trees))
    match[ids]=((length>=85)&(length<=175)&(deviation<=math.radians(3.))&(separation<=36))
    return match


def associated_profile(near,box,mask,distances):
    """Conservative proximity bounds, never a metric person measurement."""
    if near is None:
        return distances,dict(inside=0,outside=0,unprojected=0)
    az,dist,u,v = near
    l,t,r,b = box
    alt = (u-960)*X_SCALE+960+X_BIAS
    # Allow either camera projection, including clipped image boundaries.
    overlap = ((l<=3)|(np.maximum(u,alt)>=l-20)) & ((r>=1917)|(np.minimum(u,alt)<=r+20))
    overlap &= ((t<=3)|(v>=t-20)) & ((b>=1077)|(v<=b+20))
    valid=np.isfinite(u)
    # On complete silhouettes require support in the actual segmentation,
    # not just its bounding rectangle. Keep the whole interval between the
    # two projections plus the existing 20 px calibration allowance.
    if (mask is not None and mask.shape==(1080,1920) and
            l>3 and r<1917 and t>3 and b<1077 and np.any(valid&overlap)):
        roi=mask[t:b,l:r].astype(np.uint8,copy=False)
        if cv2.countNonZero(roi):
            ids=np.flatnonzero(overlap&valid)
            integral=cv2.integral(roi)
            x0=np.clip(np.floor(np.minimum(u[ids],alt[ids])-20).astype(int)-l,0,r-l)
            x1=np.clip(np.ceil(np.maximum(u[ids],alt[ids])+21).astype(int)-l,0,r-l)
            y0=np.clip(np.floor(v[ids]-20).astype(int)-t,0,b-t)
            y1=np.clip(np.ceil(v[ids]+21).astype(int)-t,0,b-t)
            overlap[ids]=(integral[y1,x1]-integral[y0,x1]-integral[y1,x0]+integral[y0,x0])>0
    keep=overlap|~valid
    result=distances.copy()
    bins=np.floor((az[keep]+90)/STEP).astype(int).clip(0,BINS-1)
    np.minimum.at(result,bins,dist[keep])
    return result,dict(inside=int((overlap&valid).sum()),outside=int((~keep).sum()),
                       unprojected=int((~valid).sum()))


class SideReview:
    def __init__(self):
        self.history = deque(maxlen=3)
        self.bearings = {}
        self.returns = {}
        self.body = None
        self.epoch = None
        self.reference = None
        self.blind_hits = np.empty((0,2))

    def update(self,r,body,scene,pose,points):
        epoch = (r.get("task"),r.get("path",{}).get("map47",{}).get("epoch"))
        if self.epoch!=epoch:
            self.epoch = epoch
            self.history.clear()
            self.bearings.clear()
        self.body = body
        # Clipped silhouettes have no outer image boundary. Retain a separate
        # blind-side obstruction check, never turn a map cell into a range.
        self.blind_hits=(scene.relative(scene.hits)-TL[:2] if len(scene.hits)
                         else np.empty((0,2)))
        if body is None or not len(body):
            self.history.clear()
            self.bearings.clear()
            self.returns.clear()
            return
        self.bearings = {tid:last for tid,last in self.bearings.items()
                         if 0<r["stamp_ns"]-last[0]<=350_000_000}
        if self.history:
            stamp,last = self.history[-1][:2]
            if (not 35_000_000<=r["stamp_ns"]-stamp<=200_000_000
                    or abs(math.remainder(pose[2]-last[2],math.tau))>.05 or np.linalg.norm(pose[:2]-last[:2])>.06):
                self.history.clear()
        self.returns = {key:h for key,h in self.returns.items()
                        if self.history and h[-1][0]==self.history[-1][0]}
        # Keep sensor points in 3-D until they have been tested against a
        # specific observation. Do not collapse the whole sector to one hit.
        projected=[]
        if points is not None and len(points):
            # points64 precedes the map's self filter. A return inside the
            # chassis cannot be a torso outside it. Only exclude the inner
            # core from person association, never edit obstacle or pit data.
            if points.shape[1]==5:
                inside=((points[:,4]>0)&(points[:,0]>=0)&(points[:,0]<=350)
                        &(np.abs(points[:,1])<=165)&(np.abs(points[:,2])<=120))
                inside |= head_matches(points,self.reference)
                if inside.any():
                    r.setdefault("mission78",{})["body_echoes"]=int(inside.sum())
                    points=points[~inside]
            # Use the same test on both sides of the old 540 mm boundary.
            # Negative returns belong to the terrain layer, never a torso.
            if points.shape[1]==5:
                points=points[points[:,4]>0]
            short = (points[:,0]>1000*TL[0]) & (points[:,0]<=1000*TL[0]+2000)
            if short.any():
                projected.append(points[short,:3])
                points = points[~short]
        distances,counts=profile(body,scene,points,projected=projected)
        near=near_pixels(np.vstack(projected)) if projected else None
        self.history.append((r["stamp_ns"],pose.copy(),distances,counts,near,[],points is None))

    def observe_return(self,row,side,start,stop,radius):
        """Track a nearby surface in odometry. Its range is NOT a pedestrian range."""
        row["side_motion"]="UNRESOLVED"
        if not row.get("id") or self.body is None or not .8<radius<1.6:
            return
        stamp,pose=self.history[-1][:2]
        # Use a live cluster in odometry, including when turning.
        xyz=self.body
        x,y,z=xyz.T
        mask=(x>TL[0])&(z>-.17)&(z<.50)&(side*y>0)
        pts=xyz[mask]
        x,y=(pts[:,:2]-TL[:2]).T
        angle=np.degrees(np.arctan2(y,x))
        dist=np.hypot(x,y)
        take=(angle>=start)&(angle<stop)&(np.abs(dist-radius)<=.10)
        if take.sum()<3:
            return
        pts=pts[take]
        anchor=pts[np.argmin(np.abs(dist[take]-radius)),:2]
        patch=pts[np.sum((pts[:,:2]-anchor)**2,axis=1)<=.08**2]
        if len(patch)<3:
            return
        xy=np.median(patch[:,:2],axis=0)
        world=xy@rot(pose[2]).T+pose[:2]
        row["return_xy_m"]=xy.round(3).tolist()
        row["return_xy_odom_m"]=world.round(3).tolist()
        row["return_bearing_deg"]=round(math.degrees(math.atan2(xy[1],xy[0]-TL[0])),1)
        # Diagnostic only. Outside the calibrated image, association is unknown.
        _,_,u,v=near_pixels(patch*1000.)
        alt=(u-960)*X_SCALE+960+X_BIAS
        l,t,r,b=row["box"]
        outside=((np.minimum(u,alt)>r+20)|(np.maximum(u,alt)<l-20)|(v<t-20)|(v>b+20))
        row["return_projection"]=("UNPROJECTED" if not np.isfinite(u).all() else
                                  "OUTSIDE_BOX" if outside.all() else "POSSIBLE_OVERLAP")
        history=self.returns.setdefault((row["id"],side),deque(maxlen=7))
        if history and stamp==history[-1][0]:
            return
        history.append((stamp,world))
        if len(history)<6 or stamp-history[0][0]<400_000_000:
            return
        positions=np.array([p for _,p in history])
        span=np.linalg.norm(np.ptp(positions,axis=0))
        drift=np.linalg.norm(positions[-2:].mean(axis=0)-positions[:2].mean(axis=0))
        row["return_span_m"]=round(float(span),3)
        row["side_motion"]="STABLE_RETURN" if span<=.08 and drift<=.04 else "CHANGING_RETURN"

    def remember_bearing(self,row,stamp):
        """Keep the measured azimuth when a track switches depth quality."""
        tid=row.get("id")
        if not tid or "box" not in row:
            return None
        l,t,r,b=row["box"]
        angle=ray((l+r)/2,(t+b)/2)
        if angle is None:
            return None
        prev,old,until,track=self.bearings.get(tid,(stamp,angle,0,[]))
        if track and prev==stamp:
            return None
        if abs(old)-abs(angle)>1.+10.*(stamp-prev)*1e-9:
            until=stamp+250_000_000
        track=track[-2:]+[[stamp,float(angle)]]
        self.bearings[tid]=(stamp,angle,until,track)
        return until,track

    def route_sector(self,row,stamp):
        """Bound an unresolved box with complete rays, independent of its mask or ID."""
        if (len(self.history)!=3 or "box" not in row
                or row.get("review") in ("SIDE_OCCLUDED","SIDE_NEAR","TORSO_NEAR","NO_TORSO_RANGE")
                or row.get("motion_state")=="MOVING_PERSON"):
            return None
        bounds=sector(row["box"],station=True)
        if not bounds or not PERSON_REVIEW_MIN<=row.get("confidence",0.)<=1.:
            return None
        side,lo,hi=bounds
        start,stop=(lo,hi) if side==1 else (-hi,-lo)
        bins=slice((90+start)//STEP,(90+stop)//STEP)
        scans=[]
        for ns,_,distances,counts,near,_,_ in self.history:
            radius=float(np.min(distances[bins]))
            # Unlike image association, keep every near return in this
            # sector, even below the silhouette or outside its mask.
            if near is not None:
                az,dist=near[:2]
                take=(az>=start)&(az<stop)
                if take.any():
                    radius=min(radius,float(dist[take].min()))
            scans.append([ns,radius,int(np.min(counts[bins]))])
        sample=dict(route85=True,side=side,lo=lo,hi=hi,scans=scans,confidence=row.get("confidence"))
        # A current torso return can shorten the spatial bound. Do not
        # subtract it from an older sector minimum to estimate closing speed.
        if "x" in row:
            sample["near_bound85"]=math.hypot(row["x"]-TL[0],row["y"]-TL[1])
        elif row.get("torso_min85"):
            # Torso ranges use the body origin. Without an azimuth subtract
            # the full horizontal sensor offset for a conservative lower bound.
            sample["near_bound85"]=max(0.,min(row["torso_min85"])-math.hypot(*TL[:2]))
        if (lo<10 or row["status"]=="POSSIBLE_WALL" or row.get("qwen_person")=="MOVING_PERSON"
                or (row["status"] in LAYER_CONFLICTS and row["confidence"]>=PERSON_TRACK_MIN)):
            sample["torso_min85"]=row.get("torso_min85")
        reason=side_observation_reason(sample,stamp,station=True)
        if reason:
            if reason=="SIDE_NEAR":
                row.update(review=reason,min_return_m=round(min(s[1] for s in scans),3))
                if sample.get("near_bound85",math.inf)<=1.:
                    row["near_bound85"]=round(sample["near_bound85"],3)
            return None
        row.update(route_source85=row.get("review",row["status"]),review="SIDE_PENDING",
                   sector_deg=[side*lo,side*hi],sector_minima_m=[round(s[1],3) for s in scans],
                   min_return_m=round(scans[-1][1],3))
        return sample

    def check(self,row,stamp,cmd,*,station=False,mask=None):
        score = row.get("confidence",0.)
        if not PERSON_REVIEW_MIN<=score<=1. or "box" not in row:
            return None
        if row.get("status")=="EDGE_CROP":
            l,_,r,_=row["box"]
            row["box_depth"]="OUTSIDE_PROJECTION" if r<=_left or l>_right else "UNRESOLVED"
        tiny=(station and score>=PERSON_TRACK_MIN and row.get("status")=="SMALL"
              and tiny_box(row["box"]))
        bounds = sector(row["box"],station=station and (score<PERSON_TRACK_MIN or tiny))
        if not bounds:
            row["review"] = "CENTRAL"
            return None
        side,lo,hi = bounds
        row["sector_deg"] = [side*lo,side*hi]
        layered=station and row["status"] in LAYER_CONFLICTS
        wall=station and row["status"]=="POSSIBLE_WALL"
        # A stationary person can still block the proposed arc. Let the
        # same live range and trajectory checks decide, even after Qwen
        # answers. A moving person with unresolved depth cannot be predicted.
        if (layered or wall) and "MOVING_PERSON" in (row.get("motion_state"),row.get("qwen_person")):
            row["review"]="MOVING_UNRESOLVED"
            return None
        needs_far=wall or (layered and lo<10 and row["status"]!="WIDE_DEPTH")
        tid = row.get("id")
        if tid:
            l,t,r,b = row["box"]
            entry=self.remember_bearing(row,stamp)
            if entry is None:
                row["review"]="SIDE_HISTORY"
                return None
            until,track=entry
            if stamp<until:
                row["review"] = "SIDE_INWARD"
                return None
        start,stop = (lo,hi) if side==1 else (-hi,-lo)
        if (row["box"][0]<=3 or row["box"][2]>=1917) and len(self.blind_hits):
            x,y=self.blind_hits.T
            angle=np.degrees(np.arctan2(y,x))
            if np.any((x>0)&(angle>=start)&(angle<stop)&(np.hypot(x,y)<=1.04)):
                row["review"]="SIDE_OCCLUDED"
                return None
        bins = slice((90+start)//STEP,(90+stop)//STEP)
        scans=[]
        profiles=[]
        for ns,_,distances,counts,near,cache,raw_only in self.history:
            if raw_only and near is not None and row.get("box_depth")=="OUTSIDE_PROJECTION":
                # Without a filtered scan or a single projectable pixel of
                # the box, only a blind-side clearance bound is available.
                distances=distances.copy()
                az,dist=near[:2]
                np.minimum.at(distances,np.floor((az+90)/STEP).astype(int).clip(0,BINS-1),dist)
            if ns==stamp:
                d,info=associated_profile(near,row["box"],mask,distances)
                row["association84"]=info
                cache.append((tid,tuple(row["box"]),d))
            else:
                # A detection can have a mask before receiving a tracker ID.
                # Reuse its own frame's bounds only for one unambiguous box.
                # Never project today's mask onto another frame's returns.
                prior=[old for old_id,box,old in cache if old_id==tid and
                       box_overlap(box,row["box"])>=(.45 if tid else .85)]
                d=prior[0] if len(prior)==1 else associated_profile(near,row["box"],None,distances)[0]
            profiles.append(d[bins])
            scans.append([ns,float(np.min(d[bins])),int(np.min(counts[bins]))])
        if "x" in row and scans:
            # Never overwrite closer direct evidence with a longer ray.
            scans[-1][1] = min(scans[-1][1], math.hypot(row["x"]-TL[0],row["y"]))
        sample = dict(side=side,lo=lo,hi=hi,confidence=row["confidence"],scans=scans)
        if needs_far:
            # Keep both projection minima, independent of the three-scan
            # near-field check. Neither a small box nor a class label is range.
            sample["torso_min85"]=row.get("torso_min85")
        if tiny:
            sample["small_box"]=list(row["box"])
        if (station and lo>=10 and (row.get("status") in ("EDGE_CROP","SMALL") or layered)
                and len(scans)==3 and "x" not in row):
            radii=np.minimum.reduce(profiles)
            sample["radii"]=radii[::side].tolist()
            if layered and tid:
                self.observe_return(row,side,start,stop,scans[-1][1])
        if score>=PERSON_TRACK_MIN:
            if not tid or not (tiny or row.get("status")=="SPARSE" or
                               (station and row.get("status") in ("EDGE_CROP","NEED_VELOCITY"))):
                return None
            # Compare unclipped bearings in the latest body frame. Near the
            # image edge, the clamped camera projection cannot measure yaw.
            if station and len(self.history)==3 and row["status"]=="SPARSE" and 380<=(l+r)/2<=1580:
                yaw=self.history[-1][1][2]
                track=[[ns,a+math.degrees(math.remainder(float(scan[1][2]-yaw),2*math.pi))]
                       for (ns,a),scan in zip(track,self.history)]
            sample.update(track=tid,bearings=track)
        reason = side_observation_reason(sample,stamp,station=station) if cmd is None else side_review_reason(sample,stamp,cmd)
        row["review"] = reason or ("SIDE_PENDING" if cmd is None else "SIDE_CLEAR")
        if reason=="SIDE_CLOSING":
            # These are sector minima. Different surfaces can supply them.
            row["sector_minima_m"]=[round(s[1],3) for s in scans]
        if scans:
            row.update(min_return_m=round(scans[-1][1],3),min_band_points=scans[-1][2])
            if (station and row.get("status")=="EDGE_CROP" and lo>=30 and hi==90
                    and (row["box"][0]<=3 or row["box"][2]>=1917)):
                self.observe_return(row,side,start,stop,scans[-1][1])
        return None if reason else sample
