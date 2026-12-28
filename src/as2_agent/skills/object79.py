"""Visible surface measurement and same-box visual servo observations."""
import math
from collections import deque

import cv2
import numpy as np
from scipy.ndimage import label

from as2_agent.agent.vision import REPORT_CONF
from depth43 import K, TC, project_pair
from identity43 import overlap

CENTER_PX = 48
STANDOFF = 1.10
PHOTO_MAX_M = 1.50


def attached_surface(points, ordered, counts, diag):
    """Return indices into the sorted patch, never permission to move.

    A depth chain alone can connect two objects. Require the leading returns
    and dominant 10 cm band to share a dense component in three dimensions.
    """
    start = int(counts.argmax())
    stop = start+int(counts[start])
    front = int(counts[0])
    diag["foreground"] = "UNRESOLVED"
    if front < 12 or counts[start]<100 or ordered[start]-ordered[0]>.32:
        return None
    cells = np.floor(points[:stop]/.02).astype(np.int32)
    cells -= cells.min(axis=0)
    shape = cells.max(axis=0)+1
    if np.prod(shape)>500_000:
        return None
    density = np.zeros(shape,np.int32)
    np.add.at(density,tuple(cells.T),1)
    labels,n = label(density>=2,np.ones((3,3,3),bool))
    if not n:
        return None
    groups = labels[tuple(cells.T)]
    main = 1+np.bincount(groups[start:],minlength=n+1)[1:].argmax()
    linked = groups==main
    lead_n,peak_n = int(linked[:front].sum()),int(linked[start:].sum())
    diag.update(linked_front=lead_n,linked_peak=peak_n,peak_start_m=round(float(ordered[start]),4))
    if (lead_n<.65*front or peak_n<.65*counts[start]
            or not linked[ordered[:stop]<=ordered[0]+.025].any()):
        diag["foreground"] = "SEPARATE_OR_SPARSE"
        return None
    diag["foreground"] = "CONNECTED"
    return np.flatnonzero(linked)


def measure(projected, mask, *, evidence=None,base_label="chair"):
    """Separate foreground, chair and background before estimating a near surface."""
    diag = dict(status="NO_CLOUD",layers=[], shared=0)
    if projected is None:
        return diag
    if mask is None or mask.shape != (1080,1920):
        return dict(diag,status="NO_MASK")
    _,base,uv,alt = projected
    m = (mask > .5).astype(np.uint8)
    x,y,w,h = cv2.boundingRect(m)
    if not w or not h:
        return dict(diag,status="EMPTY_MASK")
    core = cv2.erode(m,np.ones((5,5),np.uint8))

    def mask_hits(p):
        u,v = p.T
        idx = np.flatnonzero((u>=x)&(u<x+w)&(v>=y)&(v<y+h))
        hits = np.zeros(len(p),bool)
        hits[idx] = core[v[idx],u[idx]] != 0
        return hits

    a,b = mask_hits(uv),mask_hits(alt)
    keep = a & b & (base[:,2]>-.20)
    diag.update(primary=int(a.sum()),alternate=int(b.sum()),shared=int(keep.sum()))
    if not keep.any():
        return dict(diag,status="NO_SHARED_POINTS")
    d = np.linalg.norm(base[keep,:2],axis=1)
    order = np.argsort(d)
    groups = np.split(order,np.flatnonzero(np.diff(d[order])>.14)+1)
    diag["layers"] = [[len(i),round(float(d[i[0]]),3),round(float(d[i[-1]]),3)]
                      for i in groups]
    first = groups[0]
    # A sparse chain through an open chair can connect it to a far wall.
    # Bound the estimate from the nearest shared return, never from the far tail.
    ordered = d[first]
    near = float(ordered[0])
    minimum = 12 if near < 2.5 else 9 if near < 4 else 7
    window = ordered[:np.searchsorted(ordered,near+.32,side="right")]
    # The local lower decile estimates the leading face. Trim the tail again
    # relative to that face so a long streak cannot dominate the centroid.
    patch = first[:np.searchsorted(window,np.percentile(window,10)+.20,side="right")]
    local = d[patch]
    if evidence is not None:
        evidence.update(shared=uv[keep],patch=uv[keep][patch])
    diag.update(required=minimum,near_m=round(near,3),support=len(patch),
                layer_span_m=round(float(np.ptp(np.percentile(ordered,[10,90]))),4))
    if len(first)<minimum:
        return dict(diag,status="FOREGROUND" if len(groups)>1 else "SPARSE")
    # A nearer return seen by only one calibration must not be treated as background.
    ambiguous = base[(a ^ b) & (base[:,2]>-.20)]
    if len(ambiguous) and np.any(np.linalg.norm(ambiguous[:,:2],axis=1)<near-.14):
        return dict(diag,status="NEARER_PROJECTION")
    # Require a populated front, even if a denser surface is just behind it.
    counts = np.searchsorted(local,local+.10,side="right")-np.arange(len(local))
    diag.update(front_support=int(counts[0]),peak_support=int(counts.max()))
    attached = counts[0]<max(minimum//2,.12*counts.max())
    if len(local)<minimum:
        return dict(diag,status="FOREGROUND")
    if attached:
        selected = attached_surface(base[keep][patch],local,counts,diag)
        if selected is None:
            return dict(diag,status="FOREGROUND")
        patch = patch[selected]
        local = local[selected]
        diag["surface_support"] = len(patch)
        if evidence is not None:
            evidence["patch"] = uv[keep][patch]
    p10,p90 = np.percentile(local,[10,90])
    diag["span_m"] = round(float(p90-p10),4)
    if p90-p10>.26:
        return dict(diag,status="WIDE_PATCH")
    pts = base[keep][patch]
    pixels = uv[keep][patch]
    span = np.ptp(pts,axis=0)
    # A small object in front of the seat can itself have many hits. Require
    # the central 80% of the patch to cover part of the visual silhouette.
    coverage = np.ptp(np.percentile(pixels,[10,90],axis=0),axis=0)/[w,h]
    diag.update(height_m=round(float(span[2]),4),width_m=round(float(span[1]),4),
                central_coverage=coverage.round(3).tolist())
    if (span[2]<.075 or span[1]<.05
            or np.ptp(pixels,axis=0).min()<6 or max(coverage)<.14):
        return dict(diag,status="LOW_COVERAGE")
    # Look for a surface continuing outside both sides of the mask's bounding box.
    u,v = uv.T
    band = (v>=y)&(v<y+h)&(base[:,2]>-.20)
    aligned = abs(base[:,0]-np.median(pts[:,0])) < .14
    flanks = []
    for lo,hi in ((x-.55*w,x-.025*w),(x+w*1.025,x+w*1.55)):
        flank = band & (u>=lo)&(u<hi)
        flanks.append(float(aligned[flank].mean()) if flank.sum()>=8 else 0.)
    diag["flanks"] = [round(f,3) for f in flanks]
    if min(flanks)>.6:
        return dict(diag,status="POSSIBLE_WALL")
    # Reject a depth incompatible with the physical scale of this segmented chair.
    extent = np.ptp(pixels,axis=0)/[w,h]
    near = float(np.median(local))
    diag["coverage"] = extent.round(3).tolist()
    if ((base_label=="chair" and (w*near/K[0,0] > 1.65 or h*near/K[1,1] > 2.05))
            or (near>=3. and max(extent)<.32)):
        return dict(diag,status="BACKGROUND_SCALE")
    xy = np.median(pts[:,:2],axis=0)
    distance = float(p10)
    xy = (xy*distance/np.linalg.norm(xy)).tolist()
    if attached:
        # Keep the actual near return in the obstacle map. Never use the
        # denser surface behind it as additional forward clearance.
        return dict(diag,status="ATTACHED_SURFACE",photo_m=distance,photo_xy_m=xy)
    return dict(diag,status="OK",raw_m=distance,xy_m=xy)


def surface(points, mask):
    return measure(project_pair(points) if points is not None else None,mask).get("raw_m")


class ObjectGoal:
    def __init__(self,standoff=STANDOFF,base="chair"):
        self.standoff,self.base = standoff,base
        self.lock = self.current = self.range_m = self.last_range = None
        self.still = self.ranges = 0
        self.samples = deque(maxlen=5)
        self.depth = dict(status="WAIT")
        self.start_bad = None
        self.target = self.dock = self.origin = None
        self.confirmed_target = None
        self.confirmed_at = None
        self.photo_samples = deque(maxlen=3)
        self.in_motion = False
        self.travel = 0.

    def select(self, boxes,person_id=None):
        indices = [i for i,b in enumerate(boxes) if self.base!="person" or
                   (b.get("track_id") and (person_id is None or b["track_id"]==person_id))]
        if not self.lock:
            return max((i for i in indices if boxes[i]["confidence"] >= REPORT_CONF),
                       default=None, key=lambda i:boxes[i]["confidence"])
        _, box = self.lock
        matches = sorted(((overlap(box,boxes[i]["box"]),i) for i in indices
                          if boxes[i]["confidence"] >= .40),reverse=True)
        if (not matches or matches[0][0] < .30 or
                (len(matches)>1 and matches[0][0]-matches[1][0] < .12)):
            return None
        return matches[0][1]

    def update(self, now, best, projected, mask,person=None):
        self.current = best
        self.range_m = None
        self.depth = dict(status="NO_TARGET")
        if not best:
            self.photo_samples.clear()
        if best:
            self.lock = now,best["box"]
            left,_,right,_ = best["box"]
            self.offset = (left+right)/2.-960
            self.depth = dict(status="EDGE_CROP")
            if self.base=="person":
                self.depth = dict(status="NO_PERSON_DEPTH")
                if person and person["id"] and person["id"]==best.get("track_id"):
                    self.depth["status"] = person["status"]
                    if person["status"]=="OK":
                        xy = [person["x"],person["y"]]
                        self.depth.update(raw_m=math.hypot(*xy),xy_m=xy)
            elif left > 2 and right < 1918:
                self.depth = measure(projected,mask,base_label=self.base)
        value = self.depth.get("raw_m")
        if value is not None and self.last_range is not None:
            t,d = self.last_range
            if now-t > .35 or now<=t:
                self.ranges = 0
            elif abs(d-value) > .16+.25*(now-t):
                self.depth["status"] = "RANGE_JUMP"
                value = None
        if value is None:
            self.ranges = 0
        else:
            self.range_m = value
            self.ranges += 1
            self.last_range = now,value

    def locate(self, now, pose):
        from as2_agent.navigation.grid50 import rot
        if self.depth.get("photo_xy_m") is not None:
            xy = pose[:2]+np.asarray(self.depth["photo_xy_m"])@rot(pose[2]).T
            if self.photo_samples:
                t,previous = self.photo_samples[-1]
                if not 0<now-t<=.35 or np.linalg.norm(xy-previous)>.12:
                    self.photo_samples.clear()
            self.photo_samples.append((now,xy))
        else:
            self.photo_samples.clear()
        if self.range_m is None:
            return
        xy = pose[:2]+np.asarray(self.depth["xy_m"])@rot(pose[2]).T
        while self.samples and now-self.samples[0][0]>.55:
            self.samples.popleft()
        if self.target is not None and np.linalg.norm(xy-self.target)>.32:
            self.depth["status"] = "TARGET_MOVED"
            self.ranges = 0
            self.range_m = None
            return
        self.samples.append((now,xy))
        self.target = np.median([v for _,v in self.samples],axis=0)
        if self.ranges>=2 and len(self.samples)>=2:
            self.confirmed_target = self.target.copy()
            self.confirmed_at = now
        delta = self.target-pose[:2]
        d = float(np.linalg.norm(delta))
        self.range_m = min(d,self.range_m)
        self.dock = self.target-delta*(self.standoff/max(d,1e-6))
        self.depth.update(fused_m=round(d,4),frames=len(self.samples))

    def photo_fix(self, now, scene, pose, note):
        """Reproject a recent static target into the current body frame.
        An estimate here may finish a photo, never authorize translation.
        """
        prior = None
        if self.confirmed_target is not None and self.confirmed_at is not None and 0<=now-self.confirmed_at<=2.:
            prior = float(np.linalg.norm(self.confirmed_target-pose[:2]))
            note["prior_body_m"] = prior
        if self.ranges>=2:
            return self.range_m,"DIRECT"
        if not self.photo_samples and prior is None:
            return None,None
        if self.photo_samples:
            positions = np.array([p for _,p in self.photo_samples])
            centre = np.median(positions,axis=0)
            dist = float(np.linalg.norm(centre-pose[:2]))
            self.depth.update(photo_frames=len(positions),photo_fused_m=round(dist,4))
            check = note["map_check"] = self.map_check(scene,pose,centre)
            if check["status"] in ("OCCLUDED","MISALIGNED"):
                return None,None
            if prior is not None and np.linalg.norm(self.confirmed_target-centre)>.20:
                return None,None
            if len(positions)==3 and np.max(np.linalg.norm(positions-centre,axis=1))<=.08:
                if prior is not None and check["status"]=="MATCH":
                    return dist,"CONNECTED_MAP"
                return dist,"CONNECTED"
            return None,None
        check = note["map_check"] = self.map_check(scene,pose)
        if (prior is not None and check["status"]=="MATCH" and check["offset_m"]<=.15
                and self.depth["status"] in ("SPARSE","LOW_COVERAGE","NO_SHARED_POINTS")):
            return prior,"MAP_ONLY"
        return None,None

    def turn(self):
        return math.copysign(.20 if abs(self.offset)>130 else .14,-self.offset)

    def map_check(self,scene,pose,target=None):
        """Cross-check a prior against obstacle returns. Map hits alone cannot identify a chair."""
        from bearing44 import ray
        l,t,r,b = self.current["box"]
        angle = ray((l+r)*.5,(t+b)*.5)
        if angle is None:
            return dict(status="NO_BEARING")
        a = math.radians(angle)
        axis = np.array([math.cos(a),math.sin(a)])
        hits = scene.relative(scene.hits)-TC[:2]
        along = hits @ axis
        lateral = abs(hits[:,1]*axis[0]-hits[:,0]*axis[1])
        distances = along[(along>.1)&(along<3.5)&(lateral<.18)]
        nearest = float(distances.min()) if len(distances) else None
        if target is None:
            target = self.confirmed_target
        if target is None:
            return dict(status="NO_PRIOR",nearest_m=nearest)
        prior = scene.relative(scene.local(target,pose))-TC[:2]
        depth = float(prior@axis)
        error = float(np.linalg.norm(prior-axis*depth))
        status = ("MISALIGNED" if error>.45 or depth<=0 else
                  "OCCLUDED" if nearest is not None and nearest<depth-.35 else
                  "MATCH" if nearest is not None and abs(nearest-depth)<=.35 else "UNCONFIRMED")
        return dict(status=status,nearest_m=nearest,prior_m=depth,offset_m=error)
