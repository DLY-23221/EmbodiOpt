"""Offline-only replay of historical visual obstacle decisions for regression tests."""
from as2_agent.skills.mission_route80 import TargetRoute
from as2_agent.skills import mission_route80
from copy import copy
import math
import cv2
import numpy as np

from depth43 import ROT, TL, component, estimate
from as2_agent.navigation.grid50 import D, rot, wrap
from as2_agent.navigation.nav50 import rollout
from limits6 import horizon46
from as2_agent.navigation.proof57 import measured_copy, pedestrian_conflict, side_review_reason
from as2_agent.navigation.proof57 import weak_person_score, weak_conflict, PERSON_TRACK_MIN
from as2_agent.skills.side84 import SideReview, LAYER_CONFLICTS
from as2_agent.navigation.recovery57 import assess, yaw_path
from as2_agent.navigation.tune63 import BYPASS_PROBE, BYPASS_SPEED

DEPTH_DISPUTES = LAYER_CONFLICTS | {"PROJECTION_DISAGREEMENT","LOW_SHARED_SUPPORT","POSSIBLE_WALL"}


def edge_person(projected,mask):
    """Only for a laterally clipped person. Require the same torso in both projections."""
    m = mask.astype(np.uint8,copy=False)
    box = cv2.boundingRect(m)
    x,_,w,h = box
    side = 1 if x+w<=600 else -1 if x>=1320 else 0
    if not side:
        return None
    core = cv2.erode(m,np.ones((5,5),np.uint8))
    _,base,uv,alt = projected
    views = []
    for pixels in (uv,alt):
        note,ids = component(base,pixels,core,box)
        if (note["status"]!="OK" or note["depth_span_m"]>.30
                or max(note["flank_same_depth"],default=0.)>.62
                or note["range_m"]-note["nearest_m"]>.22):
            return None
        views.append(ids)
    common = np.intersect1d(*views,assume_unique=True)
    if len(common)<max(16,.5*max(map(len,views))) or np.ptp(uv[common,1])<.14*h:
        return None
    pts = base[common]
    px,py = np.median(pts[:,:2],axis=0)
    if side*py<1.10 or np.ptp(pts[:,2])<.10 or np.ptp(pts[:,1])<.05:
        return None
    return dict(status="OK",edge_side=side,support=len(common),x=float(px),y=float(py))


def side_blocked(xy,side):
    # Include returns outside the camera projection and the next forward probe.
    x,y = xy.T
    return bool(np.any((x>=-.1)&(side*y>=.21)&(side*y>=.4*x)
                       &(np.maximum(x-BYPASS_PROBE,0.)**2+y*y<=1.10**2)))


class People:
    def __init__(self):
        self.samples = {}
        self.tracks = []
        self.complete = False
        self.side = SideReview()
        self.masks = []
        self.sectors = []
        self.weak = []

    def observe(self, projected, pedestrians, raw, info=()):
        # Include untracked detections. Missing track evidence cannot imply an empty path.
        self.rows = []
        self.masks = []
        self.body = None
        if raw is not None and len(info)==len(pedestrians):
            self.body = raw[np.isfinite(raw).all(axis=1)] @ ROT["CAD_Z90"].T + TL
        nearby = None
        detections = []
        for tid,mask in pedestrians:
            result = dict(status="NO_CLOUD")
            if projected is not None and mask is not None:
                result,ids,_ = estimate(None,mask,projected39=projected)
            row = dict(id=tid,status=result["status"])
            # Failed component selection can still tell us how close the
            # nearest torso return is. Never invent a position or velocity
            # from the dominant layer or the wall behind a detection.
            if row["status"] in DEPTH_DISPUTES or row["status"]=="LOW_COVERAGE":
                layers=[result.get(name,{}) for name in ("CAD_Z90","X_TEST")]
                if all(layer.get("torso_points",0)>=12 and "nearest_m" in layer for layer in layers):
                    row["torso_min85"]=[float(layer["nearest_m"]) for layer in layers]
            self.masks.append(mask)
            if len(info)==len(pedestrians):
                item = info[len(self.rows)]
                row.update(box=item["box"],confidence=item["confidence"])
                if "chair_overlap" in item:
                    row["chair_overlap"]=item["chair_overlap"]
            if result["status"] == "OK":
                row.update(x=result["x_m"],y=result["y_m"])
                detections.append((row,mask,ids))
            elif result["status"]=="EDGE_CROP" and tid and raw is not None:
                edge = edge_person(projected,mask)
                if edge:
                    if nearby is None:
                        body = self.body if self.body is not None else raw[np.isfinite(raw).all(axis=1)] @ ROT["CAD_Z90"].T + TL
                        nearby = body[body[:,2]>-.20,:2]
                    row.update(edge)
                    if side_blocked(nearby,row["edge_side"]):
                        row["status"] = "EDGE_NEAR_RETURN"
            self.rows.append(row)
        # Only an untracked, fully measured detection may be a copy. Count both
        # observations and carry both positions through the collision checks.
        for row,mask,ids in detections:
            if row["id"] is not None:
                continue
            matches = [(t,m,i) for t,m,i in detections if t["id"] and
                       math.hypot(t["x"]-row["x"],t["y"]-row["y"])<=.08]
            if len(matches)!=1:
                continue
            ref,other,other_ids = matches[0]
            common = len(np.intersect1d(ids,other_ids,assume_unique=True))
            lidar_iou = common/(len(ids)+len(other_ids)-common)
            if lidar_iou<.80:
                continue
            a,b = mask.astype(np.uint8,copy=False),other.astype(np.uint8,copy=False)
            mask_iou = cv2.countNonZero(cv2.bitwise_and(a,b))/cv2.countNonZero(cv2.bitwise_or(a,b))
            if mask_iou>=.80:
                row.update(duplicate_of=ref["id"],mask_iou=mask_iou,point_iou=lidar_iou)
        for row in self.rows:
            if "x" in row:
                row["range_source"]="MASK_LIDAR"
            else:
                row["box_depth"]="UNRESOLVED"

    def update(self,r,pose,scene,points=None,*,person_review=None,jpeg=None):
        now = r["t_s"]
        station = r["mission78"].get("kind")=="station"
        current = {}
        measured = []
        self.tracks = []
        R = rot(pose[2])
        blocks = None
        for row in self.rows:
            if row["status"] != "OK":
                continue
            side = row.get("edge_side")
            if side:
                if blocks is None:
                    from path6 import MID
                    blocks = scene.relative(scene.hits)
                    if hasattr(scene,"occupied63"):
                        scan = np.argwhere(scene.occupied63 | scene.warning63)
                        blocks = np.vstack((blocks,(scan-MID)*D))
                if side_blocked(blocks,side):
                    row["status"] = "EDGE_OCCUPIED"
                    continue
            tid = row["id"]
            if not tid or tid in current:
                row["status"] = "NO_UNIQUE_TRACK"
                continue
            xy = np.array([row["x"],row["y"]])
            world = xy @ R.T + pose[:2]
            current[tid] = now,world
            prior = self.samples.get(tid)
            if not prior or not .035 <= now-prior[0] <= .35:
                row["status"] = "NEED_VELOCITY"
                continue
            v = (world-prior[1]) @ R/(now-prior[0])
            if np.linalg.norm(v)>4 or not np.isfinite(v).all():
                row["status"] = "TRACK_JUMP"
                continue
            measured.append((row,xy,v))
        self.samples = current
        # The edge check, overlay, duplicate tracks and final command must
        # use the same velocity. Never reuse a past still label after a gap.
        if person_review is not None:
            person_review.update(r,self.rows,jpeg,pose)
            r["qwen_requests"]=person_review.requests
        for row,xy,v in measured:
            if station and person_review is not None and row.get("measured_motion")=="STILL":
                row.update(prediction85="STATIONARY",velocity_raw85=v.round(3).tolist())
                v=np.zeros(2)
            row["velocity"]=v.round(3).tolist()
            side=row.get("edge_side")
            if side and side*(xy[1]+1.2*v[1])<=1.0:
                row["status"]="EDGE_CROSSING"
                continue
            self.tracks.append([row["id"],*xy.tolist(),*v.tolist()])
        self.unique = self.tracks.copy()
        self.copies = []
        for row in self.rows:
            if "duplicate_of" not in row:
                continue
            sample = [row["duplicate_of"],row["x"],row["y"],row["mask_iou"],row["point_iou"]]
            obs = measured_copy(sample,self.unique)
            if obs is not None:
                row["status"] = "DUPLICATE_OBSERVATION"
                self.copies.append(sample)
                self.tracks.append(obs)
        self.side.update(r,self.body,scene,pose,points)
        self.body = None
        self.sectors = []
        self.weak = []
        # Wait for the actual turn, arc or retreat before testing its clearance.
        probe = None if station or r["mission78"].get("stage")=="APPROACH" else [BYPASS_SPEED,0.,0.]
        for i,row in enumerate(self.rows):
            if station and row["status"]=="OK":
                self.side.remember_bearing(row,r["stamp_ns"])
            # A weak visual label cannot create an extra pedestrian veto. Keep
            # measured tracks, copies, crossings and independent near-field risks.
            if (weak_person_score(row.get("confidence")) and row["status"] not in
                    ("OK","DUPLICATE_OBSERVATION","NO_CLOUD","EDGE_NEAR_RETURN","EDGE_OCCUPIED",
                     "EDGE_CROSSING","TRACK_JUMP")):
                sample = [i,row["confidence"]]
                if "x" in row:
                    sample.extend((row["x"],row["y"]))
                self.weak.append(sample)
                row["review"] = "LOW_CONF"
                continue
            status=row["status"]
            disputed=station and row.get("confidence",1.)<PERSON_TRACK_MIN and status in DEPTH_DISPUTES
            sample=None
            if disputed or status in ("SPARSE","EDGE_CROP","SMALL","NO_UNIQUE_TRACK","NEED_VELOCITY"):
                mask=self.masks[i] if len(self.masks)==len(self.rows) else None
                sample=self.side.check(row,r["stamp_ns"],probe,station=station,mask=mask)
            # A missing torso/ID is not evidence of a crossing. For lateral
            # candidates retain an independent bound for each proposed action.
            if (station and sample is None and (status in DEPTH_DISPUTES or
                    status in ("LOW_COVERAGE","NO_UNIQUE_TRACK","SPARSE","NEED_VELOCITY","SMALL"))):
                sample=self.side.route_sector(row,r["stamp_ns"])
            if sample:
                self.sectors.append((i,sample))
        self.masks=[]
        resolved = len(self.tracks)+len(self.sectors)+len(self.weak)
        self.complete = resolved==len(self.rows)==r.get("detector_count")
        r["mission78"].update(people=self.rows,people_resolved=self.complete,
                              side_reviewed=len(self.sectors),weak_observations=len(self.weak))

    def clearance(self,r,diag,cmd,mode,distance=None,*,reach=BYPASS_PROBE,standoff=None,trial=False):
        if not self.complete:
            diag["phase"] = "PERSON_UNCERTAIN"
            return False
        for i,sample in self.sectors:
            station=r["mission78"].get("kind")=="station"
            reason = side_review_reason(sample,r["stamp_ns"],cmd,reach,station=station)
            if reason:
                if trial:
                    return False
                self.rows[i]["review"] = reason
                r["mission78"]["people_resolved"] = False
                diag.update(phase="PERSON_UNCERTAIN",blocking_box=i)
                return False
        index = weak_conflict(self.weak,cmd,reach)
        if index is not None:
            if trial:
                return False
            self.rows[index]["review"] = "RANGE_CONFLICT"
            diag.update(phase="PERSON_CONFLICT",blocking_box=index)
            return False
        conflict = pedestrian_conflict(self.tracks,cmd,reach)
        if conflict is not None:
            diag.update(phase="PERSON_CONFLICT",blocking_person=conflict)
            return False
        for i,_ in self.sectors:
            self.rows[i]["review"] = "SIDE_CLEAR"
        r["mission78"]["people_resolved"] = True
        diag["mission80"] = dict(mode=mode,seq=r["seq"],task=r["task"],stamp=r["stamp_ns"],
                                 people=self.unique,copies=self.copies,range_m=distance,standoff=standoff,
                                 sectors=[s for _,s in self.sectors],weak=self.weak)
        return True

    def scene(self,s):
        overlay = copy(s)
        overlay.rear = False
        overlay.reverse_hold63 = True
        if not self.tracks:
            return overlay
        occupied = s.occ.astype(np.uint8)
        # Add only to this planning snapshot. Never leave a pedestrian in the persistent map.
        for _,x,y,vx,vy in self.tracks:
            samples = np.array([x,y])+np.arange(0.,1.21,.1)[:,None]*[vx,vy]
            for i,j in s.cells(samples @ rot(s.yaw).T):
                cv2.circle(occupied,(int(j),int(i)),math.ceil(.39/D),1,-1)
        overlay.occ = occupied.astype(bool)
        overlay.refresh70()
        return overlay


class VisualRoute(TargetRoute):
    side_adjust = None

    def drive(self,r,scene,pose,diag,goal,people,cmd,cap):
        binding = (r["task"],None,r["path"]["map47"]["epoch"])
        route = r["mission78"]["plan"]
        v,_,w = cmd
        if self.side_adjust:
            key,start,_,_=self.side_adjust
            if key!=binding or np.linalg.norm(pose[:2]-start[:2])>.30:
                self.side_adjust=None
        reach = horizon46(v,goal.standoff,goal.range_m)
        # Once the clipped box leaves view the tracker has no bearing. Avoid
        # immediately steering back into it while clearing the same obstacle.
        if self.side_adjust and not people.rows and goal.range_m>.60:
            _,start,side,since=self.side_adjust
            if (side*w>0 and side*wrap(pose[2]-start[2])<-.04 and r["t_s"]-since<4.
                    and assess(scene,rollout(scene,v,0.,reach))=="CLEAR"):
                w=cmd[2]=0.
                self.local.prev[1]=0.
                self.local.route=None
                route.update(cmd=cmd,result="SIDE_EXIT",route=[[0.,0.],[reach,0.]])
                r["nav50"].update(route)
        result=super().drive(r,scene,pose,diag,goal,people,cmd,cap)
        if not result and diag.get("phase")=="PERSON_UNCERTAIN" and "blocking_box" in diag:
            return self.adjust_side(r,scene,pose,diag,goal,people,cmd,binding)
        return result

    def adjust_side(self,r,scene,pose,diag,goal,people,original,binding):
        """Try another command and recheck every detection and the full sweep."""
        i=diag["blocking_box"]
        row=people.rows[i]
        layered=row["status"] in LAYER_CONFLICTS
        raw_side=("route_source85" in row and abs(row["sector_deg"][0])>=10
                  and row["sector_deg"][0]*row["sector_deg"][1]>0)
        static_hint=(layered and row.get("qwen_person")=="STATIC_OBJECT"
                     and abs(row["sector_deg"][0])>=10 and row.get("side_motion")=="UNRESOLVED")
        if (row.get("review")!="SIDE_NEAR" or row.get("qwen_person")=="MOVING_PERSON"
                or (row.get("side_motion")!="STABLE_RETURN" and not static_hint and not raw_side)):
            return None
        # A strong clipped detection needs independent visual and projection
        # evidence even to propose an alternative. Keep its full sector proof.
        if not raw_side and row["confidence"]>=PERSON_TRACK_MIN and not (
                row.get("qwen_person")=="STATIC_OBJECT" and row.get("return_projection")=="OUTSIDE_BOX"):
            return None
        side=1 if row["sector_deg"][0]>0 else -1
        # Never pivot away from a required corner. A short translation can
        # still make progress when the original bend heads into a side return.
        aim=(goal.target-pose[:2])@rot(pose[2])
        bend=side*math.atan2(aim[1],aim[0])>.26
        now=r["t_s"]
        previous=self.side_adjust
        v=min(.12,original[0])
        choices=[(v,0.)] if original[2] else []
        choices.append((v,-side*1.5*v))
        if not bend and not static_hint and not raw_side:
            choices.append((0.,-side*.18))
        for speed,w in choices:
            if not speed and previous and (previous[2]!=side or abs(wrap(pose[2]-previous[1][2]))>=.22
                                            or now-previous[3]>=1.6):
                diag["side_adjust"]="LIMIT"
                return None
            cmd=[speed,0.,w]
            reach=horizon46(speed,goal.standoff,goal.range_m) if speed else 0.
            arc=rollout(scene,speed,w,reach) if speed else yaw_path(scene,w*.55)
            if speed and np.linalg.norm(aim-scene.relative(arc[-1:,:2])[0])>=goal.range_m:
                continue
            if mission_route80.assess(scene,arc)!="CLEAR":
                continue
            trial={}
            if not people.clearance(r,trial,cmd,"approach" if speed else "station",
                                    goal.range_m if speed else None,reach=reach,
                                    standoff=goal.standoff if speed else None,trial=True):
                continue
            if speed:
                trial["mission80"]["point85"]=goal.target.tolist()
            if previous is None:
                self.side_adjust=(binding,pose.copy(),side,now)
            self.local.prev[:]=[speed,w]
            self.local.route=None
            diag.pop("blocking_box")
            diag.update(trial,phase="SIDE_AVOID",reach_m=reach,avoid_box=i,blocked_cmd=original)
            diag["avoid_source"]=("ROUTE_CLEARANCE" if raw_side else
                                  "STATIC_OBJECT" if static_hint else "STABLE_RETURN")
            plan=r["mission78"]["plan"]
            plan.update(mode="DRIVE" if speed else "PIVOT",cmd=cmd,result="SIDE_AVOID",
                        route=scene.relative(arc[:,:2]).round(3).tolist() if speed else [])
            r["nav50"].update(plan,alternative=[])
            return ("APPROACH" if speed else "SCAN"),cmd,arc
        diag["side_adjust"]="NO_CLEAR_ACTION"
        return None
