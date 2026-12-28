"""Asynchronous scan-to-map corrections for station visits and return trips."""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from as2_agent.navigation.grid50 import D,inside,rot,rounded
from path6 import MID


def conflicts(route, live, pose):
    """Count current ground cells under nearby projected walls, excluding edges."""
    if (getattr(route, "fixed", None) is None or getattr(route,"departure",None) is not None
            or not hasattr(live, "observed63")):
        return 0
    xy = (route.fixed - pose[:2]) @ rot(pose[2])
    x, y = xy.T
    xy = xy[(x >= -.45) & (x <= 1.5) & (abs(y) <= .90)]
    if not len(xy):
        return 0
    indices = live.cells(xy @ rot(live.yaw).T)
    valid = inside(indices)
    indices, xy = indices[valid], xy[valid]
    # A return at the foot of a wall is normal. Require actual observed
    # ground well away from the live outline. Never use map-supplied floor.
    cells = rounded(xy[live.dist[tuple(indices.T)] > .20]) + MID
    here = tuple(cells.T)
    ok = live.observed63[here] & ~live.occupied63[here] & ~live.warning63[here]
    return len(np.unique(cells[ok], axis=0))


def constrain_axis(index, points, seed, fit, info):
    """A single weak map direction cannot correct the odometry along it."""
    from as2_agent.localization import axis99
    from as2_agent.navigation.grid50 import wrap
    deg=axis99.single_axis(info.get("weak_axes_deg",[]))
    if (fit is None or deg is None or info.get("support",0.)<.90
            or info.get("shift_margin",0.)<=0 or math.dist(fit[:2],seed[:2])>.15
            or abs(wrap(fit[2]-seed[2]))>.025):
        return None
    weak=axis99.unit(deg)
    held=fit.copy()
    held[:2]-=weak*((fit[:2]-seed[:2])@weak)
    check={}
    if (math.dist(held[:2],seed[:2])>.12 or not index.height_ok(points,held,check)
            or check.get("support",0.)<.90):
        return None
    info.update(held_axis_deg=deg,support=check["support"])
    return held


def outline_seed(outline,fixed,pose,info):
    """Small correlative search. Only propose a basin for fresh 3-D ICP."""
    if outline is None or fixed is None:
        return None
    xy=outline[np.linalg.norm(outline,axis=1)<3.]
    if len(xy)<40:
        return None
    n=round(.70/D)
    m=round(3./D)
    cells=rounded(fixed-pose[:2])
    cells=cells[(abs(cells)<=m+n).all(axis=1)]
    if not len(cells):
        return None
    free=np.ones((2*(m+n)+1,)*2,np.uint8)
    free[tuple((cells+m+n).T)]=0
    dist=cv2.distanceTransform(free,cv2.DIST_L2,5)*D
    scan=np.zeros((2*m+1,)*2,np.float32)
    scan[tuple((rounded(xy@rot(pose[2]).T)+m).T)]=1.
    scores=cv2.matchTemplate(np.exp(-.5*(dist/.085)**2),scan,cv2.TM_CCORR)/scan.sum()
    i,j=np.unravel_index(scores.argmax(),scores.shape)
    a,b=np.indices(scores.shape)
    best=float(scores[i,j])
    margin=best-float(scores[((a-i)**2+(b-j)**2)*D**2>=.20**2].max())
    delta=np.array([i-n,j-n])*D
    info["outline"]=dict(delta_m=delta.round(3).tolist(),score=round(best,4),
                         gain=round(best-float(scores[n,n]),4),margin=round(margin,4))
    if (not .12<np.linalg.norm(delta)<=.60 or best<.80 or best-scores[n,n]<.15
            or margin<.04):
        return None
    return pose+np.r_[delta,0.]


def prepare_structure(fix):
    """Reuse GLIM's 2 cm volume. Keep only columns near reviewed fixed occupancy."""
    from scipy.spatial import cKDTree
    from as2_agent.localization.fine99 import Reference
    from as2_agent.mapping.navigation99 import CELL
    parent,meta,grid,lo,_=fix.reference
    if fix.fine is None:
        fix.fine=Reference(parent,meta,fix.index)
    points=fix.fine.tree.data
    ij=np.floor(points[:,:2]/CELL).astype(int)-lo
    use=((ij>=0)&(ij<grid.shape)).all(axis=1)
    # Quantization allowance for comparing geometry, never navigation width.
    near=cv2.dilate((grid==100).astype(np.uint8),np.ones((5,5),np.uint8))
    use[use]=near[tuple(ij[use].T)]!=0
    fix.route_tree=cKDTree(points[use])
    from as2_agent.localization.start99 import Structure
    fix.route_structure=Structure(fix.route_tree.data,grid,lo)


def compare_structure(fix,raw,test,seed,fit,info,*,plane=None):
    """Require the same withheld returns to improve on both scales."""
    from depth43 import ROT,TL
    from path6 import floor_plane
    from as2_agent.localization.start99 import level
    from as2_agent.localization.map86 import world_points
    if len(test)<180:
        return False
    if plane is None:
        base=raw[np.isfinite(raw).all(axis=1)]@ROT["CAD_Z90"].T+TL
        plane=floor_plane(*base.T)
    if plane is None or not .20 < -plane[0][2] < .43:
        return False
    def score(tree,cloud,pose,scale):
        d=tree.query(world_points(cloud,pose),distance_upper_bound=.15)[0]
        return float(np.exp(-.5*(d/scale)**2).mean())
    rough=score(fix.index.tree,test,fit,.06)-score(fix.index.tree,test,seed,.06)
    cloud=level(test,plane[0])
    after=score(fix.route_tree,cloud,fit,.05)
    fine=after-score(fix.route_tree,cloud,seed,.05)
    info.update(held_out=len(test),coarse_gain=round(rough,4),
                structure_gain=round(fine,4),structure_score=round(after,4))
    return after>=.50 and rough>=.015 and fine>=.05


def scene_seed(bank, points, seed, info, radius=.68):
    """Search a bounded neighbourhood of odometry across three height bands."""
    from as2_agent.localization.map86 import rot,wrap
    # A peak seeds refinement only. Keep an outer ring so that a peak
    # clipped at the allowed correction radius cannot look unique.
    n=round((radius+.12)/bank.step)
    info["radius_m"]=radius
    centre=np.rint((seed[:2]-bank.origin)/bank.step).astype(int)
    band=bank.band(points[:,2])
    if (np.bincount(band)>=30).sum()<2:
        info["reason"]="LOW_BANDS"
        return None
    scores=[]
    span=2 if radius<=.68 else 3
    angles=seed[2]+np.arange(-span,span+1)*.03
    for yaw in angles:
        xy=np.rint(points[:,:2]@rot(yaw).T/bank.step).astype(int)
        low,high=xy.min(axis=0),xy.max(axis=0)
        template=np.zeros((*(high-low+1),3),np.float32)
        template[(*((xy-low).T),band)]=1.
        template/=np.maximum(30,template.sum(axis=(0,1)))
        start=centre+low-n
        end=centre+high+n+1
        # Zero pad a local crop. Never wrap a query around the map.
        a=np.maximum(start,0)
        b=np.minimum(end,bank.field.shape[:2])
        if (b<=a).any():
            return None
        region=cv2.copyMakeBorder(bank.field[a[0]:b[0],a[1]:b[1]],
                 int(a[0]-start[0]),int(end[0]-b[0]),int(a[1]-start[1]),int(end[1]-b[1]),
                 cv2.BORDER_CONSTANT)
        scores.append(cv2.matchTemplate(region,template,cv2.TM_CCORR))
    scores=np.asarray(scores)
    k,i,j=np.unravel_index(scores.argmax(),scores.shape)
    xy=bank.origin+(centre+[i-n,j-n])*bank.step
    x,y=np.ogrid[:2*n+1,:2*n+1]
    rival=scores[:,(x-i)**2+(y-j)**2>=9].max()
    margin=float(scores[k,i,j]-rival)
    info.update(peak=round(float(scores[k,i,j]),4),margin=round(margin,4))
    info["seed_delta_m"]=round(math.dist(xy,seed[:2]),4)
    if margin<.04 or math.dist(xy,seed[:2])>radius:
        info["reason"]="NO_UNIQUE_PEAK" if margin<.04 else "OUT_OF_RANGE"
        return None
    return np.r_[xy,wrap(angles[k])]


@dataclass(frozen=True)
class ReviewContext:
    radius: float
    stamp: int
    jpeg: bytes | None = None
    previous: dict | None = None
    planes: tuple = ()
    tracked: np.ndarray | None = None


def scene_fit(fix, raw, train, test, seed, info, radius=.68, hint=None):
    """Fit only training returns, then verify unused rays on both map scales."""
    from depth43 import ROT,TL
    from path6 import floor_plane
    from as2_agent.localization.start99 import level
    from as2_agent.localization.lidar86 import refine_scan
    from as2_agent.localization.fine99 import evaluate
    from as2_agent.localization.map86 import world_points,wrap,close
    from as2_agent.inspection.semantic85 import in_room
    base=raw[np.isfinite(raw).all(axis=1)]@ROT["CAD_Z90"].T+TL
    plane=floor_plane(*base.T)
    if plane is None or not .20 < -plane[0][2] < .43:
        info["reason"]="NO_LEVEL"
        return None
    cloud=level(train,plane[0])
    initial=scene_seed(fix.route_structure,cloud,seed,info,radius)
    if hint is not None and math.dist(hint[:2],seed[:2])<=radius and abs(wrap(hint[2]-seed[2]))<=.10:
        if initial is None and info.get("reason") in ("OUT_OF_RANGE","NO_UNIQUE_PEAK"):
            initial=hint
            info["fallback"]=info.pop("reason")
        elif initial is not None and info["hint"]=="PNP" and not close(initial,hint):
            info["reason"]="HINT_CONFLICT"
            return None
    if initial is None:
        info.setdefault("reason","NO_UNIQUE_PEAK")
        return None
    fit=refine_scan(fix.route_tree,cloud,initial)
    if fit is None or not close(fit,initial) or not np.isfinite(fit).all():
        info["reason"]="ICP"
        return None
    # Return to the keyframe coordinate convention used for the start
    # fix. Do not average a disagreement between the two registrations.
    aligned=fix.index.refine_3d(train,fit)
    if aligned is None or not np.isfinite(aligned).all():
        info["reason"]="KEYFRAME_ICP"
        return None
    info["scale_gap_m"]=round(math.dist(fit[:2],aligned[:2]),4)
    if info["scale_gap_m"]>.08 or abs(wrap(fit[2]-aligned[2]))>.025:
        info["reason"]="SCALE_CONFLICT"
        return None
    fit=aligned
    delta=math.dist(seed[:2],fit[:2])
    yaw=abs(wrap(fit[2]-seed[2]))
    if delta>radius or yaw>(.06 if radius<=.68 else .10) or (delta<.02 and yaw<.01):
        info["reason"]="DELTA"
        return None
    if (fix.start_issue(fit) or in_room(fix.reference[4],fit)!=in_room(fix.reference[4],seed)
            or not fix.clear_pose(fit)):
        info["reason"]="INVALID_FOOTPRINT"
        return None
    check=evaluate(fix.route_tree,world_points(level(test,plane[0]),fit),fit[2])
    info.update(reason=check["reason"],fine_support=round(check.get("support",0.),4),
                fine_margin=round(check.get("margin",0.),4))
    if not check["accepted"]:
        return None
    if not fix.index.height_ok(test,fit,info) or info["support"]<.90:
        info["reason"]="COARSE_SUPPORT"
        return None
    if not compare_structure(fix,raw,test,seed,fit,info,plane=plane):
        info["reason"]="WEAK_IMPROVEMENT"
        return None
    return fit


def register(fix, raw, seed, outline=None, fixed=None, context=None):
    """Try local ICP first. A failed seed is not a reason to stop searching."""
    from as2_agent.inspection.cart99 import static_centroids, sample
    cloud=static_centroids(raw,())
    test=None
    if getattr(fix,"route_tree",None) is not None and len(cloud)>=600:
        test=sample(cloud[1::2],700)
        cloud=cloud[::2]
    points=sample(cloud,900)
    fit,info=local_fit(fix,raw,seed,outline,fixed,points,test)
    if (test is None or getattr(fix,"route_structure",None) is None or fix.route_tree.n<400
            or info.get("status") in ("SPARSE","UNCHANGED")
            or (fit is not None and (info.get("wide") or math.dist(fit[:2],seed[:2])<=.12))):
        return fit,info
    scene={}
    radius=.68
    hint=None
    if context is not None:
        from as2_agent.inspection.route_evidence85 import camera_match,corner_hint,repeated_hint
        radius=context.radius
        if context.jpeg:
            try:
                current=camera_match(fix,context.jpeg,context.stamp,seed)
                scene["visual85"]=current
                hint=repeated_hint(context.previous,current)
            except (cv2.error,ValueError,np.linalg.LinAlgError):
                scene["visual_error"]=True
        if hint is not None:
            scene["hint"]="PNP"
        elif context.tracked is not None:
            hint=context.tracked
            scene["hint"]="TRACKED"
        elif context.planes:
            polygon=fix.reference[4]["zones"]["MEETING"]["polygon"]
            hint=corner_hint(context.planes,polygon,seed,radius,scene.setdefault("corner",{}))
            if hint is not None:
                scene["hint"]="CORNER"
    candidate=scene_fit(fix,raw,points,test,seed,scene,radius,hint)
    if candidate is None:
        return fit,dict(info,scene=scene)
    local_reason=("AMBIGUOUS_SHIFT" if ambiguous_shift(info) else
                  info.get("cause",info.get("status","DELTA")))
    return candidate,dict(scene=scene,local_reason=local_reason,
                          support=scene["support"],wide=math.dist(candidate[:2],seed[:2])>.12)


def local_fit(fix,raw,seed,outline,fixed,points,test):
    from as2_agent.mapping.survey87 import ViewHistory
    from as2_agent.localization.map86 import close,world_points,wrap
    from as2_agent.inspection.semantic85 import in_room
    info = {}
    if len(points)<200 or fix.index.tree.n<400:
        return None,dict(status="SPARSE")
    proposal=outline_seed(outline,fixed,seed,info)
    initial=seed if proposal is None else proposal
    fit=fix.index.refine_3d(points,initial)
    if fit is None or not close(fit,initial):
        return None,dict(info,status="UNVERIFIED",cause="ICP" if fit is None else "SEED_DELTA")
    if not fix.index.height_ok(points,fit,info):
        return None,dict(info,status="UNVERIFIED",cause=info.get("height_reason","HEIGHT"))
    if not ViewHistory.distinct(fix.index.tree,points,fit,info):
        if proposal is not None:
            return None,dict(info,status="AMBIGUOUS")
        fit=constrain_axis(fix.index,points,seed,fit,info)
        if fit is None:
            return None,dict(info,status="UNVERIFIED",cause="AMBIGUOUS_SHIFT")
    if (fit is None or info.get("support", 0.) < .80 or fix.start_issue(fit)
            or in_room(fix.reference[4],fit)!=in_room(fix.reference[4],seed)
            or (fix.reference[2] is not None and not fix.clear_pose(fit))):
        return None, dict(info, status="UNVERIFIED")
    delta = math.dist(fit[:2],seed[:2])
    turn = abs(wrap(fit[2]-seed[2]))
    if delta < .02 and turn < .01:
        return None, dict(info, status="UNCHANGED")
    def residual(pose):
        return float(np.median(fix.index.tree.query(world_points(points,pose))[0]))
    gain = residual(seed)-residual(fit)
    info["gain_m"] = round(gain,4)
    info["wide"]=proposal is not None
    scales=test is not None and compare_structure(fix,raw,test,seed,fit,info)
    # Moving normal to a wall can be well constrained even if motion
    # parallel to it is not. Require held-out checks above 4 cm.
    if "held_axis_deg" in info and delta>.04 and not scales:
        return None,dict(info,status="WEAK_AXIS_SUPPORT")
    if proposal is not None and (info["support"]<.90 or gain<.03 or delta>.60
                                 or (getattr(fix,"route_tree",None) is not None and not scales)):
        return None,dict(info,status="UNVERIFIED_SHIFT")
    if (gain<.012 and not scales) or info.get("structure_gain",0.)<-.02:
        return None, dict(info, status="WEAK_GAIN")
    return fit, info


def ambiguous_shift(info):
    """A visual hint, partial-axis fit or second score cannot vote past a slide."""
    reasons=(info.get("status"),info.get("cause"),info.get("local_reason"),
             info.get("scene",{}).get("reason"))
    return ("held_axis_deg" in info or bool(info.get("weak_axes_deg"))
            or any(r in ("AMBIGUOUS_SHIFT","AMBIGUOUS") for r in reasons))


def floor_consistent(count,remaining,info):
    """A changing field of view need not erase half the conflicting ground."""
    if count<8:
        return remaining<=count
    if not info.get("wide"):
        return remaining<=.8*count
    s=info.get("scene",{})
    verified=(s.get("reason")=="MATCH" and s.get("held_out",0)>=180
              and s.get("fine_margin",0)>=.10 and s.get("fine_support",0)>=.70
              and s.get("coarse_gain",0)>=.015 and s.get("structure_gain",0)>=.05
              and s.get("scale_gap_m",1.)<=.08 and info.get("support",0)>=.90)
    return remaining<=(.85 if verified else .50)*count


class RouteReview:
    """One registration in flight, never wait for a worker on a sensor callback."""
    def __init__(self):
        self.job=self.seed=None
        self.votes=[]
        self.after=self.periodic_ns=self.last_ns=0
        self.stats=dict(submitted=0,completed=0,scene_checks=0,stale=0,unchanged=0,rejected={},
                        protected=0,tracked=0,expanded=0)
        self.restart()

    @property
    def radius(self):
        return 1.65 if self.misses>=5 else 1.10 if self.misses>=2 else .68

    def clear_misses(self):
        self.misses=self.failed_checks=0
        self.ambiguous=False
        self.first_miss=None
        self.previous=None
        self.tracked=None

    def projected(self,stamp,pose):
        """Motion-compensate a short-lived estimate only for the next search."""
        from as2_agent.localization.map86 import compose,relative
        if self.tracked is not None:
            when,old,estimate=self.tracked
            if 0<stamp-when<=1_200_000_000:
                return compose(estimate,relative(pose,old))
        return None

    def restart(self,*,keep_cooldown=False):
        """Forget the previous map binding and any in-flight observation."""
        self.reset()
        self.clear_misses()
        self.relocate=self.guard=None
        self.last_ns=self.next_rgb=0
        if not keep_cooldown:
            self.after=self.periodic_ns=0

    def failure(self,stamp,pose,reason):
        self.misses+=1
        self.ambiguous=reason=="AMBIGUOUS_SHIFT"
        if self.ambiguous:
            return
        self.failed_checks+=1
        if self.first_miss is None:
            self.first_miss=(stamp,pose.copy())
        since,start=self.first_miss
        # Repeated scans at a standstill add no odometry drift. In motion
        # stop using an unverified transform before extrapolating indefinitely.
        if (self.guard!="DOOR" and self.failed_checks>=8 and stamp-since>=2_000_000_000
                and math.dist(pose[:2],start[:2])>=1.5):
            self.relocate="MAP_DRIFT"

    def reset(self):
        if self.job is not None:
            self.job.cancel()
        self.job=self.seed=None
        self.votes.clear()

    def miss(self,stamp,status,reason):
        self.votes.clear()
        if reason=="UNCHANGED":
            self.stats["unchanged"]+=1
            self.clear_misses()
        else:
            self.failure(stamp,self.seed,reason)
            rejected=self.stats["rejected"]
            rejected[reason]=rejected.get(reason,0)+1
            status["reject"]=reason
        # Static agreement needs no immediate repeat. Otherwise recover
        # before a moving seed can leave the local ICP convergence basin.
        wait=900_000_000 if reason=="UNCHANGED" else 380_000_000
        self.after=stamp+180_000_000
        self.periodic_ns=stamp+wait

    def update(self,pool,fix,route,live,pose,stamp,raw,diag,*,jpeg=None,planes=(),guard=None):
        from as2_agent.localization.map86 import compose,relative,wrap
        if stamp<self.last_ns:
            self.restart()
        if stamp==self.last_ns:
            return None
        self.last_ns=stamp
        if getattr(route,"departure",None) is not None:
            guard=guard or "DEPARTURE"
        released=self.guard and not guard
        self.guard=guard
        if released:
            # Require observations taken *after* the manoeuvre. No buffered
            # transform may rebind the station on the release tick.
            self.reset()
            self.after=self.periodic_ns=0
            self.previous=None
        count=conflicts(route,live,pose)
        moved=self.seed is not None and (math.dist(self.seed[:2],pose[:2])>=.22
                                        or abs(wrap(pose[2]-self.seed[2]))>=.12)
        trigger=("AFTER_MANOEUVRE" if released else "GROUND_CONFLICT" if count>=8 else "VOTE" if self.votes else
                 "MOTION" if moved else "PERIODIC")
        if self.job is None and (stamp<self.after or (trigger=="PERIODIC" and stamp<self.periodic_ns)):
            return None
        status=diag["alignment85"]=dict(floor_cells=count,status="PENDING",trigger=trigger,
                                        guard=guard,misses=self.misses,radius_m=self.radius)
        if self.job is not None:
            status["trigger"]=self.trigger
            if not self.job.done():
                return None
            job,self.job=self.job,None
            self.stats["completed"]+=1
            status["age_ms"]=round((stamp-self.submitted)*1.e-6,1)
            if not 0<stamp-self.submitted<=500_000_000:
                self.stats["stale"]+=1
                status["status"]="STALE"
                self.miss(stamp,status,"STALE")
                return None
            try:
                fit,info=job.result()
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError,cv2.error):
                fit,info=None,dict(status="INVALID_SCAN")
            status.update(info)
            scene=info.get("scene",{})
            if scene:
                self.stats["scene_checks"]+=1
            if ambiguous_shift(info):
                self.previous=self.tracked=None
                status["status"]="HOLD_ODOMETRY"
                self.miss(stamp,status,"AMBIGUOUS_SHIFT")
                return None
            self.ambiguous=False
            if scene.get("visual85"):
                self.previous=scene["visual85"]
            if fit is None:
                reason=scene.get("reason") or info.get("cause") or info.get("status","NO_FIT")
                self.miss(stamp,status,reason)
                return None
            # Bring all estimates to this scan time. No prior observation
            # can vote again after rebinding, a clock reset or an odometry gap.
            candidate=compose(fit,relative(pose,self.seed))
            if not np.isfinite(candidate).all():
                status["status"]="CONFLICT"
                self.miss(stamp,status,"POSE_DELTA")
                return None
            remaining=conflicts(route,live,candidate)
            delta=math.dist(candidate[:2],pose[:2])
            turn=wrap(candidate[2]-pose[2])
            status.update(remaining_cells=remaining,delta_m=round(delta,4),delta_deg=round(math.degrees(turn),2))
            wide=info.get("wide",False)
            # Only the independently verified scene search may propose a
            # larger correction without a ground conflict. Require 3 scans.
            scene_shift=wide and scene.get("reason")=="MATCH"
            reject=None
            global_only=scene_shift and (delta>.60 or abs(turn)>.06)
            if (delta>(self.radius if scene_shift else .60 if wide else .12)
                    or abs(turn)>(.10 if scene_shift and self.radius>.68 else .06)):
                reject="POSE_DELTA"
            elif wide and not scene_shift and count<8:
                reject="FLOOR_CONFLICT"
            elif not floor_consistent(count,remaining,info):
                reject="FLOOR_CONFLICT"
            elif count<8 and info.get("support",0.)<.90:
                reject="LOW_SUPPORT"
            if reject:
                status["status"]="CONFLICT"
                self.miss(stamp,status,reject)
                return None
            key=(wide,scene_shift,global_only)
            for when,old,previous,kind in self.votes:
                prior=compose(previous,relative(pose,old))
                if (key!=kind or not 0<self.submitted-when<=900_000_000
                        or math.dist(prior[:2],candidate[:2])>=.035
                        or abs(wrap(prior[2]-candidate[2]))>=.018):
                    self.votes.clear()
                    break
            self.votes.append((self.submitted,pose.copy(),candidate,key))
            status["votes"]=len(self.votes)
            if len(self.votes)>=(3 if scene_shift else 2):
                if global_only and guard!="DOOR":
                    self.relocate="MAP_DRIFT"
                    status.update(status="RELOCALIZE",estimate=candidate.tolist())
                    self.votes.clear()
                    return None
                if guard:
                    # Preserve the active sweep, braking origin and door frame.
                    # Use the estimate to seed later searches, never as a command.
                    status.update(status="TRACKED",estimate=candidate.tolist())
                    self.stats["tracked"]+=1
                    self.votes.clear()
                    self.clear_misses()
                    if not global_only:
                        self.tracked=(stamp,pose.copy(),candidate.copy())
                    self.periodic_ns=stamp+380_000_000
                    return None
                status.update(status="APPLIED",before=pose.tolist(),after=candidate.tolist())
                self.restart()
                self.after=stamp+600_000_000
                self.periodic_ns=self.after
                return candidate
            status["status"]="FIRST_FIT" if len(self.votes)==1 else "CONFIRMING"
        if stamp>=self.after:
            self.seed=pose.copy()
            self.submitted=stamp
            self.trigger="VOTE" if self.votes else trigger
            self.after=stamp+180_000_000
            self.periodic_ns=stamp+900_000_000
            outline=live.relative(live.boundary()) if count>=8 else None
            args=()
            tracked=self.projected(stamp,pose)
            if getattr(fix,"route_structure",None) is not None and (
                    self.radius>.68 or count>=8 or self.votes or tracked is not None):
                self.stats["expanded"]+=int(self.radius>.68)
                image=jpeg if stamp>=self.next_rgb else None
                if image:
                    self.next_rgb=stamp+350_000_000
                args=(ReviewContext(self.radius,stamp,image,self.previous,tuple(planes),tracked),)
            if guard:
                self.stats["protected"]+=1
            self.job=pool.submit(register,fix,raw.copy(),self.seed,outline,getattr(route,"fixed",None),*args)
            self.stats["submitted"]+=1
        return None
