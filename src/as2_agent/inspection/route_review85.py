"""Asynchronous scan-to-map corrections for station visits and return trips."""
import math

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


def compare_structure(fix,raw,test,seed,fit,info):
    """Require the same withheld returns to improve on both scales."""
    from depth43 import ROT,TL
    from path6 import floor_plane
    from as2_agent.localization.start99 import level
    from as2_agent.localization.map86 import world_points
    if len(test)<180:
        return False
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


def register(fix, raw, seed, outline=None, fixed=None):
    """Use the immutable 3-D reference. Leave the global fixer's state alone."""
    from as2_agent.inspection.cart99 import static_centroids, sample
    from as2_agent.mapping.survey87 import ViewHistory
    from as2_agent.localization.map86 import close,world_points,wrap
    from as2_agent.inspection.semantic85 import in_room

    cloud=static_centroids(raw,())
    test=None
    if getattr(fix,"route_tree",None) is not None and len(cloud)>=600:
        test=sample(cloud[1::2],700)
        cloud=cloud[::2]
    points=sample(cloud,900)
    info = {}
    if len(points)<200 or fix.index.tree.n<400:
        return None,dict(status="SPARSE")
    proposal=outline_seed(outline,fixed,seed,info)
    initial=seed if proposal is None else proposal
    fit=fix.index.refine_3d(points,initial)
    if fit is None or not close(fit,initial) or not fix.index.height_ok(points,fit,info):
        return None,dict(info,status="UNVERIFIED")
    if not ViewHistory.distinct(fix.index.tree,points,fit,info):
        if proposal is not None:
            return None,dict(info,status="AMBIGUOUS")
        fit=constrain_axis(fix.index,points,seed,fit,info)
    if (fit is None or info.get("support", 0.) < .80 or fix.start_issue(fit)
            or in_room(fix.reference[4],fit)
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


class RouteReview:
    """One worker job at a time. Never hold the motion thread for registration."""
    def __init__(self):
        self.job = self.vote = None
        self.after = self.streak = 0
        self.periodic_ns=self.last_ns=0

    def reset(self):
        if self.job is not None:
            self.job.cancel()
        self.job = self.vote = None
        self.streak = 0

    def update(self, pool, fix, route, live, pose, stamp, raw, diag):
        from as2_agent.localization.map86 import compose, relative, wrap
        if stamp<self.last_ns:
            # A re-bound odometry epoch can have a different sensor clock.
            self.reset()
            self.after=self.periodic_ns=0
        if stamp==self.last_ns:
            return None
        self.last_ns=stamp
        count = conflicts(route,live,pose)
        if getattr(route,"departure",None) is not None:
            self.reset()
            return None
        self.streak = self.streak+1 if count>=8 else 0
        # Do not wait for a projected wall to overlap observed ground. In
        # particular, a drift parallel to a wall may never produce that event.
        if self.job is None and self.vote is None and stamp<self.periodic_ns and not self.streak:
            return None
        status = diag["alignment85"] = dict(floor_cells=count, status="OBSERVING",
                                           trigger="GROUND_CONFLICT" if count>=8 else "PERIODIC")
        if self.job is not None:
            status["status"] = "PENDING"
            if not self.job.done():
                return None
            job, self.job = self.job, None
            if not 0 < stamp-self.submitted <= 500_000_000:
                self.vote = None
                status["status"] = "STALE"
                return None
            try:
                fit, info = job.result()
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
                fit, info = None, dict(status="INVALID_SCAN")
            status.update(info)
            if fit is None:
                self.vote = None
                self.after = stamp+1_500_000_000
                return None
            # Bring each asynchronous result forward with the measured
            # odometry increment. Compare at the same time, in the same map.
            candidate = compose(fit,relative(pose,self.seed))
            remaining = conflicts(route,live,candidate)
            delta=math.dist(candidate[:2],pose[:2])
            turn=wrap(candidate[2]-pose[2])
            status.update(remaining_cells=remaining,delta_m=round(delta,4),delta_deg=round(math.degrees(turn),2))
            wide=info.get("wide",False)
            reject=None
            if delta>(.60 if wide else .12) or abs(turn)>.06:
                reject="POSE_DELTA"
            elif (wide and (count<8 or remaining>.5*count)) or remaining>(.8*count if count>=8 else count):
                reject="FLOOR_CONFLICT"
            elif count<8 and info.get("support",0.)<.90:
                reject="LOW_SUPPORT"
            if reject:
                self.vote = None
                self.after = stamp+1_500_000_000
                status.update(status="CONFLICT",reject=reject)
                return None
            if self.vote is not None:
                when, old, previous, was_wide = self.vote
                prior = compose(previous,relative(pose,old))
                if (wide==was_wide and 0 < stamp-when <= 900_000_000 and math.dist(prior[:2],candidate[:2]) < .035
                        and abs(wrap(prior[2]-candidate[2])) < .018):
                    status.update(status="APPLIED", before=pose.tolist(), after=candidate.tolist())
                    self.reset()
                    self.after = stamp+2_000_000_000
                    return candidate
            self.vote = stamp, pose.copy(), candidate, wide
            status["status"] = "FIRST_FIT"
        if (self.streak>=2 or self.vote is not None or stamp>=self.periodic_ns) and stamp>=self.after:
            self.seed = pose.copy()
            self.submitted = stamp
            self.after = stamp+180_000_000
            self.periodic_ns=stamp+1_000_000_000
            outline=live.relative(live.boundary()) if count>=8 else None
            self.job = pool.submit(register,fix,raw.copy(),self.seed,outline,getattr(route,"fixed",None))
            if self.vote is None:
                status["status"] = "PENDING"
        return None
