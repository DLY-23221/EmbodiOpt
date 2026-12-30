"""Stationary visual review and live LiDAR registration for atlas point visits."""
import math
from collections import deque

import numpy as np

from as2_agent.localization import axis99
from as2_agent.localization import lidar86
from as2_agent.localization import map86
from as2_agent.mapping import passage99
from as2_agent.inspection import semantic85
from as2_agent.localization import tracking96
from as2_agent.localization import view99
from as2_agent.mapping.navigation99 import CELL

RECOVERY_NS = 30_000_000_000
STABLE_FIXES = 5


def scan_centroids(cloud):
    """Balance dense returns without snapping the moving scan to cell centres."""
    if not len(cloud):
        return cloud
    # cloud() already clips to 9 m. Flat keys keep grouping cheap on raw scans.
    cells=np.rint(cloud/lidar86.VOXEL).astype(np.int32)
    cells-=cells.min(axis=0)
    keys=np.ravel_multi_index(cells.T,cells.max(axis=0)+1)
    _,group,count=np.unique(keys,return_inverse=True,return_counts=True)
    return np.column_stack([np.bincount(group,weights=axis)/count for axis in cloud.T])


def static_raw(raw,excluded):
    """Mask projected people, without cropping the LiDAR scan to the camera frustum."""
    if not len(excluded):
        return raw
    from depth43 import project_pair
    ids,_,uv,alt=project_pair(raw)
    keep=np.ones(len(raw),bool)
    for x,y,u,v in excluded:
        for a,b in (uv.T,alt.T):
            keep[ids[(a>=x-32)&(a<=u+32)&(b>=y-32)&(b<=v+32)]]=False
    return raw[keep]


def static_centroids(raw,excluded):
    return scan_centroids(lidar86.cloud(static_raw(raw,excluded),radius=lidar86.EXT_RADIUS))


def sample(points,limit):
    if len(points)<=limit:
        return points
    return points[np.linspace(0,len(points)-1,limit,dtype=int)]


def height_failure(info):
    """Keep the failed hypothesis, not a successful earlier seed or a map fix."""
    row=info.get("verified") or (info.get("refined") or [{}])[-1]
    keys=("pose","support","height_support","height_counts","height_reason","near")
    result={k:row[k] for k in keys if k in row}
    result["search_m"]=info.get("search_m")
    if info.get("full_scan",{}).get("reason")=="HEIGHT_CONFLICT":
        result["full_scan"]=height_failure(info["full_scan"])
    return result


class CartFix:
    """A stationary global fix seeds registration of each new scan, never a drive command."""
    def __init__(self,pool,reference,*,archive=None):
        self.pool=pool
        self.reference=reference
        self.index=None
        self.fine=None
        self.structure=None
        self.archive=archive
        self.refs=None
        self.job=None
        self.epoch=self.last_stamp=None
        self.origin=None
        self.scans=[]
        self.predictor=tracking96.Predictor()
        self.reason='WAIT_STILL'
        self.fixes=0
        self.review=None
        self.history=[]
        self.rejected=None
        self.recovery_start=None
        self.resume_at=0
        self.local_enabled=False
        self.last_check={}
        self.views=deque(maxlen=60)
        self.context=None
        self.new_points=None
        self.paired_fixes=0
        self.relative_fixes=0
        self.excluded=()
        self.recoveries=0
        self.expired=False
        self.window=3
        self.held=False
        self.disagreements=[]
        self.last_peer_stamp=None
        self.single_drops=0
        self.axis_anchor=None
        self.axis_origin=None
        self.stationary_guesses=deque(maxlen=30)
        self.guess_origin=None

    def start_issue(self,pose):
        """Registration needs map bounds. Traversability belongs to the planner."""
        grid,lo=self.reference[2:4]
        if not np.isfinite(pose).all():
            return "OUTSIDE_MAP"
        if grid is None:
            return None
        cell=np.floor(np.asarray(pose[:2])/CELL)-lo
        if (cell<0).any() or (cell>=grid.shape).any():
            return "OUTSIDE_MAP"
        return None

    def review_shift(self,frames,results,check_pose):
        """Use the original 2 cm GLIM volume to resolve a sliding 9 m match.

        A coarse hypothesis is a cross-check, never a vote. The fine matcher
        searches both radii, fits half the points and tests the withheld half.
        """
        from as2_agent.localization import fine99
        parent,meta,*_=self.reference
        if self.fine is None:
            self.fine=fine99.Reference(parent,meta,self.index)
        rows=[self.fine.frame(static_raw(f["raw"],f.get("excluded",())),check_pose=check_pose)
              for f in frames]
        detail=dict(fine99=[info["reason"] for _,info in rows],coarse99=[])
        coarse=[]
        for q,info in results:
            row=info.get("verified") or (info.get("refined") or [{}])[-1]
            guess=q if q is not None else row.get("pose")
            if q is None and guess is not None and check_pose(guess):
                guess=None
            coarse.append(guess)
            detail["coarse99"].append(dict(pose=None if guess is None else list(guess),
                                            margin=row.get("surface",{}).get("margin")))
        poses=[q for q,_ in rows]
        candidate,votes=view99.majority(poses)
        detail["fine_votes"]=list(votes)
        if candidate is None:
            proposed=axis99.nominate([r for _,r in rows],coarse,detail)
            return proposed,(),detail
        detail["fine_best99"]=[dict(pose=q.tolist()) if q is not None else None for q in poses]
        if any(q is None or not map86.close(q,candidate) for q in coarse):
            return None,(),detail
        # A dissenting place or inadequate structure is not an abstention.
        if any(reason not in ("MATCH","AMBIGUOUS_SHIFT") for reason in detail["fine99"]):
            return None,(),detail
        if any(q is not None and not map86.close(q,candidate) for q in poses):
            return None,(),detail
        if len(votes)==3 and all(info.get("height_m") is not None for _,info in rows):
            detail.update(heights99=[info["height_m"] for _,info in rows],
                          coarse_scatter99=axis99.profile(coarse))
        return candidate,votes,detail

    def local_match(self,frames,clouds):
        """Each scan independently fits the map. Compare in the last scan's frame."""
        fits=[]
        checks=[]
        for frame,cloud in zip(frames,clouds):
            info={}
            if frame["excluded"]:
                points=static_centroids(frame["raw"],frame["excluded"])
            else:
                points=scan_centroids(cloud)
            info.update(points=len(points),excluded=len(frame["excluded"]))
            q=tracking96.stable_fit(self.index,points,frame["local_seed"],info,
                                    context=frame.get("context"))
            checks.append(info)
            if q is not None:
                delta=map86.relative(frames[-1]["odom"],frame["odom"])
                q=map86.compose(q,delta)
            fits.append(q)
        pose,votes=view99.majority(fits)
        if pose is not None and not map86.close(pose,frames[-1]["local_seed"]):
            pose,votes=None,()
        return pose,votes,dict(local_votes=list(votes),local_checks=checks,
                               prior=frames[-1]["local_seed"].tolist())

    def global_start(self,frames,clouds,results,detail,observations,check_pose):
        """An invalid coarse location does not eliminate other parts of the atlas."""
        from as2_agent.localization import fine99
        from as2_agent.localization import start99
        parent,meta,grid,lo,_=self.reference
        diag={}
        detail["start99"]=diag
        if self.archive is not None:
            folder,self.archive=self.archive,None
            try:
                file=start99.save_burst(folder,meta["revision"],frames)
                diag["local_file"]=file.name
                print("本机起点复核点云",file,flush=True)
            except OSError as exc:
                diag["archive_error"]=str(exc)
        if self.fine is None:
            self.fine=fine99.Reference(parent,meta,self.index)
        if self.structure is None:
            self.structure=start99.Structure(self.fine.tree.data,grid,lo)
        scans=[static_raw(f["raw"],f.get("excluded",())) for f in frames]
        hints=[c["pose"] for c in detail.get("fine_best99",()) if c]
        hints.extend(q for q,_ in results if q is not None)
        pose=start99.resolve(self.structure,self.fine.tree,self.index,scans,clouds,diag,
                             check_pose=check_pose,observations=observations,hints=hints)
        if pose is None:
            return None
        known=[q for q,_ in results if q is not None]
        known.extend(c["pose"] for c,reason in zip(detail.get("fine_best99",()),detail.get("fine99",()))
                     if c and reason=="MATCH")
        if any(not map86.close(q,pose) for q in known):
            diag["reason"]="POSE_CONFLICT"
            return None
        # Map membership is independent of the permission to cross the door.
        diag["inside_room"]=semantic85.in_room(self.reference[4],pose)
        detail.update(source="GLIM_START",fine_anchor99=dict(ok=True,axis_deg=None,
                      source="GLIM_START",checks=diag["common"]))
        return pose

    def prepare(self):
        """Build the shared reference index outside the live capture loop."""
        if self.index is None:
            parent,meta=self.reference[:2]
            self.refs=map86.load(parent)
            self.index=lidar86.index_for(parent,meta,radius=lidar86.EXT_RADIUS)

    def register(self,frames):
        """Worker only. Return all decisions with the job, never across cancelled bursts."""
        self.prepare()
        clouds=[lidar86.cloud(f["raw"],radius=lidar86.EXT_RADIUS) for f in frames]
        local={}
        if len(frames)==3 and all(f.get("local_seed") is not None for f in frames):
            pose,votes,local=self.local_match(frames,clouds)
            if pose is not None:
                vision=view99.review(self.refs,frames,pose,None)
                report=dict(vision,**local,source="LOCAL_ICP",votes=list(votes),pose=pose.tolist())
                if vision["status"]=="SENSOR_CONFLICT":
                    return None,"POSE_CONFLICT",report
                if vision["status"]!="AMBIGUOUS":
                    return pose,"VERIFIED",report
        # If the first vote splits, extend the same stationary burst once.
        # The worker owns its frames. A cancelled burst cannot seed a new job.
        for i,(frame,cloud) in enumerate(zip(frames,clouds)):
            if len(frames)!=5 or i>=3 or "fit" not in frame:
                frame["fit"]=self.index.extended_fix(cloud)
        rejected={}
        def check_pose(q):
            issue=self.start_issue(q)
            if issue:
                row=rejected.setdefault(issue,dict(count=0,example=list(q)))
                row["count"]+=1
            return issue

        results=[]
        for frame in frames:
            q,info=frame["fit"]
            issue=check_pose(q) if q is not None else None
            results.append((None,dict(info,reason=issue)) if issue else (q,info))
        reasons=[info["reason"] for _,info in results]
        pose,votes=view99.majority([p for p,_ in results])
        recheck=sorted(reasons)==["AMBIGUOUS_SHIFT","MATCH","MATCH"]
        if pose is not None and len(frames)==3 and len(votes)<3 and not recheck:
            return None,"EXTEND_BURST",dict(status="PENDING",laser=reasons)
        detail={}
        if (pose is None and len(frames)==3 and reasons.count("AMBIGUOUS_SHIFT")>=2
                and set(reasons)<= {"MATCH","AMBIGUOUS_SHIFT"}):
            pose,votes,detail=self.review_shift(frames,results,check_pose)
            recheck=pose is not None and len(votes)==2
        observations=None
        review_frames=frames
        if (pose is None and len(frames) in (3,5) and self.reference[2] is not None
                and "FIT_ERROR" not in reasons):
            # After an extended vote, keep earlier positive laser fixes as
            # cross-checks. Only the last three pairs supply new evidence.
            review_frames=frames[-3:]
            observations=view99.observe(self.refs,review_frames,propose=True)
            pose=self.global_start(review_frames,clouds[-3:],results,detail,observations,check_pose)
            if pose is not None:
                votes=tuple(range(len(frames)-3,len(frames)))
        seen=set()
        peers=[]
        for frame in frames:
            stamp=frame.get("peer_stamp")
            peer=frame["other"]
            if peer is not None and not self.review and check_pose(peer):
                peer=None
            peers.append(None if stamp in seen else peer)
            if stamp is not None:
                seen.add(stamp)
        other,_=view99.majority(peers)
        conflict=pose is not None and other is not None and not map86.close(pose,other)
        visual=view99.review(self.refs,review_frames,pose,other if conflict else None,
                             observations=observations)
        if rejected:
            visual["rejected99"]=rejected
        visual.update(local)
        visual.update(detail)
        visual["laser"]=reasons
        visual["votes"]=list(votes)
        if "HEIGHT_CONFLICT" in reasons:
            visual["height99"]=[height_failure(r) if r["reason"]=="HEIGHT_CONFLICT" else None
                                for _,r in results]
            if self.reference[2] is not None:
                from as2_agent.localization import start99
                for row,cloud in zip(visual["height99"],clouds):
                    if row is not None:
                        start99.explain(self.index,cloud,row,*self.reference[2:4])
        if pose is None:
            if "start99" in detail:
                visual["status"]="START_UNRESOLVED"
            elif detail:
                visual["status"]="SHIFT_UNRESOLVED"
            return None,"NO_CONSENSUS",visual
        if visual["status"]=="SENSOR_CONFLICT":
            return None,"POSE_CONFLICT",visual
        if detail:
            pnp,_=view99.majority([row["pnp"] for row in visual["frames"]])
            if visual["status"]=="AMBIGUOUS" or (pnp is not None and not map86.close(pnp,pose)):
                return None,"NO_CONSENSUS",visual
        if "axis99" in detail:
            corrected=axis99.visual_fix(pose,detail["axis99"]["axis_deg"],visual)
            if corrected is not None:
                pose=corrected
            scans=[static_raw(f["raw"],f.get("excluded",())) for f in frames]
            ok,evidence=axis99.verify(self.fine.tree,scans,pose,detail,corrected is not None)
            visual.update(axis_checks=evidence,axis_source="PNP" if corrected is not None else "TRANSVERSE")
            if not ok:
                visual.update(vision_status=visual["status"],status="SHIFT_UNRESOLVED")
                return None,"NO_CONSENSUS",visual
            visual.update(source="AXIS_FUSION",votes=[i for i,c in enumerate(evidence) if c["ok"]])
            conflict=other is not None and not map86.close(pose,other)
            if conflict:
                visual["other"]=other.tolist()
                return None,"POSE_CONFLICT",visual
        if recheck:
            # Only two independent global laser fixes can nominate a seed.
            # Require fresh XYZ alignment and the 24-direction test for all
            # three scans, including the one with an ambiguous translation.
            failed="NO_CONSENSUS" if detail else "EXTEND_BURST"
            if visual["status"]!="SUPPORT":
                return None,failed,visual
            checks=[tracking96.stable_fit(self.index,scan_centroids(cloud),pose)
                    for cloud in clouds]
            if any(q is None or not map86.close(q,pose) for q in checks):
                return None,failed,visual
            pose=map86.consensus(checks)
            if pose is None:
                return None,failed,visual
            visual["rechecked"]=True
        issue=self.start_issue(pose)
        if issue:
            visual["status"]=issue
            return None,"NO_CONSENSUS",visual
        if self.reference[2] is not None:
            visual["map_overlap"]=not self.clear_pose(pose)
        visual["pose"]=pose.tolist()
        if conflict:
            visual["other"]=other.tolist()
            # ORB evidence can reject a distant alias, never resolve centimetre
            # scale errors or select a position supported by only the camera.
            if visual["status"]!="SUPPORT" or math.dist(pose[:2],other[:2])<1.:
                return None,"POSE_CONFLICT",visual
            visual["other_support"]=[]
            for cloud in clouds:
                points=scan_centroids(cloud)
                metrics={}
                if len(points)<200 or self.index.height_ok(points,other,metrics):
                    return None,"POSE_CONFLICT",visual
                visual["other_support"].append(metrics["support"])
                if metrics["support"]>=.35:
                    return None,"POSE_CONFLICT",visual
            visual["rejected"]=other.tolist()
        # Only the three independent, unanimous GLIM fits can supply this
        # fallback. Run the expensive withheld-point checks here in the worker.
        if (detail.get("fine99")==["MATCH"]*3 and len(votes)==3
                and "heights99" in detail and not conflict):
            scans=[static_raw(f["raw"],f.get("excluded",())) for f in frames]
            visual["fine_anchor99"]=axis99.fine_anchor(self.fine.tree,scans,pose,detail,visual)
        return pose,"VERIFIED",visual

    def excluded_prior(self,odom,epoch,pose):
        if self.rejected is None or self.rejected[0]!=epoch or pose is None:
            return False
        _,origin,alias=self.rejected
        return map86.close(map86.compose(alias,map86.relative(odom,origin)),pose)

    def agrees_with_anchor(self,odom,epoch,pose):
        anchor=self.predictor.fix
        if anchor is None or anchor[0]!=epoch or self.review:
            return False
        _,_,origin,last=anchor
        return map86.close(map86.compose(last,map86.relative(odom,origin)),pose)

    def retry(self,reason,stamp,odom,other):
        self.reason=reason
        if self.index is None:
            return
        if self.review is not None:
            if reason=="LOCALIZATION_LOST":
                self.reason="RELOCALIZING"
            return
        if reason=="LOCALIZATION_LOST" and self.fixes:
            if self.recovery_start is None:
                self.recovery_start=stamp
            if stamp-self.recovery_start>=RECOVERY_NS:
                self.expired=True
                return
            stamp=self.recovery_start
            self.local_enabled=True
        else:
            self.local_enabled=False
        self.review=(stamp,odom.copy(),other,reason)
        self.reason="RELOCALIZING"

    def local_seed(self,epoch,odom):
        # Never use the prior as a fix. Same epoch, continuous feedback and
        # the station's existing pose-jump envelope bound this search only.
        anchor=self.predictor.fix
        if not self.local_enabled or anchor is None or epoch!=anchor[0]:
            return None
        delta=map86.relative(odom,anchor[2])
        if np.linalg.norm(delta[:2])>.15 or abs(delta[2])>.13:
            self.local_enabled=False
            return None
        return map86.compose(anchor[3],delta)

    def clear_pose(self,pose):
        """Historical footprint diagnostic, also used when publishing station poses."""
        _,_,grid,lo,_=self.reference
        return passage99.clear(grid,lo,[pose],.42)

    def remember_view(self,epoch,stamp,odom,pose,points):
        # Cap the old view's weight. Never chain a multi-view fix into another.
        if len(points)>600:
            points=points[np.linspace(0,len(points)-1,600,dtype=int)]
        self.views.append((epoch,stamp,odom.copy(),pose.copy(),points.copy()))

    def tracking_ready(self):
        return (self.fixes>=max(STABLE_FIXES,self.resume_at)
                and self.review is None and not self.held)

    def context_for(self,epoch,stamp,odom):
        recent=[]
        tracking=self.tracking_ready()
        for segment,when,old,pose,points in reversed(self.views):
            if segment!=epoch or not 0<stamp-when<=5_000_000_000:
                break
            if math.dist(odom[:2],old[:2])>1.:
                continue
            angle=abs(map86.wrap(odom[2]-old[2]))
            if angle>=.32:
                expected=map86.compose(pose,map86.relative(odom,old))
                return expected,map86.relative(old,odom),points
            if (len(recent)<2 and stamp-when<=(1_000_000_000 if tracking else 450_000_000)
                    and angle<=(.24 if tracking else .08)
                    and math.dist(odom[:2],old[:2])<=(.15 if tracking else .05)):
                recent.append((map86.compose(pose,map86.relative(odom,old)),
                               map86.relative(old,odom),points))
        # Two independent nearby scans may stabilize a borderline shift test.
        # Bound their combined weight and never refresh this history from a joint fix.
        if len(recent)==2:
            expected=recent[0][0]
            other=recent[1][0]
            if (math.dist(expected[:2],other[:2])<=.04
                    and abs(map86.wrap(expected[2]-other[2]))<=.025):
                # Centroids have spatially sorted keys. Taking even entries from
                # both scans repeatedly drops the same half of a static wall.
                paired=np.vstack([map86.world_points(p[i::2],delta)
                                  for i,(_,delta,p) in enumerate(recent)])
                return expected,np.zeros(3),paired
        return None

    def correct(self,raw,seed):
        centroids=static_centroids(raw,self.excluded)
        # Use more measured centroids when verifying a held or recovered pose.
        limit=1800 if self.held or self.review else 600
        points=sample(centroids,limit)
        self.last_check=dict(points=len(points),excluded=len(self.excluded))
        pose=tracking96.stable_fit(self.index,points,seed,self.last_check,
                                   context=self.context,tracking=self.tracking_ready(),
                                   axis_anchor=self.axis_anchor,
                                   axis_points=sample(centroids,1800) if self.axis_anchor is not None else None)
        # While stabilizing a new fix, recheck a positive but inconclusive
        # two-scan comparison with more of this same scan. No additional vote.
        if (pose is None and not self.tracking_ready() and self.axis_anchor is None
                and limit==600 and len(centroids)>limit and self.last_check.get("recent_pair")
                and self.last_check.get("combined_margin",0)>0):
            points=sample(centroids,1800)
            self.last_check=dict(points=len(points),excluded=len(self.excluded),
                                 sparse_margin=self.last_check["shift_margin"])
            pose=tracking96.stable_fit(self.index,points,seed,self.last_check,context=self.context)
        if pose is None:
            return None
        if (self.start_issue(pose) or semantic85.in_room(self.reference[4],pose)
                !=semantic85.in_room(self.reference[4],seed)):
            self.last_check["blocked"]=True
            return None
        if self.reference[2] is not None:
            self.last_check["map_overlap"]=not self.clear_pose(pose)
        if self.axis_anchor is not None and self.axis_anchor[0] is None and "constrained_deg" in self.last_check:
            # Bind once. A later frame cannot choose a different sliding axis.
            self.axis_anchor=(self.last_check["constrained_deg"],self.axis_anchor[1])
        self.new_points=points
        return pose

    def record_scatter(self,epoch,odom,report):
        """Only compare optima at one stationary viewpoint. No votes across jobs."""
        guesses=[r.get("pose") for r in report.get("coarse99",())]
        if len(guesses)!=3 or any(q is None for q in guesses):
            self.stationary_guesses.clear()
            return
        if not self.stationary_guesses:
            self.guess_origin=(epoch,odom.copy())
        self.stationary_guesses.extend(guesses)
        report["stationary99"]=axis99.profile(self.stationary_guesses)

    def check_stationary(self,epoch,stamp,odom,twist):
        moving=np.linalg.norm(twist[:2])>.035 or abs(twist[2])>.045
        def changed(origin):
            return (moving or epoch!=origin[0] or math.dist(odom[:2],origin[1][:2])>.025
                    or abs(map86.wrap(odom[2]-origin[1][2]))>.025)
        if self.guess_origin is not None and changed(self.guess_origin):
            self.stationary_guesses.clear()
        if self.axis_anchor is not None and (self.review or self.tracking_ready()
                or changed(self.axis_origin) or stamp-self.axis_origin[2]>1_000_000_000):
            self.axis_anchor=None

    def reset_burst(self):
        self.origin=None
        self.scans.clear()
        self.window=3
        if self.job is not None:
            self.job.cancel()
            self.job=None

    def reacquire(self,stamp):
        """Keep the GLIM reference, discard everything tied to the lost frame."""
        self.reset_burst()
        self.epoch=self.last_stamp=self.axis_anchor=self.axis_origin=None
        self.guess_origin=self.last_peer_stamp=self.rejected=None
        self.new_points=self.context=None
        self.predictor=tracking96.Predictor()
        self.views.clear()
        self.stationary_guesses.clear()
        self.disagreements.clear()
        self.held=self.local_enabled=False
        # No odometry seed and no prior pose. update() must collect a new
        # stationary burst and confirm the winning fit on the latest scan.
        self.review=(stamp,None,None,"LOCALIZATION_LOST")
        self.recovery_start=stamp
        self.last_check={}
        self.reason="RELOCALIZING"

    def update(self,stamp,epoch,odom,twist,raw,other,*,jpeg=None,excluded=(),peer_stamp=None):
        self.last_check={}
        now=stamp*1e-9
        odom=np.asarray(odom,float)
        if (not epoch or stamp<=0 or odom.shape!=(3,) or not np.isfinite(odom).all()
                or not np.isfinite(twist).all() or self.epoch not in (None,epoch)
                or (self.last_stamp is not None and not 0<stamp-self.last_stamp<=350_000_000)):
            self.reset_burst()
            self.axis_anchor=None
            self.stationary_guesses.clear()
            self.reason='LOCALIZATION_LOST' if self.fixes or self.review else 'WAIT_STILL'
            self.last_stamp=None
            return None
        self.last_stamp,self.epoch=stamp,epoch
        self.check_stationary(epoch,stamp,odom,twist)
        global_vote=False
        prior=None
        if self.review:
            start,origin,previous,cause=self.review
            if stamp-start>=RECOVERY_NS:
                self.reset_burst()
                self.expired=True
                self.reason=cause
                return None
            prior=self.local_seed(epoch,odom)
            if previous is not None:
                expected=map86.compose(previous,map86.relative(odom,origin))
                if other is not None and not map86.close(expected,other):
                    self.reason="POSE_CONFLICT"
                    return None
                other=expected
                # Already a disputed transform. Test it against each fresh
                # scan, even if the original planar proof has since expired.
                peer_stamp=None
        if not self.fixes or self.review:
            if (np.linalg.norm(twist[:2])>.035 or abs(twist[2])>.045
                    or (self.origin is not None and (math.dist(odom[:2],self.origin[:2])>.025
                        or abs(map86.wrap(odom[2]-self.origin[2]))>.025))):
                self.reset_burst()
                self.reason='WAIT_STILL'
                return None
            # A late RGB pair can still invalidate the stationary burst above.
            # Never add it to the burst, consume a result or anchor on it.
            if raw is None:
                self.reason="WAIT_FRESH_SCAN"
                return None
            if self.job is None:
                if self.origin is None:
                    self.origin=odom.copy()
                self.scans.append(dict(stamp_ns=stamp,raw=raw.copy(),jpeg=bytes(jpeg) if jpeg is not None else None,
                                       local_seed=prior,odom=odom.copy(),
                                       context=self.context_for(epoch,stamp,odom) if prior is not None else None,
                                       excluded=tuple(excluded),other=other,peer_stamp=peer_stamp))
                self.reason='LOCATING'
                if len(self.scans)==self.window:
                    self.job=self.pool.submit(self.register,tuple(self.scans))
                return None
            if not self.job.done():
                self.reason="LOCATING"
                return None
            seed,self.reason,*reports=self.job.result()
            if (seed is not None and reports and reports[0].get("source")=="GLIM_START"
                    and any(np.array_equal(raw,f["raw"],equal_nan=True) for f in self.scans)):
                self.reason="WAIT_FRESH_SCAN"
                return None
            if reports and reports[0].get("source")=="LOCAL_ICP" and seed is not None:
                seed=map86.compose(seed,map86.relative(odom,self.scans[-1]["odom"]))
                if prior is None or not map86.close(seed,prior):
                    seed,self.reason=None,"NO_CONSENSUS"
            if self.reason=="EXTEND_BURST" and self.window==3:
                self.window=5
                self.job=None
                print("定位结果有分歧，保持静止，自动补采两帧。",flush=True)
                return None
            if reports:
                report=reports[0]
                self.record_scatter(epoch,odom,report)
                global_vote=len(report.get("votes",()))>=3 or report.get("rechecked",False)
                report.update(trigger=self.review[3] if self.review else "START",stamp_ns=stamp,
                              result=self.reason)
                self.history.append(report)
                if "fine99" in report:
                    print("平移歧义，GLIM 2 厘米点云复核",report["fine99"],flush=True)
                if "rejected99" in report:
                    rejected=report["rejected99"]
                    print("起点候选剔除次数　地图外",rejected.get("OUTSIDE_MAP",{}).get("count",0),flush=True)
                if report.get("map_overlap") and seed is not None:
                    print("定位候选与历史占地重叠，交由规划器检查起步方向。",flush=True)
                if "start99" in report:
                    search=report["start99"]
                    vision=search.get("vision",{})
                    print("全图分层重定位",search["reason"],"候选",search.get("proposals",0),
                          "视觉参考帧",[r["keyframe"] for r in vision.get("rgb_seeds",())],
                          "各地点通过帧数",[len(g["passed"]) for g in search.get("clusters",())],
                          "选择依据",search.get("selection","未选定"),flush=True)
                    review=search.get("shift_review",{})
                    if search["reason"]=="VERIFIED" and review.get("borderline"):
                        print("三帧位置一致，两帧通过平移检查，第 %d 帧临界，整组复核通过。"
                              %(review["borderline"][0]+1),flush=True)
                if "axis99" in report:
                    print("弱约束方向 %.1f°"%report["axis99"]["axis_deg"],
                          "证据",report.get("axis_source","未通过"),
                          "横向结构分差",[round(c["margin"],3) if c.get("margin") is not None else None
                                      for c in report.get("axis_checks",())],flush=True)
                anchor=report.get("fine_anchor99",{})
                fused=report.get("source")=="AXIS_FUSION"
                if anchor.get("ok") and any(np.array_equal(raw,f["raw"],equal_nan=True) for f in self.scans):
                    anchor.update(ok=False,reason="DUPLICATE_FRESH_SCAN")
                if seed is not None and (fused or anchor.get("ok")):
                    last=self.scans[-1]
                    pts=sample(static_centroids(last["raw"],last["excluded"]),1800)
                    deg=report["axis99"]["axis_deg"] if fused else anchor["axis_deg"]
                    self.axis_anchor=(deg,pts)
                    self.axis_origin=(epoch,odom.copy(),stamp)
                    seed=map86.compose(seed,map86.relative(odom,last["odom"]))
                print("巡检定位候选",report.get("source","GLOBAL"),self.reason,"视觉复核",report["status"],
                      "支持点",[r["primary"] for r in report.get("frames",[])],
                      f'雷达一致 {len(report.get("votes",()))}/{len(self.scans)}',
                      "已排除二维误匹配" if "rejected" in report else
                      "三帧点云复核通过" if report.get("rechecked") else "",flush=True)
            self.reset_burst()
            if seed is None:
                if self.review and self.reason!="POSE_CONFLICT":
                    self.reason="RELOCALIZING"
                    print(f"保持停车，继续定位复核。剩余约 {(RECOVERY_NS-(stamp-start))*1e-9:.1f} 秒。",flush=True)
                return None
            if reports and "rejected" in reports[0]:
                self.rejected=(epoch,odom.copy(),reports[0]["rejected"])
        else:
            seed=self.predictor.predict(epoch,now,odom,age=.35)
        if seed is None:
            if self.held:
                self.retry("LOCALIZATION_LOST",stamp,odom,None)
            else:
                self.reason='LOCALIZATION_LOST'
            return None
        self.new_points=None
        self.excluded=excluded
        self.context=self.context_for(epoch,stamp,odom) if not self.review or prior is not None else None
        pose=self.correct(raw,seed)
        if self.history and self.history[-1]["stamp_ns"]==stamp:
            self.history[-1].update(fresh_icp=pose is not None,fresh_check=self.last_check.copy())
            if pose is None:
                print("候选未通过最新点云复核，保持停车。",flush=True)
            elif "constrained_deg" in self.last_check:
                print("最新点云仅约束 %.1f° 方向，垂直方向和朝向由雷达更新。"
                      %self.last_check["constrained_deg"],flush=True)
        if pose is not None and prior is not None and not map86.close(pose,prior):
            self.reason="POSE_CONFLICT"
            return None
        if pose is None:
            self.axis_anchor=None
            if self.fixes and not self.held and not self.review and self.index is not None:
                self.held=True
                self.single_drops+=1
                self.reason="HOLD_FIX"
                return None
            self.retry("LOCALIZATION_LOST",stamp,odom,None)
            return None
        self.held=False
        different=(other is not None and not map86.close(other,pose)
                   and not self.excluded_prior(odom,epoch,other))
        if peer_stamp is None or peer_stamp!=self.last_peer_stamp:
            self.disagreements=(self.disagreements+[different])[-5:]
            if peer_stamp is not None:
                self.last_peer_stamp=peer_stamp
        stable=(global_vote and map86.close(seed,pose)) or self.agrees_with_anchor(odom,epoch,pose)
        if different and (self.review or sum(self.disagreements)>=3 or not stable):
            self.retry("POSE_CONFLICT",stamp,odom,other)
            return None
        if self.review is not None:
            self.recoveries+=1
            print("定位已恢复，将从当前位置重新规划。",flush=True)
            self.resume_at=self.fixes+STABLE_FIXES
            self.local_enabled=False
            self.review=None
            self.disagreements.clear()
        self.predictor.anchor(epoch,now,odom,pose)
        if self.last_check.get("relative_icp"):
            self.relative_fixes+=1
        elif self.last_check.get("multi_view"):
            self.paired_fixes+=1
        elif self.new_points is not None:
            self.remember_view(epoch,stamp,odom,pose,self.new_points)
        self.fixes+=1
        if self.fixes>=self.resume_at:
            self.recovery_start=None
        self.reason='MAP_ICP'
        return pose
