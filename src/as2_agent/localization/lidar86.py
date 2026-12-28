"""Global scan matching for candidate survey maps only. No steering or motion."""
import hashlib
import json
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from depth43 import ROT, TL
from as2_agent.navigation.grid50 import wrap
from as2_agent.navigation.maps57 import match60, score60, MATCH_MIN_SCORE, MATCH_SCORE_GAP
from place47 import CELL
from as2_agent.localization import map86 as visual

VOXEL=np.array([.08,.08,.12])
NEAR_RADIUS=6.
EXT_RADIUS=9.


def cloud(raw,*,radius=NEAR_RADIUS):
    # CAD frame at rest. Omit the near-body field, floor and ceiling.
    if raw.ndim!=2 or raw.shape[1]!=3:
        raise ValueError("雷达点云格式错误")
    p=raw[np.isfinite(raw).all(1)]@ROT["CAD_Z90"].T+TL
    return p[(p[:,0]>.58)&(p[:,2]>.10)&(p[:,2]<2.30)&(np.linalg.norm(p[:,:2],axis=1)<radius)]


def columns(p):
    # This is vertical structure within one scan, independent of view counts.
    vox=np.unique(np.rint(p/[CELL,CELL,.14]).astype(np.int32),axis=0)
    xy,n=np.unique(vox[:,:2],axis=0,return_counts=True)
    return xy[n>=2]


def voxels(p):
    return np.unique(np.rint(p/VOXEL).astype(np.int32),axis=0)


def training(folder,meta,*,radius=NEAR_RADIUS):
    # Continuous exports use a distinct training namespace. Only legacy
    # surveys put their independent holdout in the last sample file.
    continuous=meta.get("source")=="GLIM99"
    files=sorted(folder.glob("scan99_*.npz" if continuous else "sample_*.npz"))
    training_files=set(files if continuous else files[:-1])
    scans={}
    for frame in meta["frames"]:
        i=frame["sample"]
        path=folder/(f"scan99_{i:04d}.npz" if continuous else f"sample_{i:04d}.npz")
        if i in scans or path not in training_files:
            raise ValueError("参考点云缺失、重复或混入了留出帧。")
        if "sample_digest" in frame and hashlib.sha256(path.read_bytes()).hexdigest()!=frame["sample_digest"]:
            raise ValueError("参考点云与建图时的文件不符。")
        with np.load(path,allow_pickle=False) as sample:
            if not np.allclose(sample["pose4"],frame["odom"],rtol=0,atol=1e-7):
                raise ValueError("参考点云与关键帧里程计不一致。")
            scans[i]=cloud(sample["raw"],radius=radius)
    return scans


def refine_scan(tree,v,seed):
    """Match in XYZ, optimize only XY and yaw on the level floor."""
    pose=seed.copy()
    for it in range(24):
        limit=.25 if it<8 else .14
        d,ids=tree.query(visual.world_points(v,pose),distance_upper_bound=limit)
        ok=d<limit
        if ok.sum()<30:
            return None
        a,b=v[ok,:2],tree.data[ids[ok],:2]
        ac,bc=a.mean(0),b.mean(0)
        cross=(a-ac).T@(b-bc)
        yaw=math.atan2(cross[0,1]-cross[1,0],np.trace(cross))
        nxt=np.r_[bc-visual.rot(yaw)@ac,yaw]
        if it>=8 and np.linalg.norm(nxt-pose)<1e-4:
            pose=nxt
            break
        pose=nxt
    return pose


def surface_match(tree,pts,info,*,yaw=0.,directions=8):
    """Test overlap and uniqueness versus 25 cm offsets in the scan frame."""
    d,idx=tree.query(pts,distance_upper_bound=.15)
    good=d<.15
    score=float(good.mean())
    bins=np.clip((pts[:,2]/.8).astype(int),0,2)
    bands=[float(good[bins==k].mean()) for k in range(3) if (bins==k).sum()>=60]
    margin=score-max(np.mean(tree.query(pts+[.25*math.cos(t),.25*math.sin(t),0],
                     distance_upper_bound=.15)[0]<.15) for t in yaw+np.arange(directions)*(2*math.pi/directions))
    info.update(visible=len(pts),support=round(score,4),bands=bands,margin=round(float(margin),4),
                unique_voxels=len(np.unique(idx[good])))
    if (score<.70 or sum(b>=.60 for b in bands)<2 or margin<.10 or
            info["unique_voxels"]<.25*len(pts)):
        return False
    return True


class Index:
    def __init__(self,scans,*,centers=None):
        if centers is not None and len(centers)!=len(scans):
            raise ValueError("参考位置与点云数量不一致。")
        self.centers=cKDTree(centers) if centers is not None else None
        self.fixed=np.unique(np.vstack([columns(p) for p in scans]),axis=0)
        v,n=np.unique(np.vstack([voxels(p) for p in scans]),axis=0,return_counts=True)
        # voxels() deduplicates each scan. Keep the union for localization,
        # retaining the independent keyframe count in tree.data order.
        self.tree=cKDTree(v*VOXEL)
        self.view_counts=n
        self.stats=dict(reference_voxels=self.tree.n,
                        single_view_voxels=int(np.count_nonzero(n==1)),
                        stable_voxels=int(np.count_nonzero(n>=2)))

    def refine_3d(self,v,seed):
        return refine_scan(self.tree,v,seed)

    def covered(self,v,pose):
        # One keyframe in range is enough to include a far return in the
        # height test. This does not imply that the location is free.
        world=visual.world_points(v,pose)
        distance,_=self.centers.query(world[:,:2],k=1)
        return distance<EXT_RADIUS

    def distinct_surface(self,v,pose,info):
        # Without a visual or odometry prior, a dense union can fit several
        # wall positions. Reuse the wide visual registration's shift test.
        if not info["single_view_hits"]:
            return True
        info["surface"]={}
        return surface_match(self.tree,visual.world_points(v,pose),info["surface"],
                             yaw=pose[2],directions=24)

    def extended_fix(self,p):
        result=self._register(p,local=False)
        if self.centers is None or result[1]["reason"] not in (
                "LOW_SCORE","HEIGHT_CONFLICT","MAP_CONFLICT","EXTENT"):
            return result
        # When the robot has changed position, the 9 m discs are offset.
        # Seek a pose using the central scan; check it against the full overlap.
        pose,info=self._register(p,local=True)
        info["full_scan"]=result[1]
        return pose,info

    def _register(self,p,*,local):
        search=p[np.linalg.norm(p[:,:2],axis=1)<NEAR_RADIUS] if local else p
        live=columns(search)
        v=voxels(p)*VOXEL
        near=np.linalg.norm(v[:,:2],axis=1)<=NEAR_RADIUS
        fitting=voxels(search)*VOXEL if local else v
        info=dict(columns=len(live),near=int(near.sum()),far=int((~near).sum()),
                  search_m=NEAR_RADIUS if local else EXT_RADIUS,**self.stats)
        if min(info["near"],info["far"],self.tree.n)<80:
            return None,dict(info,reason="INSUFFICIENT_COVERAGE")
        seeds=[]
        try:
            match60(self.fixed,live,info,diagnostic_poses=seeds,template_limit=180)
        except (np.linalg.LinAlgError,ValueError,cv2.error):
            return None,dict(info,reason="FIT_ERROR")
        if info["reason"] not in ("MATCH","AMBIGUOUS_POSE") or not seeds:
            return None,info
        tree=cKDTree(self.fixed)
        info.update(raw_reason=info["reason"],refined=[])
        def verify(pose,row):
            score=score60(tree,live,pose[2],pose[:2]/CELL)
            row.update(pose=pose.tolist(),score=score,near={})
            if score is None or score<MATCH_MIN_SCORE or seeds[0][0]-score>=MATCH_SCORE_GAP:
                return "MAP_CONFLICT"
            test=v
            if local:
                covered=self.covered(v,pose)
                # Keep ALL close returns. Preserve distant mismatches inside
                # the mapped area, even where the map contains no hits.
                keep=near|covered
                row.update(outside_reference=int((~keep).sum()),far_checked=int((~near&covered).sum()))
                if row["far_checked"]<80:
                    return "INSUFFICIENT_COVERAGE"
                test=v[keep]
            if not self.height_ok(test,pose,row) or not self.height_ok(v[near],pose,row["near"]):
                return "HEIGHT_CONFLICT"
            if not self.distinct_surface(test,pose,row):
                return "AMBIGUOUS_SHIFT"
            return None

        solutions=[]
        for s,tf in seeds:
            if s<MATCH_MIN_SCORE or seeds[0][0]-s>=MATCH_SCORE_GAP:
                break
            seed=tf*[CELL,CELL,1.]
            pose=self.refine_3d(fitting,seed)
            if pose is None:
                return None,dict(info,reason="INSUFFICIENT_PAIRS")
            row=dict(seed=seed.tolist())
            info["refined"].append(row)
            issue=verify(pose,row)
            if issue:
                return None,dict(info,reason=issue)
            solutions.append(pose)
        # Never choose between locations that still disagree after refinement.
        if not solutions or any(not visual.close(a,b) for a in solutions for b in solutions):
            return None,dict(info,reason="AMBIGUOUS_POSE")
        if not local:
            return solutions[0],dict(info,reason="MATCH")
        pose=solutions[0] if len(solutions)==1 else visual.consensus(solutions)
        info["verified"]={}
        issue=verify(pose,info["verified"])
        if issue:
            return None,dict(info,reason=issue)
        return pose,dict(info,reason="MATCH")

    def fused(self,vision,p):
        pose,info=vision
        hint=pose if info["reason"]=="MATCH" else None
        if hint is not None:
            vision=(pose,dict(info,pose=np.asarray(pose).tolist()))
        return combine(vision,self.locate(p,visual_pose=hint))

    def recheck_burst(self,results,scans):
        """Test one stationary visual pose directly against all three raw scans.

        ICP can slide along a wall. Do not propagate a single lucky visual
        match, replace a conflicting fix, or count an ambiguous scan as a fix.
        """
        if len(results)!=3 or len(scans)!=3 or not any(
                info["reason"]=="AMBIGUOUS" for _,info in results):
            return None,dict(reason="NOT_APPLICABLE")
        estimates=[]
        for _,info in results:
            v=info["visual"]
            if (info["reason"] not in ("MATCH","AMBIGUOUS")
                    or v["reason"] in ("AMBIGUOUS","DEPTH_CONFLICT")
                    or info["lidar"]["reason"] not in ("MATCH","AMBIGUOUS_POSE")):
                return None,dict(reason="CONFLICT_OR_MISSING_EVIDENCE")
            if v["reason"]=="MATCH" and v.get("pose") is not None:
                estimates.append(v["pose"])
        pose=visual.consensus(estimates)
        if pose is None:
            return None,dict(reason="NO_VISUAL_CONSENSUS")
        if not any(info.get("source")=="BOTH" for _,info in results):
            return None,dict(reason="NO_JOINT_FIX")
        if any(p is not None and not visual.close(p,pose) for p,_ in results):
            return None,dict(reason="CONFLICTING_FIX")
        checks=[]
        report=dict(visual_fixes=len(estimates),checks=checks)
        tree=cKDTree(self.fixed)
        for (_,info),p in zip(results,scans):
            live=columns(p)
            score=score60(tree,live,pose[2],pose[:2]/CELL) if len(live)>=36 else None
            check=dict(score=round(score,5) if score is not None else None,
                       best=info["lidar"]["score"])
            checks.append(check)
            if score is None or score<MATCH_MIN_SCORE or check["best"]-score>=MATCH_SCORE_GAP:
                return None,dict(report,reason="MAP_CONFLICT")
            if not self.height_ok(voxels(p)*VOXEL,pose,check):
                return None,dict(report,reason="HEIGHT_CONFLICT")
        return pose,dict(report,reason="VERIFIED")

    def locate(self,p,*,visual_pose=None):
        live=columns(p)
        info=dict(columns=len(live),**self.stats)
        if self.tree.n<80 or len(live)<36:
            return None,dict(info,reason="FEW_COLUMNS")
        options=[]
        try:
            tf=match60(self.fixed,live,info,diagnostic_poses=options)
        except (np.linalg.LinAlgError,ValueError,cv2.error):
            return None,dict(info,reason="FIT_ERROR")
        if tf is None:
            if info["reason"]=="AMBIGUOUS_POSE" and visual_pose is not None and options:
                return self.resolve(options,visual_pose,voxels(p)*VOXEL,info)
            return None,info
        pose=tf*[CELL,CELL,1.]
        points=voxels(p)*VOXEL
        if not self.height_ok(points,pose,info):
            return None,dict(info,reason="HEIGHT_CONFLICT")
        if visual_pose is None and info["single_view_hits"]:
            refined=self.refine_3d(points,pose)
            info["seed"]=pose.tolist()
            if refined is None or not visual.close(pose,refined):
                return None,dict(info,reason="ICP_CONFLICT")
            if not self.height_ok(points,refined,info):
                return None,dict(info,reason="HEIGHT_CONFLICT")
            if not self.distinct_surface(points,refined,info):
                return None,dict(info,reason="AMBIGUOUS_SHIFT")
            pose=refined
        return pose,info

    def resolve(self,options,vision,v,info):
        # Keep the global search independent. Only compare the contenders
        # that actually caused match60's ambiguity, in metres and radians.
        info.update(raw_reason=info["reason"],contenders=[])
        supported=[]
        for rank,(score,tf) in enumerate(options,1):
            if score<MATCH_MIN_SCORE or options[0][0]-score>=MATCH_SCORE_GAP:
                break
            pose=tf*[CELL,CELL,1.]
            row=dict(rank=rank,score=round(score,5),pose=pose.tolist(),
                     delta_m=round(math.dist(vision[:2],pose[:2]),4),
                     delta_deg=round(math.degrees(abs(wrap(vision[2]-pose[2]))),3),
                     agrees=visual.close(vision,pose))
            info["contenders"].append(row)
            if row["agrees"] and self.height_ok(v,pose,row):
                supported.append((pose,row))
        if not supported:
            if any(row["agrees"] for row in info["contenders"]):
                return None,dict(info,reason="HEIGHT_CONFLICT")
            return None,info
        # Different ICP seeds can converge to the same pose. A second
        # distinct solution inside the visual tolerance remains ambiguous.
        if any(not visual.close(a,b) for a,_ in supported for b,_ in supported):
            return None,info
        if not self.height_ok(v,vision,info):
            return None,dict(info,reason="HEIGHT_CONFLICT")
        pose,selected=supported[0]
        return pose,dict(info,reason="MATCH",selected_rank=selected["rank"],
                         selected_score=selected["score"],resolved_by="VISION")

    def height_ok(self,v,pose,info):
        d,nearest=self.tree.query(visual.world_points(v,pose))
        good=d<.15
        info["single_view_hits"]=int(np.count_nonzero(self.view_counts[nearest[good]]==1))
        bands=[]
        counts=[]
        for low in (0.,.8,1.6):
            band=(v[:,2]>low)&(v[:,2]<=low+.8)
            counts.append(int(band.sum()))
            bands.append(round(float(good[band].mean()),4) if counts[-1]>=30 else None)
        support=float(good.mean()) if len(good) else 0.
        if support<.65:
            reason="TOTAL_SUPPORT"
        elif sum(b is not None for b in bands)<2:
            reason="SPARSE_BANDS"
        elif sum(b is not None and b>=.60 for b in bands)<2:
            reason="BAND_SUPPORT"
        else:
            reason="OK"
        info.update(support=round(support,4),height_support=bands,
                    height_counts=counts,height_reason=reason)
        return reason=="OK"


def index_for(folder,meta,*,radius=NEAR_RADIUS):
    scans=training(folder,meta,radius=radius)
    centers=[f["pose"][:2] for f in meta["frames"]] if radius==EXT_RADIUS else None
    return Index([visual.world_points(scans[f["sample"]],f["pose"]) for f in meta["frames"]],
                 centers=centers)


def can_extend(results):
    # HEIGHT_CONFLICT on an unconfirmed 2D candidate rejects that hypothesis.
    # Never replace an actual fix or an inter-sensor disagreement.
    return len(results)==3 and all(
        pose is None and info["visual"]["reason"] in
        ("SMALL_PATCH","NO_MATCH","FEW_MATCHES","PNP_UNCERTAIN","NO_QUERY_DEPTH")
        and info["lidar"]["reason"] in ("AMBIGUOUS_POSE","HEIGHT_CONFLICT","LOW_SCORE","EXTENT","AMBIGUOUS_SHIFT","ICP_CONFLICT")
        for pose,info in results)


def extended_result(fixes):
    report=dict(radius_m=EXT_RADIUS,frames=[dict(info,pose=p.tolist() if p is not None else None)
                                          for p,info in fixes])
    poses=[p for p,_ in fixes if p is not None]
    pose=visual.consensus(poses) if len(poses)==len(fixes)==3 else None
    return pose,dict(report,reason="VERIFIED" if pose is not None else "NO_CONSENSUS")


def combine(vision,lidar):
    a,va=vision
    b,lb=lidar
    info=dict(visual=va,lidar=lb)
    if va["reason"]=="AMBIGUOUS" or lb["reason"]=="AMBIGUOUS_POSE":
        return None,dict(info,reason="AMBIGUOUS")
    if lb["reason"]=="HEIGHT_CONFLICT" or (a is not None and b is not None and not visual.close(a,b)):
        return None,dict(info,reason="SENSOR_CONFLICT")
    if a is None and b is None:
        return None,dict(info,reason="NO_MATCH")
    if a is not None:
        return a,dict(info,reason="MATCH",source="BOTH" if b is not None else "VISION")
    return b,dict(info,reason="MATCH",source="LIDAR")


def comparison(result,odom):
    pose,info=result
    if pose is None:
        return dict(info,pose=None,consistent=False)
    return dict(info,pose=pose.tolist(),consistent=visual.close(pose,odom),
                delta_m=round(math.dist(pose[:2],odom[:2]),4),
                delta_deg=round(math.degrees(abs(wrap(pose[2]-odom[2]))),3))


def check(folder):
    refs=visual.load(folder)
    meta=json.loads((folder/"survey.json").read_text())
    scans=training(folder,meta)
    frames=meta["frames"]
    # Leave each training scan out in turn. Use original odometry throughout:
    # even a loop closure involving the held-out scan must not influence its map.
    original={f["sample"]:visual.world_points(scans[f["sample"]],f["odom"]) for f in frames}
    cases=[]
    for f in frames:
        i=f["sample"]
        baseline=Index([p for k,p in original.items() if k!=i])
        result=baseline.locate(scans[i])
        cases.append(dict(sample=i,**comparison(result,f["odom"])))
    idx=Index([visual.world_points(scans[f["sample"]],f["pose"]) for f in frames])
    path=sorted(folder.glob("sample_*.npz"))[-1]
    poses,query=visual.read_sample(path)
    with np.load(path,allow_pickle=False) as data:
        result=idx.fused(visual.localize(refs,query),cloud(data["raw"]))
    holdout=comparison(result,poses[-1][0])
    hits=[r for r in cases if r["pose"] is not None]
    metrics=dict(revision=meta["revision"],candidate_only=True,reference="odometry",
                 holdout=holdout,leave_one_out=cases,accepted=len(hits),
                 consistent=sum(r["consistent"] for r in hits))
    # Keep leave-one-out strictly LiDAR-only. Moving references share
    # optimized poses with training frames and must not enter that test.
    if "places91" in meta:
        from as2_agent.localization import place91
        from as2_agent.localization import vision89
        bank=place91.load(folder,meta)
        with np.load(path,allow_pickle=False) as data:
            query91=vision89.features(data)
        candidate,diag=bank.query([query91])
        merged=place91.combine(result[0],[result],candidate,diag)
        metrics["holdout_lidar_visual_baseline"]=holdout
        metrics["holdout"]=comparison((merged,dict(places91=diag,reason="MATCH" if merged is not None
                                                 else "UNRESOLVED")),poses[-1][0])
        # Deliberately remove the nearest view for a sensitivity check.
        # This known pose is never fed to the actual retrieval or registration.
        keep=np.linalg.norm(bank.poses[:,:2]-poses[-1][0][:2],axis=1)>=.5
        other=bank.subset(keep)
        metrics["without_nearby_50cm"]=comparison(other.query([query91]),poses[-1][0])
        print("行走库参考视角",len(bank.seq),"排除半米内参考后",metrics["without_nearby_50cm"]["reason"])
        rows=bank.check_static()
        metrics["cross_view91"]=dict(reference="fixed_optimized_trajectory",cases=rows,
            accepted=sum(r["pose"] is not None for r in rows),consistent=sum(r["consistent"] for r in rows))
        print("逐一移除静止视角后，与固定优化轨迹一致",metrics["cross_view91"]["consistent"],"/",len(rows),
              "未确认或不一致的帧号",[r["seq"] for r in rows if not r["consistent"]])
    out=folder/"lidar-check.json"
    with tempfile.NamedTemporaryFile(mode="w",delete=False,dir=folder) as tmp:
        json.dump(metrics,tmp,indent=2,allow_nan=False)
    Path(tmp.name).replace(out)
    print("参考帧逐一排除后，雷达确认",len(hits),"/",len(cases),"与里程计一致",metrics["consistent"])
    print("最后一帧独立核验",{k:v for k,v in metrics["holdout"].items() if k!="places91"})
    print("离线对照结果",out)
    return metrics
