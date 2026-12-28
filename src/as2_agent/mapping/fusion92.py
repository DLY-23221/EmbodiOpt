"""Offline anchor transfer and query verification for a read-only survey atlas."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import uuid

import cv2
import numpy as np
from scipy.spatial import cKDTree

from as2_agent.localization import lidar86 as lidar
from as2_agent.localization import map86 as m
from as2_agent.localization import place91 as places
from as2_agent.localization import vision89 as vision


def masks(boxes,digest,labels):
    """Release only reviewed equipment, never infer equipment from lack of motion."""
    keep={tuple(item["box"]) for item in labels.get(digest,[])
          if item["kind"] in ("humanoid_robot","static_equipment")}
    return np.array([box for box in boxes if tuple(box) not in keep],dtype=np.int32).reshape(-1,4)


def visual_rank(views,query,count=8):
    """Independent appearance retrieval. Votes are proposals, never pose evidence."""
    if len(query["desc"])<8:
        return []
    votes=[]
    bf=cv2.BFMatcher()
    for i,ref in enumerate(views):
        if len(ref["desc"])<8:
            continue
        pairs=bf.knnMatch(query["desc"],ref["desc"],k=2)
        n=len({a.trainIdx for a,b in pairs if a.distance<.80*b.distance})
        if n>=8:
            votes.append((i,n))
    return sorted(votes,key=lambda pair:-pair[1])[:count]


def anchor_pose(transforms,pose):
    if not transforms:
        return None
    predicted=[m.compose(tf,pose) for tf in transforms]
    return predicted[0] if len(predicted)==1 else m.consensus(predicted)


def supported(overlaps,inliers,count,bands=2):
    """Allow smaller translation margins only with distributed visual and 3D evidence."""
    if count!=3 or bands<2 or len(overlaps)!=2 or inliers<10:
        return False
    for row in overlaps:
        coverage=row["visible"]/max(row["total"],1)
        threshold=.70+.10*(1-coverage)
        margin=.035 if inliers>=16 and row["support"]>=.82 else .07
        if (row["visible"]<250 or coverage<.35 or row["support"]<threshold
                or row["margin"]<margin):
            return False
    return True


def reference(folder,meta,labels):
    views=[]
    notes=[]
    for item in meta["frames"]:
        k=item["sample"]
        f=folder/f"sample_{k:04d}.npz"
        key=hashlib.sha256(f.read_bytes()).hexdigest()
        if key!=item["sample_digest"]:
            raise ValueError("参考照片和雷达文件已变化")
        with np.load(f,allow_pickle=False) as sample:
            boxes=sample["excluded"]
            filtered=masks(boxes,key,labels)
            view=vision.features(dict(raw=sample["raw"],jpeg=sample["jpeg"],excluded=filtered))
            views.append(view)
            if len(filtered)!=len(boxes):
                notes.append(dict(sample=k,restored=len(boxes)-len(filtered),masked=len(filtered),
                                  voxels=len(view["cloud"]),digest=key))
    return places.Places(views,np.asarray([f["pose"] for f in meta["frames"]]),
                         np.array([f["sample"] for f in meta["frames"]]),np.zeros(len(views),bool)),notes


def links(base,donor):
    """Find reciprocal camera constraints before considering a transfer of coordinates."""
    anchors=[]
    for i,x in enumerate(base.views):
        for j,votes in visual_rank(donor.views,x):
            info=dict(reason="FEW_MATCHES")
            r=vision.match(x,donor.views[j],info)
            if r is None or info.get("method")!="PNP":
                continue
            tf=m.compose(m.compose(base.poses[i],r),m.relative(np.zeros(3),donor.poses[j]))
            info["reason"]="VERIFIED"
            anchors.append(dict(base=int(base.seq[i]),donor=int(donor.seq[j]),
                                tf=tf.tolist(),origin=donor.poses[j].tolist(),votes=votes,**info))
    return anchors


def coarse_fit(tree,source,seed):
    """Trimmed point-to-point ICP on XYZ, constraining motion to the floor."""
    tf=np.array(seed,float)
    for cutoff in (.55,.35,.22,.15):
        for _ in range(12):
            d,ids=tree.query(m.world_points(source,tf),distance_upper_bound=cutoff)
            ok=np.isfinite(d)
            if ok.sum()<80:
                return None
            a,b=source[ok,:2],tree.data[ids[ok],:2]
            u,v=a.mean(0),b.mean(0)
            cross=(a-u).T@(b-v)
            yaw=math.atan2(cross[0,1]-cross[1,0],np.trace(cross))
            nxt=np.r_[v-m.rot(yaw)@u,yaw]
            if np.linalg.norm(nxt-tf)<1e-5:
                tf=nxt
                break
            tf=nxt
    return tf


def window_fit(tree,scans,poses,seed):
    """Two disjoint pairs must agree at both ends and explain held-out scans."""
    if (len(scans)!=4 or min(map(len,scans))<250 or
            math.dist(poses[0,:2],poses[-1,:2])<.6 or
            np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).max()>1.2):
        return None
    fits=[]
    for parity in (0,1):
        patch=np.vstack(scans[parity::2])
        tf=coarse_fit(tree,patch[::3],seed)
        if tf is None:
            return None
        for other in scans[1-parity::2]:
            d=tree.query(m.world_points(other,tf),distance_upper_bound=.15)[0]
            if np.mean(d<.15)<.65:
                return None
        fits.append(tf)
    for p in poses:
        a,b=[m.compose(t,p) for t in fits]
        if math.dist(a[:2],b[:2])>.10 or abs(m.wrap(a[2]-b[2]))>.04:
            return None
    center=poses[1]
    pose=m.consensus([m.compose(t,center) for t in fits])
    tf=m.compose(pose,m.relative(np.zeros(3),center))
    pts=m.world_points(np.vstack(scans)[::2],tf)
    dist,idx=tree.query(pts,distance_upper_bound=.15)
    ok=dist<.15
    score=float(ok.mean())
    if (score<.75 or len(np.unique(idx[ok]))<.25*len(pts)
            or np.ptp(np.percentile(pts[ok,2],[5,95]))<.4):
        return None
    alternatives=[np.mean(tree.query(pts+[.25*math.cos(t),.25*math.sin(t),0],
                        distance_upper_bound=.15)[0]<.15) for t in np.arange(8)*math.pi/4]
    margin=score-max(alternatives)
    if margin<.07:
        return None
    return tf,round(score,4),round(float(margin),4)


def recover_windows(tree,clouds,donor,anchors,rows):
    """Local transfers do not change the global anchor or its valid extent."""
    candidates={}
    for i in range(len(rows)-3):
        sub=rows[i:i+4]
        if any(r["reason"]=="ACCEPTED" or r.get("anchor_m",0)<2 for r in sub):
            continue
        poses=donor.poses[i:i+4]
        origin=poses[1]
        prior=anchor_pose([a["tf"] for a in anchors],origin)
        if prior is None:
            continue
        seed=m.compose(prior,m.relative(np.zeros(3),origin))
        result=window_fit(tree,clouds[i:i+4],poses,seed)
        if result is None:
            continue
        tf,score,margin=result
        projected=[m.compose(tf,x) for x in poses]
        def bounded(p,x,row):
            predicted=m.compose(seed,x)
            return (math.dist(p[:2],predicted[:2])<=min(.85,.15+.10*row["anchor_m"])
                    and abs(m.wrap(p[2]-predicted[2]))<.12)
        if not all(bounded(p,x,r) for p,x,r in zip(projected,poses,sub)):
            continue
        for k,p in enumerate(projected,i):
            candidates.setdefault(k,[]).append((p,dict(window=[r["seq"] for r in sub],
                                                          support=score,margin=margin)))
    for i,choices in candidates.items():
        p=choices[0][0] if len(choices)==1 else m.consensus([x for x,_ in choices])
        if p is None:
            rows[i]["reason"]="WINDOW_CONFLICT"
        else:
            rows[i].update(reason="ACCEPTED",local=True,pose=p.tolist(),
                           windows=[note for _,note in choices])


def transfer(base,donor,anchors):
    """Require independent map support near each proposed transfer.

    A single reciprocal image anchor has local extent. Longer transfers need
    non-sliding geometry and consistent alignment on two subsets of the scans.
    """
    scans=[m.world_points(v["cloud"],p) for p,v in zip(base.poses,base.views)]
    tree=cKDTree(lidar.voxels(np.vstack(scans))*lidar.VOXEL)
    add=[m.world_points(v["cloud"],p) for p,v in zip(donor.poses,donor.views)]
    reports=[]
    for j,x in enumerate(donor.poses):
        row=dict(seq=int(donor.seq[j]),reason="UNSUPPORTED")
        reports.append(row)
        prior=anchor_pose([a["tf"] for a in anchors],x)
        if prior is None:
            row.update(reason="ANCHOR_CONFLICT")
            continue
        span=min(math.dist(x[:2],a["origin"][:2]) for a in anchors)
        row["anchor_m"]=round(span,3)
        ids=[i for i in range(max(0,j-4),min(len(add),j+5)) if math.dist(x[:2],donor.poses[i,:2])<1.6]
        if len(ids)<3 or np.ptp(donor.poses[ids,:2],axis=0).max()<.3:
            continue
        patch=lidar.voxels(np.vstack([add[i] for i in ids]))*lidar.VOXEL
        patch=patch[np.linalg.norm(patch[:,:2]-x[:2],axis=1)<4.]
        if len(patch)<600:
            continue
        body=m.world_points(patch,m.relative(np.zeros(3),x))
        # Split by capture, avoiding duplicated points of a single viewpoint.
        fits=[]
        for group in (ids[::2],ids[1::2]):
            pts=np.vstack([add[i] for i in group])
            pts=pts[np.linalg.norm(pts[:,:2]-x[:2],axis=1)<4.]
            if len(pts)<200:
                break
            fit=lidar.refine_scan(tree,m.world_points(pts[::max(1,len(pts)//1200)],
                                                    m.relative(np.zeros(3),x)),prior)
            if fit is not None:
                fits.append(fit)
        fit=m.consensus(fits)
        if fit is None or not m.close(prior,fit):
            row.update(reason="LOCAL_DRIFT")
            continue
        aligned=m.world_points(body,fit)
        dist=tree.query(aligned)[0]
        score=float(np.mean(dist<.15))
        bands=np.clip((aligned[:,2]/.8).astype(int),0,2)
        height=sum(np.count_nonzero((bands==k)&(dist<.15))>=60 for k in range(3))
        row.update(support=round(score,4),bands=height)
        if height<2 or score<.60:
            continue
        if span>2.0:
            alt=max(np.mean(tree.query(aligned+[.25*math.cos(t),.25*math.sin(t),0],
                                       distance_upper_bound=.15)[0]<.15) for t in np.arange(8)*math.pi/4)
            row.update(margin=round(score-alt,4))
            if score<.75 or score-alt<.06:
                row["reason"]="AMBIGUOUS_SHIFT"
                continue
        # Use a common rigid transform, never warp the donor map to force a fit.
        row.update(reason="ACCEPTED",pose=prior.tolist())
    recover_windows(tree,add,donor,anchors,reports)
    return reports


def read_atlas(root):
    info=json.loads((root/"atlas.json").read_text())
    if not info.get("candidate_only") or m.digest(m.unpack(root/"current.npz"))!=info["revision"]:
        raise ValueError("候选地图身份校验失败")
    folder=root/"reference"
    m.load(folder)
    return info,json.loads((folder/"survey.json").read_text())


def build(base,donor,labels,dest=None):
    from as2_agent.mapping import survey87
    base,donor=base.resolve(),donor.resolve()
    if base==donor:
        raise ValueError("需要两次不同采集")
    atlas,meta=read_atlas(base)
    extra,other=read_atlas(donor)
    if atlas["source"]==extra["source"] or "fusion92" in meta or "fusion92" in other:
        raise ValueError("请使用不同来源的原始候选地图")
    second=places.load(donor/"reference",other)
    if second is None:
        raise ValueError("补充地图缺少行走参考库")
    first,review=reference(base/"reference",meta,json.loads(labels.read_text()) if labels else {})
    anchors=links(first,second)
    if not anchors:
        raise ValueError("跨图双向视觉和三维复核未通过，保留原图")
    rows=transfer(first,second,anchors)
    accepted=[i for i,r in enumerate(rows) if r["reason"]=="ACCEPTED"]
    if not accepted:
        raise ValueError("没有通过局部配准的补充视角")
    archive=places.Archive()
    path=[]
    for b,indices in ((first,range(len(first.seq))),(second,accepted)):
        for i in indices:
            archive.add(len(path),b.views[i],bool(b.moving[i]))
            # Negative keys reserve a namespace for base sample numbers.
            seq=-1-int(b.seq[i]) if b is first else int(b.seq[i])
            pose=b.poses[i] if b is first else rows[i]["pose"]
            path.append([seq,0,*pose])
    report=dict(candidate_only=True,base=base.name,donor=donor.name,base_revision=atlas["revision"],
                donor_hash=hashlib.sha256((donor/"reference/survey.json").read_bytes()).hexdigest(),
                donor_revision=extra["revision"],labels=review,anchors=anchors,transfer=rows,
                accepted=len(accepted),base_views=len(first.views))
    dest=dest or m.HOME/("atlas_"+uuid.uuid4().hex)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root=Path(tmp)/"fusion"
        shutil.copytree(base,root,ignore=shutil.ignore_patterns("query_*","lidar-check.json","checks92"))
        root.chmod(0o700)
        ref=root/"reference"
        meta["places91"]=archive.save(ref,np.asarray(path),meta["revision"])
        survey87.store(root/"fusion92.json",report)
        meta["fusion92"]=dict(base_revision=atlas["revision"],donor_revision=extra["revision"],
            sha256=hashlib.sha256((root/"fusion92.json").read_bytes()).hexdigest())
        meta["base_holdout"]=meta.pop("holdout",None)
        meta["holdout"]=dict(reason="NOT_RETESTED",consistent=False)
        survey87.store(ref/"survey.json",meta)
        atlas["reference"].update(places91=meta["places91"],last="NOT_RETESTED",consistent=False)
        atlas["fusion92"]=meta["fusion92"]
        survey87.store(root/"atlas.json",atlas)
        page=root/"index.html"
        banner=(f'<p>融合定位候选图 · 保留主图 {len(first.views)} 个参考视角，'
                f'另接入 {len(accepted)} 个补充视角。底图和通行标记沿用原图。'
                '<a href="fusion92.json">查看跨图复核记录</a></p>')
        page.write_text(page.read_text().replace('<main>',banner+'<main>',1))
        places.load(ref,meta)
        root.rename(dest)
    print("主图",atlas["area_m2"],"平方米。原视角",len(first.views),"接入",len(accepted),"/",len(rows))
    print("融合候选图",dest,"未修改公共地图。")
    return dest


def depth_pairs(a,b):
    def pairs(x,y):
        return {i.queryIdx:i.trainIdx for i,j in cv2.BFMatcher().knnMatch(x,y,k=2)
                if i.distance<.83*j.distance}
    forward=pairs(b["desc"],a["desc"])
    reverse=pairs(a["desc"],b["desc"])
    return np.array([(i,j) for i,j in forward.items() if reverse.get(j)==i],
                    dtype=int).reshape(-1,2).T


def joint(ref,live,info,count):
    """Use 3D correspondences to seed scan alignment, then independently
    check spread, height, reciprocal visibility and displacement ambiguity.
    """
    if count!=3 or min(len(ref["desc"]),len(live["desc"]))<12:
        return None
    x,y=depth_pairs(ref,live)
    if len(x)<12:
        return None
    src,dst=live["xyz"][x],ref["xyz"][y]
    a,_=cv2.estimateAffinePartial2D(src[:,:2].copy(),dst[:,:2].copy(),ransacReprojThreshold=.12)
    if a is None or abs(np.linalg.norm(a[:,0])-1)>.12:
        return None
    seed=np.r_[a[:,2],math.atan2(a[1,0],a[0,0])]
    info.update(pairs=len(x),seed=seed.tolist())
    pose=lidar.refine_scan(cKDTree(ref["cloud"]),live["cloud"],seed)
    if pose is None or math.dist(seed[:2],pose[:2])>.40 or abs(m.wrap(seed[2]-pose[2]))>.10:
        return None
    residual=np.linalg.norm(m.world_points(src,pose)-dst,axis=1)
    valid=residual<.15
    n=int(valid.sum())
    if n<max(10,.35*len(x)) or np.linalg.norm(np.ptp(dst[valid],axis=0))<.65:
        return None
    if len(np.unique(np.rint(dst[valid]/.08),axis=0))<8:
        return None
    inverse=m.relative(np.zeros(3),pose)
    for target,source,tf in ((ref,live,pose),(live,ref,inverse)):
        vision.overlap(target["cloud"],source["cloud"],tf,target["excluded"],info)
    aligned=m.world_points(live["cloud"],pose)
    d=cKDTree(ref["cloud"]).query(aligned,distance_upper_bound=.15)[0]
    # Low equipment rarely spans two 80 cm wall bands. Require robust
    # vertical extent as well as separate populated slices in the overlap.
    z=aligned[d<.15,2]
    heights=0
    if len(z)>=80 and np.ptp(np.percentile(z,[5,95]))>=.35:
        heights=int(np.sum(np.histogram(z,bins=np.linspace(0,2.4,7))[0]>=40))
    info.update(inliers=n,bands=heights,relative=pose.tolist())
    if supported(info.get("overlap",[]),n,count,heights):
        return pose
    return None


def repeatable(fixes,count,poses,info):
    """Resolve isolated outliers in a stationary burst, never choose between
    two repeatable alternatives. Keep the strict path for clean consensus.
    """
    strict=places.agree(fixes,count,poses,info)
    if count!=3 or strict[1]["reason"]!="AMBIGUOUS_POSE":
        return strict
    stable=[]
    isolated=[]
    for hit in fixes:
        frame,ref,_,pose=hit
        if any(j!=frame and k==ref and m.close(pose,q) for j,k,_,q in fixes):
            stable.append(hit)
        else:
            isolated.append(hit)
    candidate,review=places.agree(stable,count,poses,info)
    if candidate is None:
        return strict
    # Separate reference images can also corroborate an alternative.
    # Do not count repeated matches within a single live frame as votes.
    rivals=[h for h in isolated if not m.close(candidate,h[3])]
    if any(j!=k and m.close(p,q) for j,_,_,p in rivals for k,_,_,q in rivals):
        return strict
    review.update(isolated_count=len(isolated),isolated_conflicts=len(rivals),
                  stable_count=len(stable),raw_reason="AMBIGUOUS_POSE")
    return candidate,review


def wide_agreement(fixes,poses,info):
    """Long-baseline geometry must be reproduced from two reference locations."""
    complete={i for _,i,_,_ in fixes if {j for j,k,_,_ in fixes if k==i}=={0,1,2}}
    if not any(math.dist(poses[i,:2],poses[k,:2])>=.30 for i in complete for k in complete):
        return None,dict(info,reason="WIDE_UNCONFIRMED")
    return places.agree(fixes,3,poses,info)


def wide_visible(points,excluded):
    from depth43 import ROT,TL
    keep=(points[:,0]>.58)&(np.linalg.norm(points[:,:2],axis=1)<lidar.EXT_RADIUS)
    if len(excluded):
        ids,_,uv,alt=m.project_pair((points-TL)@ROT["CAD_Z90"])
        for x,y,u,z in excluded:
            for a,b in (uv.T,alt.T):
                keep[ids[(a>=x-32)&(a<=u+32)&(b>=y-32)&(b<=z+32)]]=False
    return keep


def wide_fit(ref,live,tree,info,*,proposal=False):
    """Appearance proposes an initial transform. Verify the aligned scan
    within the actual 9 m reference frustum including distinct height bands.
    """
    if min(len(ref["desc"]),len(live["desc"]))<10:
        return None
    x,y=depth_pairs(ref,live)
    info["pairs"]=len(x)
    if len(x)<10:
        return None
    return fit_pairs(ref,live,tree,info,ref["xyz"][y],live["xyz"][x],proposal=proposal)


def fit_pairs(ref,live,tree,info,dst,src,*,learned=False,proposal=False):
    if len(src)<10:
        return None
    a,inliers=cv2.estimateAffinePartial2D(src[:,:2].copy(),dst[:,:2].copy(),
                                         ransacReprojThreshold=.12)
    if a is None or inliers.sum()<4 or abs(np.linalg.norm(a[:,0])-1)>.15:
        return None
    seed=np.r_[a[:,2],math.atan2(a[1,0],a[0,0])]
    points=live["cloud"]
    tf=coarse_fit(tree,points,seed)
    if tf is None or math.dist(tf[:2],seed[:2])>.6 or abs(m.wrap(tf[2]-seed[2]))>.10:
        return None
    if learned:
        residual=np.linalg.norm(m.world_points(src,tf)-dst,axis=1)
        good=residual<.15
        info.update(inliers=int(good.sum()))
        if (good.sum()<max(10,.35*len(src)) or np.linalg.norm(np.ptp(dst[good],axis=0))<.65
                or len(np.unique(np.rint(dst[good]/.08),axis=0))<8):
            return None
    if proposal:
        info["proposal"]=tf.tolist()
    return verify_wide(ref,points,tree,tf,info)


def verify_wide(ref,points,tree,tf,info):
    projected=m.world_points(points,tf)
    visible=wide_visible(projected,ref["excluded"])
    pts=projected[visible]
    if len(pts)<max(400,.65*len(projected)):
        return None
    return tf if lidar.surface_match(tree,pts,info) else None


def wide_burst(bank,frames,folder,meta,indices,info):
    fixes=[]
    records=info["wide_checks"]=[]
    samples={item["sample"]:item for item in meta["frames"]}
    for i in sorted(indices):
        # Only the original base samples have full raw scans on this atlas.
        sample=-1-int(bank.seq[i])
        if sample not in samples:
            continue
        ref=bank.views[i]
        path=folder/f"sample_{sample:04d}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=samples[sample]["sample_digest"]:
            raise ValueError("扩展配准参考帧与主图不符")
        with np.load(path,allow_pickle=False) as data:
            points=lidar.voxels(lidar.cloud(data["raw"],radius=lidar.EXT_RADIUS))*lidar.VOXEL
        tree=cKDTree(points[wide_visible(points,ref["excluded"])])
        if tree.n<400:
            continue
        for j,frame in enumerate(frames):
            row=dict(frame=j,base_sample=sample)
            records.append(row)
            tf=wide_fit(ref,frame,tree,row)
            if tf is not None:
                world=m.compose(bank.poses[i],tf)
                row.update(pose=world.tolist())
                fixes.append((j,i,"WIDE_ICP",world))
    candidate,report=wide_agreement(fixes,bank.poses,info)
    if candidate is not None:
        report["method"]="WIDE_ICP"
    return candidate,report


def burst(bank,frames,*,folder=None,meta=None):
    """Union of image and range candidates, independent of ranking order."""
    ranks=[places.retrieve(bank.descriptors,places.context(f["cloud"])) for f in frames]
    images=[visual_rank(bank.views,f) for f in frames]
    visual={i for rank in images for i,_ in rank}
    laser={i for rank in ranks for i,_,_ in rank}
    def names(indices):
        return [int(bank.seq[i]) for i in sorted(indices)]
    info=dict(retrieved=names(visual|laser),image=names(visual),scan=names(laser),checks=[])
    fixes=[]
    for i in sorted(visual|laser):
        ref=bank.views[i]
        for j,f in enumerate(frames):
            row=dict(frame=j,seq=int(bank.seq[i]),reason="FEW_MATCHES")
            pose=vision.match(ref,f,row)
            if pose is None and i in visual:
                row["joint"]={}
                pose=joint(ref,f,row["joint"],len(frames))
                if pose is not None:
                    row["method"]="RGB_ICP"
            if pose is None and row["reason"] in ("FEW_MATCHES","INSUFFICIENT_3D"):
                yaw=next((yaw for idx,_,yaw in ranks[j] if idx==i),None)
                if yaw is not None:
                    pose=places.geometric(ref,f,yaw,row)
                    if pose is not None:
                        row["method"]="ICP"
            if pose is not None:
                world=m.compose(bank.poses[i],pose)
                row.update(reason="VERIFIED",pose=world.tolist())
                fixes.append((j,i,row["method"],world))
            info["checks"].append(row)
    if not fixes and len(frames)==3 and folder is not None and meta is not None:
        return wide_burst(bank,frames,folder,meta,visual,info)
    return repeatable(fixes,len(frames),bank.poses,info)


def verify_manifest(folder,meta):
    data=(folder.parent/"fusion92.json").read_bytes()
    note=meta["fusion92"]
    if hashlib.sha256(data).hexdigest()!=note["sha256"]:
        raise ValueError("融合清单已变化")
    report=json.loads(data)
    if (report["base_revision"]!=note["base_revision"] or
            m.digest(m.unpack(folder.parent/"current.npz"))!=note["base_revision"] or
            report["donor_revision"]!=note["donor_revision"]):
        raise ValueError("融合清单与主图或补充地图版本不一致")
    return report


def local_transfer(pose,report):
    """Project only inside the support of locally verified donor views."""
    if pose is None:
        return None
    anchors=report["anchors"]
    proposed=anchor_pose([a["tf"] for a in anchors],pose)
    if proposed is None:
        return None
    near=[v["pose"] for v in report["transfer"] if v["reason"]=="ACCEPTED"
          and not v.get("local") and math.dist(v["pose"][:2],proposed[:2])<.90]
    if any(math.dist(a[:2],b[:2])>.25 for a in near for b in near):
        return proposed
    return None


def combine(prior,results,proposed,review,secondary):
    """Height failure of an unconfirmed 2D seed rejects that seed only.
    Preserve actual cross-sensor conflicts and competing resolved poses.
    """
    accepted=[p for p in (prior,proposed,secondary) if p is not None]
    if review["reason"]=="AMBIGUOUS_POSE":
        return None,"AMBIGUOUS_POSE"
    for pose,row in results:
        visual=row["visual"]
        if (visual["reason"] in ("AMBIGUOUS","DEPTH_CONFLICT") or
            (row["reason"]=="SENSOR_CONFLICT" and
             (visual["reason"]=="MATCH" or row["lidar"]["reason"]!="HEIGHT_CONFLICT"))):
            return None,"SENSOR_CONFLICT"
        for v in (pose,visual.get("pose")):
            if v is not None and any(not m.close(v,p) for p in accepted):
                return None,"POSE_CONFLICT"
    if not accepted:
        return None,"NO_CONSENSUS"
    if any(not m.close(a,b) for a in accepted for b in accepted):
        return None,"POSE_CONFLICT"
    return accepted[0],"MATCH"


def evidence(pose,review,extended,secondary):
    """Expose repeatable rejected alternatives without counting them as accepted poses."""
    detail=dict(kind="UNRESOLVED",rejected_delta_m=None)
    if pose is None:
        return detail
    if secondary is not None:
        detail["kind"]="LOCAL_TRANSFER"
    elif review.get("viewpoints"):
        detail["kind"]="MULTI_REFERENCE" if review["viewpoints"]>1 else "SINGLE_REFERENCE"
    else:
        detail["kind"]="PRIMARY"
    rejected=[]
    for frame in (extended or {}).get("frames",[]):
        if frame["reason"]=="HEIGHT_CONFLICT" and frame.get("refined"):
            p=frame["refined"][0].get("pose")
            if p is not None:
                rejected.append(p)
    if len(rejected)==3:
        alt=m.consensus(rejected)
        if alt is not None:
            detail["rejected_delta_m"]=round(math.dist(pose[:2],alt[:2]),3)
    return detail
