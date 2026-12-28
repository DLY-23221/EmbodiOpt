"""Offline RGB-LiDAR constraints for the dense planar survey graph."""
import math
import cv2
import numpy as np
from scipy.spatial import cKDTree
from as2_agent.localization import map86 as m
from as2_agent.mapping import survey87


def features(data):
    image=(cv2.cvtColor(data["image"],cv2.COLOR_BGR2GRAY) if "image" in data
           else cv2.imdecode(data["jpeg"],cv2.IMREAD_GRAYSCALE))
    if image is None or image.shape!=(1080,1920):
        raise ValueError("关键帧尺寸错误")
    mask=np.zeros_like(image)
    mask[165:915,490:1450]=255
    for x,y,u,v in data["excluded"]:
        cv2.rectangle(mask,(int(x)-32,int(y)-32),(int(u)+32,int(v)+32),0,-1)
    key,desc=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.018).detectAndCompute(image,mask)
    uv=np.array([k.pt for k in key],float).reshape(-1,2)
    ids,xyz=m.attach(uv,data["raw"])
    d=desc[ids] if desc is not None else np.empty((0,128),np.float32)
    frame=dict(uv=uv[ids],xyz=xyz,desc=np.sqrt(d/(1e-7+d.sum(1)[:,None])),
               excluded=np.asarray(data["excluded"],np.int32).reshape(-1,4))
    survey87.scan(frame,data["raw"],data["excluded"])
    return frame


def rigid(src,dst):
    """RANSAC seed only. Fit a rigid motion with metric depth on both sides."""
    if len(src)<12:
        return None
    fit,_=cv2.estimateAffinePartial2D(src[:,:2].copy(),dst[:,:2].copy(),ransacReprojThreshold=.07)
    if fit is None:
        return None
    pose=np.r_[fit[:,2],math.atan2(fit[1,0],fit[0,0])]
    for _ in range(3):
        dist=np.linalg.norm(m.world_points(src,pose)-dst,axis=1)
        keep=dist<.09
        if keep.sum()<max(12,.55*len(src)):
            return None
        a,b=src[keep,:2],dst[keep,:2]
        u,v=a.mean(0),b.mean(0)
        cross=(a-u).T@(b-v)
        yaw=math.atan2(cross[0,1]-cross[1,0],np.trace(cross))
        pose=np.r_[v-m.rot(yaw)@u,yaw]
    if np.median(dist[keep])>.05 or any(
            len(np.unique(np.rint(p[keep]/.08),axis=0))<10 or
            np.linalg.norm(np.ptp(p[keep,:2],axis=0))<.65 for p in (src,dst)):
        return None
    return pose,keep


def visible_mask(points,excluded):
    """Mirror survey87.scan's actual field of view, including both person masks."""
    good=(points[:,0]>.58)&(np.linalg.norm(points[:,:2],axis=1)<6.)
    if not len(excluded):
        return good
    from depth43 import ROT,TL
    idx,_,uv,alt=m.project_pair((points-TL)@ROT["CAD_Z90"])
    keep=good[idx]&((uv>=0)&(uv<[1920,1080])).all(axis=1)
    for x,y,u,z in excluded:
        for ax,ay in (uv.T,alt.T):
            keep&=~((ax>=x-32)&(ax<=u+32)&(ay>=y-32)&(ay<=z+32))
    good[:]=False
    good[idx]=keep
    return good


def overlap(a,b,pose,excluded=(),diag=None):
    """Independent support across the scan, including outside the feature patch."""
    if min(len(a),len(b))<300:
        return False
    source=b[::max(1,len(b)//3000)]
    projected=m.world_points(source,pose)
    points=projected[visible_mask(projected,excluded)]
    if len(points)<max(200,.35*len(source)):
        return False
    tree=cKDTree(a)
    def support(delta):
        return np.mean(tree.query(points+delta,distance_upper_bound=.12)[0]<.12)
    score=support(0.)
    margin=score-max(support(d) for d in
        ([.25,0,0],[-.25,0,0],[0,.25,0],[0,-.25,0]))
    if diag is not None:
        diag.setdefault("overlap",[]).append(dict(visible=len(points),total=len(source),
            support=round(float(score),4),margin=round(float(margin),4)))
    return score>=.45 and margin>.04


def match(a,b,diag):
    if min(len(a["desc"]),len(b["desc"]))<20:
        return None
    def pairs(x,y):
        return {i.queryIdx:i.trainIdx for i,j in cv2.BFMatcher().knnMatch(x,y,k=2)
                if i.distance<.78*j.distance}
    fwd,rev=pairs(b["desc"],a["desc"]),pairs(a["desc"],b["desc"])
    hits=[(x,y) for x,y in fwd.items() if rev.get(y)==x]
    diag["matches"]=len(hits)
    if len(hits)<12:
        return None
    x,y=np.array(hits).T
    src,dst=b["xyz"][x],a["xyz"][y]
    p,r=m.solve(dst,b["uv"][x],src)
    q,s=m.solve(src,a["uv"][y],dst)
    diag.update(pnp=[r["reason"],s["reason"]])
    if p is not None and q is not None:
        cycle=m.compose(p,q)
        if np.linalg.norm(cycle[:2])>.05 or abs(cycle[2])>.035:
            diag["reason"]="CYCLE_CONFLICT"
            return None
        diag.update(method="PNP",inliers=min(r["inliers"],s["inliers"]))
    else:
        if any(t in ("DEPTH_CONFLICT","POSE_UNCERTAIN","BEHIND_CAMERA") for t in diag["pnp"]):
            diag["reason"]="SENSOR_CONFLICT"
            return None
        # With a small image patch, only independent 3-D geometry may
        # constrain the pose. Never lower the PnP acceptance thresholds.
        h=rigid(src,dst)
        if h is None:
            diag["reason"]="INSUFFICIENT_3D"
            return None
        direct=p
        p,ok=h
        if ((direct is not None and not m.close(direct,p))
                or (q is not None and not m.close(m.relative(np.zeros(3),q),p))):
            diag["reason"]="SENSOR_CONFLICT"
            return None
        diag.update(method="RGB_XYZ",inliers=int(ok.sum()))
    inverse=m.relative(np.zeros(3),p)
    if not (overlap(a["cloud"],b["cloud"],p,a.get("excluded",()),diag)
            and overlap(b["cloud"],a["cloud"],inverse,b.get("excluded",()),diag)):
        diag["reason"]="LOW_OVERLAP"
        return None
    return p


def sources(folder,path):
    files=sorted(folder.glob("sample_*.npz"))
    result={}
    limit=len(path)
    for j,file in enumerate(files):
        with np.load(file,allow_pickle=False) as data:
            ids=np.flatnonzero(np.all(np.isclose(path[:,2:],data["pose4"],rtol=0,atol=1e-7),axis=1))
            if j==len(files)-1:
                # Exclude the entire final stationary burst, including any
                # additional moving samples from that time.
                limit=int(ids[0]) if len(ids) else 0
                continue
            if len(ids)!=1:
                continue
            result[int(ids[0])]=(j,file)
    static=list(result)
    seq={int(row[0]):i for i,row in enumerate(path)}
    for f in sorted((folder/"motion89").glob("*.npz")):
        k=seq.get(int(f.stem))
        if k is None or k>=limit or (limit<len(path) and path[limit,1]-path[k,1]<1.):
            continue
        if limit<len(path) and path[limit,1]-path[k,1]<5. and math.dist(path[k,2:4],path[limit,2:4])<.20:
            continue
        if any(abs(path[k,1]-path[h,1])<1. for h in static):
            continue
        result[k]=(f"moving-{int(f.stem)}",f)
    return result


def load_view(file,row):
    from link43 import xyz
    with np.load(file,allow_pickle=False) as data:
        if "cdr" not in data:
            return features(data)
        if int(data["seq"])!=int(row[0]) or not np.allclose(data["pose"],row[2:],atol=1e-7,rtol=0):
            raise ValueError("行走配对记录的位姿或帧号不一致")
        return features(dict(raw=xyz(data["cdr"].tobytes(),int(data["stamp_ns"])),
                             jpeg=data["jpeg"],excluded=data["excluded"]))


def drift_limit(meters):
    return np.minimum(.65,.30+.010*np.maximum(0.,meters-5.))


def constraints(folder,path,*,archive=None):
    from functools import lru_cache
    views=sources(folder,path)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[:,2:4],axis=0),axis=1))]
    @lru_cache(maxsize=32)
    def load(k):
        return load_view(views[k][1],path[k])
    checks=[]
    for k in sorted(views):
        j=views[k][0]
        if archive is not None:
            archive.add(k,load(k),isinstance(j,str))
        nearby=[]
        for h in views:
            if h>=k:
                continue
            prior=m.relative(path[k,2:],path[h,2:])
            if np.linalg.norm(prior[:2])>2. or abs(prior[2])>1.:
                continue
            nearby.append((np.linalg.norm(prior[:2])+.5*abs(prior[2]),h))
        ranked=sorted(nearby)
        returns=[h for _,h in ranked if arc[k]-arc[h]>=5.]
        for h in dict.fromkeys([h for _,h in ranked[:5]]+returns[:3]):
            i=views[h][0]
            prior=m.relative(path[k,2:],path[h,2:])
            diag=dict(source="RGB_LIDAR",samples=[i,j],pair=[h,k],
                      seq=[int(path[h,0]),int(path[k,0])],reason="FEW_MATCHES",
                      distance_m=round(float(np.linalg.norm(prior[:2])),3),
                      angle_deg=round(math.degrees(abs(prior[2])),1))
            checks.append(diag)
            p=match(load(h),load(k),diag)
            if p is None:
                continue
            limit=float(drift_limit(arc[k]-arc[h]))
            diag.update(travel_m=round(float(arc[k]-arc[h]),3),limit_m=round(limit,4))
            if np.linalg.norm(prior[:2]-p[:2])>limit or abs(m.wrap(prior[2]-p[2]))>.16:
                diag["reason"]="ODOM_CONFLICT"
                continue
            if np.linalg.norm(prior[:2]-p[:2])>.30 and (diag["method"]!="PNP" or
                    diag["inliers"]<30 or min(r["support"] for r in diag["overlap"])<.65):
                diag["reason"]="WEAK_LONG_LOOP"
                continue
            diag.update(reason="VERIFIED",relative=p.tolist())
    return checks


def color_cloud(reference):
    """Local inspection artifact only. SE(2) poses retain the measured body-relative Z."""
    import json
    meta=json.loads((reference/"survey.json").read_text())
    parts=[]
    for frame in meta["frames"]:
        with np.load(reference/("sample_%04d.npz"%frame["sample"]),allow_pickle=False) as data:
            img=cv2.imdecode(data["jpeg"],cv2.IMREAD_COLOR)
            _,base,uv,alt=m.project_pair(data["raw"])
            keep=((uv>=0)&(uv<[img.shape[1],img.shape[0]])).all(axis=1)
            for x,y,u,v in data["excluded"]:
                for a,b in (uv.T,alt.T):
                    keep&=~((a>=x-32)&(a<=u+32)&(b>=y-32)&(b<=v+32))
            xyz=m.world_points(base[keep],frame["pose"])
            rgb=img[uv[keep,1],uv[keep,0],::-1]
            # One vote per 4 cm voxel and view. This file never supplies clearance.
            vox=np.rint(xyz/.04).astype(np.int32)
            _,idx=np.unique(vox,axis=0,return_index=True)
            parts.append(np.column_stack((vox[idx],rgb[idx])).astype(np.int32))
    if not parts:
        return None
    data=np.vstack(parts)
    grid,ids,n=np.unique(data[:,:3],axis=0,return_inverse=True,return_counts=True)
    votes=np.zeros((len(grid),3),np.float64)
    np.add.at(votes,ids.ravel(),data[:,3:])
    pts=np.empty(len(grid),dtype=[("xyz","<f4",3),("rgb","u1",3),("views","<u2")])
    pts["xyz"]=grid*.04
    pts["rgb"]=np.rint(votes/n[:,None])
    pts["views"]=np.minimum(n,65535)
    header=("ply\nformat binary_little_endian 1.0\ncomment AS2 survey candidate, metres, body-relative z\n"
            f"element vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty ushort views\nend_header\n")
    with (reference/"preview.ply").open("wb") as out:
        out.write(header.encode("ascii"))
        pts.tofile(out)
    return dict(voxels=len(pts),views=len(parts),repeated=int((n>=2).sum()),cell_m=.04)
