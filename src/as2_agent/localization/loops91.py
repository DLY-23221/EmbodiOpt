"""Local multi-scan loop verification for a planar trajectory with a forward LiDAR."""
import math
import cv2
import numpy as np
from scipy.spatial import cKDTree

from as2_agent.localization import map86 as m
from as2_agent.localization import lidar86 as lidar
from as2_agent.localization.vision89 import drift_limit,visible_mask


def patch(views,path,arc,k,radius):
    scans=[]
    center=path[k,2:4]
    for h,v in views.items():
        if abs(arc[h]-arc[k])>radius:
            continue
        pose=path[h,2:].copy()
        pose[:2]-=center
        cloud=m.world_points(v["cloud"],pose)
        cloud=cloud[np.linalg.norm(cloud[:,:2],axis=1)<3.25]
        if len(cloud)>=80:
            scans.append((pose,v["excluded"],cloud))
    if len(scans)<2 or max(math.dist(a[0][:2],b[0][:2]) for a in scans for b in scans)<.35:
        return None
    cloud=lidar.voxels(np.vstack([s[2] for s in scans]))*lidar.VOXEL
    return scans,cloud,cKDTree(cloud)


def common(points,scans):
    # Only geometry inside the actual frusta, never select by match error.
    out=np.zeros(len(points),bool)
    for pose,excluded,_ in scans:
        ids=np.flatnonzero(~out)
        p=m.world_points(points[ids],m.relative(np.zeros(3),pose))
        out[ids[visible_mask(p,excluded)]]=True
    return points[out]


def raster(points):
    # Distinct height channels avoid projecting shelves and floor-level surfaces together.
    out=np.zeros((97,97,3),np.float32)
    ij=np.rint(points[:,:2]/.08).astype(int)+48
    out[ij[:,0],ij[:,1],np.clip((points[:,2]/.8).astype(int),0,2)]=1
    return cv2.GaussianBlur(out,(3,3),.7)


def seeds(a,b,prior,limit):
    extent=int(math.ceil(limit/.08))
    origin=np.rint(prior/.08).astype(int)
    dst=np.pad(raster(a),((18,18),(18,18),(0,0)))
    scores=[]
    for yaw in np.linspace(-.14,.14,9):
        src=raster(m.world_points(b,[0.,0.,yaw]))
        corr=cv2.matchTemplate(dst,src,cv2.TM_CCORR_NORMED)
        for x in range(max(0,18+origin[0]-extent),min(37,19+origin[0]+extent)):
            for y in range(max(0,18+origin[1]-extent),min(37,19+origin[1]+extent)):
                xy=np.array([x-18,y-18])*.08
                if math.dist(xy,prior)<=limit:
                    scores.append((float(corr[x,y]),np.r_[xy,yaw]))
    chosen=[]
    for s,p in sorted(scores,key=lambda q:-q[0]):
        if any(math.dist(p[:2],q[:2])<.19 and abs(p[2]-q[2])<.08 for q in chosen):
            continue
        chosen.append(p)
        if len(chosen)==4:
            break
    return chosen


def support(target,source,pose):
    scans,_,tree=target
    pts=common(m.world_points(source[1],pose),scans)
    if len(pts)<max(300,.30*len(source[1])):
        return None
    d,ids=tree.query(pts)
    ok=d<.15
    if len(np.unique(ids[ok]))<.45*len(pts):
        return None
    bands=np.minimum(2,(pts[:,2]/.8).astype(int))
    if sum(np.sum((bands==i)&ok)>=60 for i in range(3))<2:
        return None
    def score(angle):
        delta=np.array([math.cos(angle),math.sin(angle),0.])*.25
        return (tree.query(pts+delta,distance_upper_bound=.15)[0]<.15).mean()
    return float(ok.mean()),float(ok.mean()-max(score(a) for a in np.arange(8)*math.pi/4))


def verify(a,b,prior,limit,diag):
    if a is None or b is None:
        diag.update(reason="FEW_VIEWS")
        return None
    diag.update(views=[len(a[0]),len(b[0])],solutions=[])
    matches=[]
    for seed in seeds(a[1],b[1],prior,limit):
        p=lidar.refine_scan(a[2],b[1],seed)
        if p is None or abs(p[2])>.16 or math.dist(prior,p[:2])>limit:
            continue
        q=lidar.refine_scan(b[2],a[1],m.relative(np.zeros(3),seed))
        if q is None:
            continue
        cycle=m.compose(p,q)
        if math.hypot(*cycle[:2])>.05 or abs(cycle[2])>.035:
            continue
        left,right=support(a,b,p),support(b,a,q)
        if left is None or right is None:
            continue
        record=dict(tf=p.tolist(),support=[round(x[0],4) for x in (left,right)],
                    margins=[round(x[1],4) for x in (left,right)])
        diag["solutions"].append(record)
        if min(left[0],right[0])>=.65 and min(left[1],right[1])>=.04:
            matches.append(p)
    if not matches:
        strong=any(min(r["support"])>=.65 for r in diag["solutions"])
        diag.update(reason="AMBIGUOUS_SHIFT" if strong else "INSUFFICIENT_OVERLAP")
        return None
    if any(not m.close(p,q) for p in matches for q in matches):
        diag.update(reason="AMBIGUOUS_POSE")
        return None
    diag.update(reason="VERIFIED")
    return matches[0] if len(matches)==1 else m.consensus(matches)


def review(path,tests,views):
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[:,2:4],axis=0),axis=1))]
    for loop in tests:
        if loop["reason"]=="VERIFIED":
            continue
        i,j=loop["pair"]
        gap=arc[j]-arc[i]
        radius=min(2.4,.45*gap)
        diag=loop["submap91"]=dict(radius_m=round(radius,3))
        a,b=[patch(views,path,arc,k,radius) for k in (i,j)]
        prior=path[j,2:4]-path[i,2:4]
        p=verify(a,b,prior,float(drift_limit(gap)),diag)
        if p is not None:
            pose=np.r_[path[i,2:4]+p[:2],path[j,4]+p[2]]
            loop.update(original=loop["reason"],reason="VERIFIED",method="SUBMAP_3D",
                        relative=m.relative(pose,path[i,2:]).tolist())
