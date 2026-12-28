"""Survey-only place retrieval and verification. No control or online occupancy edits."""
from pathlib import Path
import hashlib
import math

import numpy as np
from scipy.spatial import cKDTree

from as2_agent.localization import lidar86 as lidar
from as2_agent.localization import map86 as m
from as2_agent.localization import vision89 as vision

RINGS, SECTORS = 20, 60
FIELDS = ("xyz", "uv", "desc", "cloud", "excluded")


def context(points):
    """Scan Context height descriptor. Empty sectors encode the forward blind side."""
    grid=np.zeros((RINGS,SECTORS),np.float32)
    r=np.linalg.norm(points[:,:2],axis=1)
    ok=(r>0)&(r<lidar.NEAR_RADIUS)&(points[:,2]>.05)
    ring=(r[ok]*RINGS/lidar.NEAR_RADIUS).astype(int)
    az=np.arctan2(points[ok,1],points[ok,0])
    sector=np.floor(az*SECTORS/(2*np.pi)).astype(int)%SECTORS
    np.maximum.at(grid,(ring,sector),points[ok,2])
    return grid/np.maximum(1e-6,np.linalg.norm(grid,axis=0))


def retrieve(descriptors,query,count=12):
    """Circular correlation of column cosines with a partial-overlap penalty."""
    if not len(descriptors) or np.count_nonzero(query)<12:
        return []
    bank=np.asarray(descriptors)
    corr=np.fft.rfft(bank,axis=2)*np.conj(np.fft.rfft(query,axis=1))
    scores=np.fft.irfft(corr.sum(axis=1),n=SECTORS,axis=1)
    sizes=(bank.max(axis=1)>0).sum(axis=1)
    scores/=np.maximum(sizes,(query.max(axis=0)>0).sum())[:,None]
    shift=scores.argmax(axis=1)
    best=scores.max(axis=1)
    return [(int(i),float(best[i]),m.wrap(shift[i]*2*math.pi/SECTORS))
            for i in np.argsort(-best)[:count] if best[i]>.12]


class Archive:
    """Use sensor-space data until graph optimization supplies final map poses."""
    def __init__(self):
        self.views={}
        self.moving=set()

    def add(self,k,view,moving):
        self.views[k]=view
        if moving:
            self.moving.add(k)

    def save(self,folder,path,revision):
        ids=sorted(self.views)
        arrays=dict(revision=revision,poses=path[ids,2:],seq=path[ids,0].astype(int),
                    moving=np.array([i in self.moving for i in ids]))
        for n,i in enumerate(ids):
            for key in FIELDS:
                arrays[f"{key}_{n}"]=self.views[i][key]
        file=folder/"places91.npz"
        np.savez_compressed(file,**arrays)
        return dict(views=len(ids),moving=len(self.moving),sha256=hashlib.sha256(file.read_bytes()).hexdigest())


def load(folder,meta):
    if "places91" not in meta:
        return None
    file=Path(folder)/"places91.npz"
    if hashlib.sha256(file.read_bytes()).hexdigest()!=meta["places91"]["sha256"]:
        raise ValueError("行走参考库内容与建图记录不一致")
    with np.load(file,allow_pickle=False) as data:
        if data["revision"].item()!=meta["revision"]:
            raise ValueError("行走参考库与当前底图不匹配")
        poses,seq,moving=data["poses"],data["seq"],data["moving"]
        views=[{k:data[f"{k}_{i}"] for k in FIELDS} for i in range(len(poses))]
    return Places(views,poses,seq,moving)


def geometric(a,b,yaw,diag):
    """Verify a Scan Context seed with reciprocal 3D registration, not the rank."""
    x,y=a["cloud"],b["cloud"]
    if min(len(x),len(y))<300:
        return None
    seed=np.array([0.,0.,yaw])
    p=lidar.refine_scan(cKDTree(x),y,seed)
    q=lidar.refine_scan(cKDTree(y),x,-seed)
    if p is None or q is None:
        return None
    cycle=m.compose(p,q)
    if np.linalg.norm(cycle[:2])>.04 or abs(cycle[2])>.025:
        return None
    for target,source,tf in ((a,b,p),(b,a,q)):
        if not vision.overlap(target["cloud"],source["cloud"],tf,target["excluded"],diag):
            return None
        if diag["overlap"][-1]["support"]<.72:
            return None
    return p


class Places:
    def __init__(self,views,poses,seq,moving):
        self.views=views
        self.poses=poses
        self.seq=seq
        self.moving=moving
        self.descriptors=np.array([context(f["cloud"]) for f in views])

    def subset(self,keep):
        return Places([self.views[i] for i in np.flatnonzero(keep)],
                      self.poses[keep],self.seq[keep],self.moving[keep])

    def check_static(self):
        """Cross-view coverage on a fixed graph. Query images contributed to optimization."""
        rows=[]
        for i in np.flatnonzero(~self.moving):
            other=self.subset(self.seq!=self.seq[i])
            result=other.query([self.views[i]])
            rows.append(dict(seq=int(self.seq[i]),**lidar.comparison(result,self.poses[i])))
        return rows

    def query(self,frames):
        """Rank on a shared stationary burst. Require agreement across accepted poses."""
        ranks=[retrieve(self.descriptors,context(f["cloud"])) for f in frames]
        pool={}
        for rank in ranks:
            for i,score,yaw in rank:
                if i not in pool or score>pool[i][0]:
                    pool[i]=(score,yaw)
        candidates=[]
        info=dict(retrieved=[int(self.seq[i]) for i in pool],checks=[])
        for i,(_,yaw) in pool.items():
            ref=self.views[i]
            for j,f in enumerate(frames):
                check=dict(frame=j,seq=int(self.seq[i]),reason="FEW_MATCHES")
                p=vision.match(ref,f,check)
                if p is None and check["reason"] in ("FEW_MATCHES","INSUFFICIENT_3D"):
                    p=geometric(ref,f,yaw,check)
                    if p is not None:
                        check["method"]="ICP"
                if p is not None:
                    pose=m.compose(self.poses[i],p)
                    check.update(reason="VERIFIED",pose=pose.tolist())
                    candidates.append((j,i,check["method"],pose))
                info["checks"].append(check)
        return agree(candidates,len(frames),self.poses,info)


def agree(candidates,count,poses,info):
    if not candidates:
        return None,dict(info,reason="NO_MATCH")
    # An ICP match to a single scan can slide along a corridor. It needs
    # another viewpoint or a verified image/depth match to the same place.
    estimates=[p for _,_,_,p in candidates]
    if any(not m.close(p,q) for p in estimates for q in estimates):
        return None,dict(info,reason="AMBIGUOUS_POSE")
    frames={j for j,_,_,_ in candidates}
    if len(frames)<count:
        return None,dict(info,reason="INCOMPLETE_BURST")
    ids={i for _,i,_,_ in candidates}
    if all(kind=="ICP" for _,_,kind,_ in candidates) and not any(
            math.dist(poses[i,:2],poses[k,:2])>=.30 for i in ids for k in ids):
        return None,dict(info,reason="SINGLE_VIEW")
    per_frame=[]
    for j in sorted(frames):
        fixes=[p for f,_,_,p in candidates if f==j]
        per_frame.append(fixes[0] if len(fixes)==1 else m.consensus(fixes))
    pose=per_frame[0] if count==1 else m.consensus(per_frame)
    return pose,dict(info,reason="MATCH",support_frames=len(frames),viewpoints=len(ids))


def combine(old,results,new,info):
    """Do not overwrite conflicting fixes or resolve sensor disagreements by voting."""
    if new is None:
        if info["reason"]=="AMBIGUOUS_POSE":
            return None
        return old
    if old is not None and not m.close(old,new):
        info["reason"]="POSE_CONFLICT"
        return None
    for p,row in results:
        if row["reason"]=="SENSOR_CONFLICT" or row["visual"]["reason"] in ("AMBIGUOUS","DEPTH_CONFLICT"):
            info["reason"]="SENSOR_CONFLICT"
            return None
        for q in (p,row["visual"].get("pose")):
            if q is not None and not m.close(q,new):
                info["reason"]="POSE_CONFLICT"
                return None
    return old if old is not None else new
