"""Global proposals for a stationary patrol start, using the selected GLIM volume."""
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from as2_agent.localization import fine99
from as2_agent.localization import lidar86
from as2_agent.localization import map86
from as2_agent.localization import view99
from depth43 import ROT,TL
from as2_agent.mapping.navigation99 import CELL
from path6 import floor_plane


def save_burst(root,revision,frames):
    """Local-only replay inputs. Do not copy camera images into the mission ZIP."""
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    data=dict(revision=revision,stamps=np.array([f["stamp_ns"] for f in frames],np.int64))
    for i,f in enumerate(frames):
        data[f"raw_{i}"]=f["raw"]
        data[f"boxes_{i}"]=np.asarray(f.get("excluded",()),float).reshape(-1,4)
    with tempfile.NamedTemporaryFile(dir=root,prefix="start_",suffix=".npz",delete=False) as out:
        np.savez(out,**data)
        return Path(out.name)


def level(points,plane):
    """Rotate the measured floor normal onto +Z, keeping the body origin at XY=0."""
    a,b,c=plane
    n=np.array([-a,-b,1.])/math.sqrt(1+a*a+b*b)
    x,y,_=n
    k=np.array([[0.,0.,-x],[0.,0.,-y],[x,y,0.]])
    rotation=np.eye(3)+k+k@k/(1+n[2])
    return points@rotation.T+[0.,0.,-c*n[2]]


def residuals(tree,xy_tree,world):
    """Explain the existing spherical 15 cm test. Never authorize a pose here."""
    if not len(world):
        return dict(points=0)
    radius=.15
    d,ids=tree.query(world)
    xy=xy_tree.query(world[:,:2])[0]
    good=d<radius
    covered=xy<radius
    # A match in XY and Z separately can still miss the 3D sphere. Require
    # both bounds on the same neighbour, including across height band edges.
    missed=world[covered&~good]
    mixed=0
    if len(missed):
        neighbours=tree.query_ball_point(missed,radius*math.sqrt(2))
        lengths=np.fromiter(map(len,neighbours),int)
        if lengths.sum():
            hit=np.repeat(np.arange(len(missed)),lengths)
            delta=tree.data[np.concatenate(neighbours).astype(int)]-missed[hit]
            within=(np.linalg.norm(delta[:,:2],axis=1)<radius)&(abs(delta[:,2])<radius)
            mixed=len(np.unique(hit[within]))
    delta=tree.data[ids]-world
    return dict(points=len(world),support_xy=round(float(covered.mean()),4),
                support_3d=round(float(good.mean()),4),xy_miss=int((~covered).sum()),
                z_miss=len(missed)-mixed,mixed_miss=mixed,
                median_xy_m=round(float(np.median(np.linalg.norm(delta[:,:2],axis=1))),4),
                median_z_m=round(float(np.median(abs(delta[:,2]))),4))


def explain(index,cloud,row,grid,lo):
    """Use exactly the subset evaluated by Index._register at the rejected pose."""
    if "pose" not in row:
        return
    q=np.asarray(row["pose"])
    cell=np.floor(q[:2]/CELL).astype(int)-lo
    if (cell<0).any() or (cell>=grid.shape).any():
        row["center"]="OUTSIDE"
    else:
        row["center"]={0:"GROUND",100:"OCCUPIED"}.get(grid[tuple(cell)],"UNKNOWN")
    if not hasattr(index,"xy_tree99"):
        index.xy_tree99=cKDTree(index.tree.data[:,:2])
    v=lidar86.voxels(cloud)*lidar86.VOXEL
    near=np.linalg.norm(v[:,:2],axis=1)<=lidar86.NEAR_RADIUS
    if row.get("near"):
        v=v[near]
    elif row.get("search_m")==lidar86.NEAR_RADIUS:
        v=v[near|index.covered(v,q)]
    row["residuals"]=residuals(index.tree,index.xy_tree99,map86.world_points(v,q))


class Structure:
    """Correlate three height slices. A peak proposes an ICP seed only."""
    step=.10

    def __init__(self,world,grid,lo):
        scale=round(self.step/CELL)
        self.origin=(np.asarray(lo)*CELL+self.step/2)
        shape=(np.array(grid.shape)+scale-1)//scale
        # Correlate over the surveyed area, including historical occupancy.
        # Keep the 16 cm halo for coarse grid quantization and ICP refinement.
        clear=cv2.dilate((grid>=0).astype('uint8'),np.ones((17,17),'uint8'))
        padded=np.zeros(shape*scale,'uint8')
        padded[:grid.shape[0],:grid.shape[1]]=clear
        self.mask=padded.reshape(shape[0],scale,shape[1],scale).max(axis=(1,3))
        layers=np.zeros((*shape,3),'uint8')
        for start in range(0,len(world),200000):
            p=world[start:start+200000]
            xy=np.rint((p[:,:2]-self.origin)/self.step).astype(int)
            inside=((xy>=0)&(xy<shape)).all(1)
            layers[xy[inside,0],xy[inside,1],self.band(p[inside,2])]=1
        self.field=np.empty(layers.shape,'float32')
        for i in range(3):
            d=cv2.distanceTransform(1-layers[:,:,i],cv2.DIST_L2,5)
            self.field[:,:,i]=np.exp(-.5*(np.minimum(d,8.)/1.2)**2)

    @staticmethod
    def band(z):
        return np.clip(np.floor((z-.30)/.8).astype(int),0,2)

    def proposals(self,points):
        if len(points)<180 or not self.mask.any():
            return []
        bands=self.band(points[:,2])
        if (np.bincount(bands)>=30).sum()<2:
            return []
        options=[]
        for deg in range(-180,180,5):
            yaw=math.radians(deg)
            offsets=np.rint(points[:,:2]@map86.rot(yaw).T/self.step).astype(int)
            low=np.minimum(offsets.min(0),0)
            high=np.maximum(offsets.max(0),0)
            template=np.zeros((*(high-low+1),3),'float32')
            template[(*((offsets-low).T),bands)]=1.
            # One vote per 10 cm cell per slice. Balance dense and sparse walls.
            template/=np.maximum(template.sum(axis=(0,1)),30)
            padded=cv2.copyMakeBorder(self.field,-int(low[0]),int(high[0]),
                                      -int(low[1]),int(high[1]),cv2.BORDER_CONSTANT)
            score=cv2.matchTemplate(padded,template,cv2.TM_CCORR)
            score[self.mask==0]=0
            for _ in range(3):
                _,peak,_,(j,i)=cv2.minMaxLoc(score)
                if peak<=0:
                    break
                xy=self.origin+np.array([i,j])*self.step
                options.append((peak,np.r_[xy,yaw]))
                score[max(0,i-3):i+4,max(0,j-3):j+4]=0.
        options.sort(key=lambda item:-item[0])
        return [q for _,q in options[:24]]


def prepare(raw):
    base=raw[np.isfinite(raw).all(1)]@ROT["CAD_Z90"].T+TL
    plane=floor_plane(*base.T)
    cloud=lidar86.cloud(raw,radius=lidar86.EXT_RADIUS)
    if plane is None or not .20 < -plane[0][2] < .43 or len(cloud)<500:
        return None
    train,test=fine99.split_scan(level(cloud,plane[0]),0.)
    if min(len(train),len(test))<180:
        return None
    return train,test,plane[0].tolist()


def candidates(tree,train,seeds):
    """Coarse ICP supplies proposals only. Never use validation points here."""
    subset=train[np.linspace(0,len(train)-1,min(750,len(train)),dtype=int)]
    out=[]
    for rank,seed in enumerate(seeds):
        # A peak represents a 10 cm cell. Periodic samples on parallel walls
        # can trap point ICP on opposite sides of the cell. Try the corners
        # too, retaining the original seed and all competing places.
        if rank<3:
            world=map86.world_points(subset,seed)
            def quality(offset):
                d=tree.query(world+offset,distance_upper_bound=.15)[0]
                return np.exp(-.5*(d/.05)**2).mean()
            h=Structure.step/2
            offset=max(([x,y,0.] for x in (-h,0.,h) for y in (-h,0.,h)),key=quality)
            if any(offset):
                extra=lidar86.refine_scan(tree,subset,seed+offset)
                if extra is not None and map86.close(extra,seed):
                    out.append(extra)
        q=lidar86.refine_scan(tree,subset,seed)
        if q is None or not np.isfinite(q).all():
            continue
        if not any(math.dist(q[:2],p[:2])<.03 and
                   abs(map86.wrap(q[2]-p[2]))<.01 for p in out):
            out.append(q)
    return out


def fit(tree,train,test,seeds,*,check_pose=None):
    """Test all competing locations. An early miss cannot veto a later fit."""
    rows=[]
    ranked=[]
    for seed in seeds:
        q=lidar86.refine_scan(tree,train,seed)
        if q is None or not map86.close(q,seed):
            rows.append(dict(seed=seed.tolist(),reason="ICP_CONFLICT"))
            continue
        issue=check_pose(q) if check_pose is not None else None
        if issue:
            rows.append(dict(pose=q.tolist(),reason=issue))
            continue
        check=fine99.evaluate(tree,map86.world_points(test,q),q[2])
        rows.append(dict(pose=q.tolist(),**{k:v for k,v in check.items() if k!="shift_scores"}))
        if "margin" in check:
            ranked.append((q,check["score"],check["accepted"]))
    best=fine99.select([(q,s) for q,s,_ in ranked])
    if best is None:
        reason="AMBIGUOUS_POSE" if ranked else "NO_SUPPORT"
        refined={r["reason"] for r in rows if "pose" in r}
        if refined=={"OUTSIDE_MAP"}:
            reason="OUTSIDE_MAP"
        return None,dict(reason=reason,checks=rows)
    if not max(ranked,key=lambda r:r[1])[2]:
        return None,dict(reason="AMBIGUOUS_SHIFT",checks=rows)
    return best,dict(reason="MATCH",pose=best.tolist(),checks=rows)


def clusters(rows):
    """Group competing locations across scans. No chained neighbours or duplicate votes."""
    candidates=[]
    for scan,row in enumerate(rows):
        fits=[c for c in row["checks"] if "margin" in c]
        best=max((c["score"] for c in fits),default=0.)
        candidates.extend((scan,c) for c in fits if best-c["score"]<fine99.MATCH_SCORE_GAP)
    groups=[]
    for scan,c in sorted(candidates,key=lambda item:-item[1]["score"]):
        for group in groups:
            if all(map86.close(c["pose"],r["pose"]) for r in group.values()):
                group.setdefault(scan,c)
                break
        else:
            groups.append({scan:c})
    result=[]
    for group in groups:
        poses=[r["pose"] for r in group.values()]
        pose=map86.consensus(poses).tolist() if len(poses)>1 else poses[0]
        tight=all(math.dist(a[:2],b[:2])<=.04 and abs(map86.wrap(a[2]-b[2]))<=.025
                  for i,a in enumerate(poses) for b in poses[:i])
        result.append(dict(pose=pose,scans=sorted(group),tight=tight,
                           margins=[group[i]["margin"] for i in sorted(group)],
                           min_support=min(c.get("support",0.) for c in group.values()),
                           passed=sorted(i for i,c in group.items() if c["accepted"])))
    return result


def select_place(info,observations):
    """A place needs three independent fits. The camera can only separate distinct places."""
    groups=clusters(info["frames"])
    info["clusters"]=groups
    repeated=[g for g in groups if len(g["scans"])>=2]
    if not repeated:
        info["reason"]="SPLIT_POSE"
        return None
    if len(repeated)==1:
        chosen=repeated[0]
        method="LASER"
    else:
        winner=view99.distinguish(observations,[g["pose"] for g in repeated],info["vision"])
        if winner is None:
            info["reason"]="AMBIGUOUS_POSE"
            return None
        chosen=repeated[winner]
        method="VISUAL_SUPPORT"
    if len(chosen["scans"])!=3:
        info["reason"]="SPLIT_POSE"
        return None
    # A single borderline vote can be reviewed only at a unique, tightly
    # clustered place. A tie between places still requires three strong fits.
    reviewable=(len(repeated)==1 and chosen["tight"] and chosen["min_support"]>=.90
                and min(chosen["margins"])>=.09 and len(chosen["passed"])>=2)
    if reviewable:
        info["shift_review"]=dict(borderline=sorted(set(chosen["scans"])-set(chosen["passed"])))
    elif len(chosen["passed"])!=3:
        info["reason"]="AMBIGUOUS_SHIFT"
        return None
    info["selection"]=method
    return np.asarray(chosen["pose"])


def resolve(bank,tree,index,scans,clouds,info,*,check_pose=None,observations=(),hints=()):
    """Three separate held-out fits, common GLIM pose and original height tests."""
    if len(scans)!=3 or any(np.array_equal(scans[i],scans[j],equal_nan=True)
                            for i in range(3) for j in range(i)):
        info.update(reason="DUPLICATE_SCAN")
        return None
    prepared=[prepare(raw) for raw in scans]
    if any(p is None for p in prepared):
        info.update(reason="SPARSE_OR_FLOOR")
        return None
    pooled=np.vstack([p[0] for p in prepared])
    proposals=bank.proposals(pooled)
    # RGB-D landmarks can nominate a place missed by all correlation peaks.
    # They do not count as laser observations, even with a strong PnP fit.
    visual=[r["pnp"] for r in observations if r["pnp"] is not None]
    rgb=view99.image_seeds(observations)
    info["vision"]=dict(images=len(observations),pnp=visual,rgb_seeds=rgb,
                        split=sum(r["pnp_split"] for r in observations))
    for q in [*visual,*(h["pose"] for h in rgb),*hints]:
        if not any(math.dist(q[:2],p[:2])<.03 and abs(map86.wrap(q[2]-p[2]))<.01
                   for p in proposals):
            proposals.append(np.asarray(q,float))
    seeds=candidates(tree,pooled,proposals)
    info.update(planes=[p[2] for p in prepared],proposals=len(seeds),frames=[])
    if not seeds:
        info.update(reason="NO_SEEDS")
        return None
    for train,test,_ in prepared:
        _,row=fit(tree,train,test,seeds,check_pose=check_pose)
        info["frames"].append(row)
    for row in info["frames"]:
        if row["reason"] in ("NO_SUPPORT","OUTSIDE_MAP"):
            info.update(reason=row["reason"])
            return None
    pose=select_place(info,observations)
    if pose is None:
        return None
    issue=check_pose(pose) if check_pose is not None else None
    if issue:
        info.update(reason=issue)
        return None
    info.update(pose=pose.tolist(),common=[])
    review=info.get("shift_review")
    for i,((_,test,_),cloud) in enumerate(zip(prepared,clouds,strict=True)):
        check=fine99.evaluate(tree,map86.world_points(test,pose),pose[2])
        row=dict(reason=check["reason"],margin=check.get("margin"),support=check.get("support"),
                 full={},near={})
        info["common"].append(row)
        if not check["accepted"]:
            if (review is None or check["reason"]!="AMBIGUOUS_SHIFT" or
                    check.get("margin",0.)<.09 or review["borderline"] not in ([],[i])):
                info.update(reason="COMMON_"+check["reason"])
                return None
            review["borderline"]=[i]
        # The original index is in body Z. Use unlevelled returns here.
        v=lidar86.voxels(cloud)*lidar86.VOXEL
        near=v[np.linalg.norm(v[:,:2],axis=1)<=lidar86.NEAR_RADIUS]
        if (not index.height_ok(v,pose,row["full"]) or
                not index.height_ok(near,pose,row["near"])):
            info.update(reason="HEIGHT_CONFLICT")
            return None
    if (review and review["borderline"] and
            any((r["support"] or 0.)<.90 for r in info["common"])):
        info.update(reason="COMMON_AMBIGUOUS_SHIFT")
        return None
    info.update(reason="VERIFIED")
    return pose
