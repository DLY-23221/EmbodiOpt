"""Independent, read-only AS2 mapping and visual/LiDAR relocalization.

This map's origin is the first stationary keyframe. It never grants motion,
publishes pose85, or writes to the named walking map.
"""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from depth43 import K, D, RC, TC, project_pair, parameters
from place47 import CELL, atomic, consolidate, features, render, rot, transform, unpack
from as2_agent.navigation.grid50 import wrap

from as2_agent import ROOT
HOME=ROOT/"reports"/"localization"
EMPTY=np.empty((0,2),np.int32)


def digest(rows):
    return hashlib.sha256(rows.tobytes()).hexdigest()


def landmarks(rows):
    """Recovered dual-height hits must still have current occupancy support."""
    good=(rows[:,3]>=3)&((rows[:,3]>rows[:,2])|(rows[:,4]>=3))
    return rows[good,:2]


def quality(rows):
    from as2_agent.inspection.semantic85 import CLEARANCE
    xy=rows[:,:2]
    shape=np.ptp(xy,axis=0)+1
    if shape.max()>1600:
        raise ValueError("候选地图跨度过大，请核查里程计。")
    floor=np.zeros(tuple(shape),np.uint8)
    known=(rows[:,2]>=2)&(rows[:,3]==0)&(rows[:,4]==0)
    floor[tuple((xy[known]-xy.min(0)).T)]=1
    d=cv2.distanceTransform(np.pad(floor,1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]*CELL
    n,_,stats,_=cv2.connectedComponentsWithStats((d>=CLEARANCE).astype(np.uint8),connectivity=4)
    return dict(structural=len(features(rows)),floor=int(floor.sum()),clear=int((d>=CLEARANCE).sum()),
                connected_areas=n-1,largest_clear_m2=round(int(stats[1:,4].max(initial=0))*CELL**2,3))


def fuse(observations):
    """Layers are independent. Floor votes cannot erase vertical observations."""
    parts=[]
    for pose,floor,structure,hazard in observations:
        tf=np.r_[np.asarray(pose[:2])/CELL,pose[2]]
        for col,pts in enumerate((floor,structure,hazard),2):
            if not len(pts):
                continue
            xy=np.unique(np.rint(transform(pts,tf)),axis=0)
            part=np.zeros((len(xy),5),np.int32)
            part[:,:2]=xy
            part[:,col]=1
            parts.append(part)
    if not parts:
        raise ValueError("没有可用的雷达观测。")
    rows=consolidate(np.vstack(parts))
    rows[(rows[:,3]>=3)|(rows[:,4]>0),2]=0
    return rows


def world_points(body,pose):
    p=np.asarray(body,dtype=float).copy()
    p[:,:2]=transform(p[:,:2],pose)
    return p


def attach(uv,raw):
    """Depth from a small, locally consistent patch inside the camera model."""
    _,base,pix,_=project_pair(raw)
    if len(base)<4 or not len(uv):
        return np.empty(0,int),np.empty((0,3))
    dist,idx=cKDTree(pix).query(uv,k=8,distance_upper_bound=5.)
    valid=np.isfinite(dist)
    depth=((base-TC)@RC)[:,2]
    local=np.where(valid,depth[np.minimum(idx,len(depth)-1)],np.nan)
    # Require returns on the same surface, not a foreground/background edge.
    chosen=np.flatnonzero(valid.sum(1)>=4)
    local=local[chosen]
    chosen=chosen[np.nanmax(local,axis=1)-np.nanmin(local,axis=1)<.10]
    if not len(chosen):
        return chosen,np.empty((0,3))
    z=np.nanmedian(np.where(valid[chosen],depth[np.minimum(idx[chosen],len(depth)-1)],np.nan),axis=1)
    rays=cv2.undistortPoints(uv[chosen,None].astype(float),K,D).reshape(-1,2)
    cam=np.column_stack((rays,np.ones(len(z))))*z[:,None]
    return chosen,cam@RC.T+TC


def extract(image,raw,excluded=(),*,keep_rgb=False):
    if image is None or image.shape[:2]!=(1080,1920):
        raise ValueError("相机帧尺寸不符")
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    mask=np.zeros_like(gray)
    mask[160:920,490:1450]=255
    for x,y,u,v in excluded:
        cv2.rectangle(mask,(int(x)-32,int(y)-32),(int(u)+32,int(v)+32),0,-1)
    key,desc=cv2.ORB_create(nfeatures=2600).detectAndCompute(gray,mask)
    uv=np.asarray([k.pt for k in key],float).reshape(-1,2)
    ids,xyz=attach(uv,raw)
    if desc is None:
        desc=np.empty((0,32),np.uint8)
    query=dict(uv=uv[ids],xyz=xyz,desc=desc[ids])
    if keep_rgb:
        query["rgb"]=dict(uv=uv,desc=desc,depth_ids=ids)
    return query


def solve(world,uv,observed):
    """Estimate map <- camera, remove optical extrinsics, check against query LiDAR."""
    return _pnp(world,uv,observed,seed_only=False)


def image_seed(world,uv):
    """A search hint without live depth. Never use this as a verified camera pose."""
    return _pnp(world,uv,None,seed_only=True)


def _pnp(world,uv,observed,*,seed_only):
    info=dict(matches=len(world))
    def reject(reason):
        return None,dict(info,reason=reason)
    arrays=(world,uv) if seed_only else (world,uv,observed)
    if len(world)<20 or not all(np.isfinite(a).all() for a in arrays):
        return reject("FEW_MATCHES")
    try:
        ok,r,t,ids=cv2.solvePnPRansac(world,uv,K,D,iterationsCount=300,
                reprojectionError=4.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        if not ok or ids is None or len(ids)<max(18,.5*len(world)):
            return reject("PNP_UNCERTAIN")
        ids=ids.ravel()
        x,u=world[ids],uv[ids]
        area=cv2.contourArea(cv2.convexHull(u.astype(np.float32)))
        info.update(inliers=len(ids),area_px=round(area))
        if area<10000 or (not seed_only and (area<45000 or np.ptp(u,axis=0).min()<125)):
            return reject("SMALL_PATCH")
        r,t=cv2.solvePnPRefineLM(x,u,K,D,r,t)
        R=cv2.Rodrigues(r)[0]
        if np.any((x@R.T+t.ravel())[:,2]<=0):
            return reject("BEHIND_CAMERA")
        err=np.linalg.norm(cv2.projectPoints(x,r,t,K,D)[0].reshape(-1,2)-u,axis=1)
    except cv2.error:
        return reject("PNP_ERROR")
    # world -> optical = R * world + t, optical -> base = RC * optical + TC
    orient=R.T@RC.T
    origin=-R.T@t.ravel()-orient@TC
    pose=np.r_[origin[:2],math.atan2(orient[1,0],orient[0,0])]
    info.update(pixel_median=round(float(np.median(err)),3))
    if (not np.isfinite(np.r_[pose,err]).all() or orient[2,2]<.985
            or abs(origin[2])>.18 or np.median(err)>2.5):
        return reject("POSE_UNCERTAIN")
    if seed_only:
        return pose,dict(info,reason="RGB_SEED")
    # Compare 3-D points in the PnP frame before dropping roll, pitch and height.
    residual=np.linalg.norm(observed[ids]@orient.T+origin-x,axis=1)
    info.update(lidar_median_m=round(float(np.median(residual)),4))
    if not np.isfinite(residual).all():
        return reject("POSE_UNCERTAIN")
    if np.median(residual)>.09 or (residual<.15).mean()<.75:
        return reject("DEPTH_CONFLICT")
    return pose,dict(info,reason="MATCH")


def close(a,b):
    return math.dist(a[:2],b[:2])<=.15 and abs(wrap(a[2]-b[2]))<=math.radians(5)


def correspondences(refs,query):
    """One ORB search. The optional RGB-only matches have no measured XYZ."""
    features=query.get("rgb",query)
    if len(features["desc"])<20:
        return
    lookup=None
    if "rgb" in query:
        lookup=np.full(len(features["desc"]),-1,int)
        lookup[features["depth_ids"]]=np.arange(len(query["xyz"]))

    def unique(hits):
        best={}
        for a in hits:
            if a.trainIdx not in best or a.distance<best[a.trainIdx].distance:
                best[a.trainIdx]=a
        return list(best),np.array([v.queryIdx for v in best.values()],int)

    matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
    for n,ref in enumerate(refs):
        if len(ref["desc"])<20:
            continue
        pairs=matcher.knnMatch(features["desc"],ref["desc"],k=2)
        hits=[a for a,b in pairs if a.distance<.76*b.distance and a.distance<62]
        if len(hits)<20:
            continue
        if lookup is not None:
            targets,i=unique(hits)
            if len(i)>=20:
                yield n,ref["xyz"][targets],features["uv"][i],None
            # Resolve duplicate landmarks independently for the original
            # depth check, even if a better RGB match had no measured depth.
            hits=[a for a in hits if lookup[a.queryIdx]>=0]
        targets,i=unique(hits)
        if len(i)>=20:
            j=lookup[i] if lookup is not None else i
            yield n,ref["xyz"][targets],query["uv"][j],query["xyz"][j]


def localize(refs,query):
    """Search all keyframes, with no initial pose or matching room label."""
    if len(query["desc"])<20:
        return None,dict(reason="NO_QUERY_DEPTH",features=len(query["desc"]))
    candidates=[]
    failures=[]
    for n,world,uv,observed in correspondences(refs,query):
        pose,info=solve(world,uv,observed)
        info["keyframe"]=n
        if pose is None:
            failures.append(info)
        else:
            candidates.append((pose,info))
    if not candidates:
        return None,max(failures,key=lambda e:e["matches"],default=dict(reason="NO_MATCH"))
    pose,info=max(candidates,key=lambda p:p[1]["inliers"])
    if any(not close(pose,p) for p,_ in candidates):
        return None,dict(reason="AMBIGUOUS",candidates=len(candidates))
    return pose,info


def consensus(poses):
    valid=[p for p in poses if p is not None]
    if len(valid)<2 or any(not close(a,b) for a in valid for b in valid):
        return None
    yaws=np.asarray(valid)[:,2]
    return np.r_[np.median(np.asarray(valid)[:,:2],axis=0),
                 math.atan2(np.sin(yaws).mean(),np.cos(yaws).mean())]


def consistent_query(results):
    if any(info.get("reason") in ("AMBIGUOUS","SENSOR_CONFLICT") for _,info in results):
        return None
    return consensus([p for p,_ in results])


def load(folder):
    folder=Path(folder)
    meta=json.loads((folder/"survey.json").read_text())
    if meta.get("version")!=86 or digest(unpack(folder/"current.npz"))!=meta.get("revision"):
        raise ValueError("候选地图版本不匹配")
    if meta.get("calibration")!=parameters():
        raise ValueError("相机或雷达投影参数已改变，请重新建图。")
    refs=[]
    for i,frame in enumerate(meta["frames"]):
        path=folder/f"ref_{i:04d}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=frame["digest"]:
            raise ValueError("参考关键帧与地图不匹配")
        with np.load(path,allow_pickle=False) as ref:
            refs.append(dict(xyz=ref["xyz"],desc=ref["desc"]))
    if not refs:
        raise ValueError("当前地图没有视觉参考帧。")
    return refs


def relative(pose,origin):
    xy=(np.array(pose[:2])-origin[:2])@rot(origin[2])
    return np.r_[xy,wrap(pose[2]-origin[2])]


def compose(base,local):
    return np.r_[base[:2]+rot(base[2])@local[:2],wrap(base[2]+local[2])]


def refine(poses,views):
    """Anchor the first node. Add only reciprocal, local loop constraints.

    poses and views contain training samples only. An apparent return to a
    visually identical distant location cannot snap separate rooms together.
    """
    edges=[]
    for j in range(1,len(poses)):
        # A reconnected segment has no measured odometry edge to the old tail.
        i=views.get(j,{}).get("anchor_sample",j-1)
        if not 0<=i<j:
            raise ValueError("续建关联关键帧编号无效。")
        edges.append((i,j,relative(poses[j],poses[i]),[.035,.035,.025]))
    from as2_agent.mapping.survey87 import loop_for
    loops=[]
    for j in sorted(views):
        loop=loop_for(poses,views,j)
        if loop is not None:
            i,_=loop["pair"]
            sigma=[.05,.05,.03] if loop["source"]=="ICP" else [.035,.035,.025]
            edges.append((i,j,loop["relative"],sigma))
            loops.append(loop)
    if not loops:
        return poses,[]
    return solve_graph(poses,edges,loops)


def solve_graph(poses,edges,loops,*,max_shift=.30):
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    # Every residual touches only its two end poses.
    pattern=lil_matrix((3*len(edges),3*(len(poses)-1)),dtype=int)
    for n,(i,j,_,_) in enumerate(edges):
        for index in (i,j):
            if index:
                pattern[3*n:3*n+3,3*(index-1):3*index]=1
    src,dst,measure,sigma=map(np.asarray,zip(*edges))
    def residual(x):
        p=np.vstack([poses[0],x.reshape(-1,3)])
        dx,dy,da=(p[dst]-p[src]).T
        c,s=np.cos(p[src,2]),np.sin(p[src,2])
        error=np.column_stack((c*dx+s*dy,c*dy-s*dx,da))-measure
        error[:,2]=(error[:,2]+np.pi)%(2*np.pi)-np.pi
        return (error/sigma).ravel()
    # Long odometry chains are ill-conditioned. Solve the inner sparse system
    # accurately without relaxing the acceptance checks on the resulting poses.
    fit=least_squares(residual,poses[1:].ravel(),jac_sparsity=pattern.tocsr(),
                      tr_options=dict(maxiter=5000,atol=1e-10,btol=1e-10),
                      loss="soft_l1",max_nfev=40)
    result=np.vstack([poses[0],fit.x.reshape(-1,3)])
    diff=result-poses
    if not fit.success:
        raise ValueError("位姿图优化未收敛，保留采样，未发布地图。")
    if (not np.isfinite(result).all()
            or np.any(np.linalg.norm(diff[:,:2],axis=1)>max_shift) or abs(diff[:,2]).max()>.16
            or np.max(np.abs(fit.fun))>4):
        raise ValueError("回环与里程计冲突，保留采样，未发布地图。")
    for loop in loops:
        i,j=loop["pair"]
        for name,path in (("before_m",poses),("after_m",result)):
            e=relative(path[j],path[i])-loop["relative"]
            loop[name]=round(float(np.linalg.norm(e[:2])),5)
    result[:,2]=(result[:,2]+np.pi)%(2*np.pi)-np.pi
    return result,loops


def write_sample(path,jpeg,raw,scans,excluded=(),parent=None):
    # No RGB, descriptors or raw point clouds in the shared run ZIP.
    data=dict(jpeg=np.frombuffer(jpeg,np.uint8),raw=raw,
              excluded=np.asarray(excluded,np.int32).reshape(-1,4))
    if parent is not None:
        data["anchor_sample"]=parent
    for i,(pose,floor,structure,hazard) in enumerate(scans):
        for name,value in zip(("pose","floor","structure","hazard"),(pose,floor,structure,hazard)):
            data[f"{name}{i}"]=value
    with path.with_suffix(".part").open("xb") as f:
        np.savez(f,**data)
    path.with_suffix(".part").replace(path)


class Survey:
    """Use only static paired observations. Do not mix disconnected odometry segments."""
    def __init__(self,folder,pool,*,live_map=False):
        from as2_agent.mapping import survey87
        from as2_agent.localization.record89 import Archive
        self.archive=Archive()
        self.folder=folder
        self.active=folder
        self.walk=None
        self.part=self.part_count=0
        self.independent=live_map and not (folder/"session.json").exists()
        self.pool=pool
        self.count=0
        self.scans=[]
        self.job=self.last=self.saved=self.origin=None
        self.states=[]
        self.link=None
        self.offset=np.zeros(3)
        self.journal=self.current=self.align=None
        self.relocating=False
        self.locator=self.alignment=self.parent=None
        self.moving_job=None
        self.next_hint=-math.inf
        self.retries=0
        self.local=None
        self.segment=0
        self.pending_count=0
        self.local_saved=None
        self.match_note=""
        if live_map:
            from as2_agent.mapping.survey_view87 import Journal
            self.journal=Journal(folder)
        if live_map and (folder/"session.json").exists():
            paths=survey87.source_files(folder)
            self.count=len(paths)
            if json.loads((folder/"session.json").read_text()).get("inherited")!=self.count:
                raise ValueError("续建副本数量不匹配，请重新选择原采样。")
            self.relocating=True
            self.job=pool.submit(self.journal.restore,paths)
        else:
            folder.mkdir(parents=True,mode=0o700)
            survey87.store(folder/"session.json",dict(calibration=parameters(),inherited=0))

    def show(self,phase):
        if self.journal:
            if self.independent and not self.relocating:
                self.journal.show(self.current,phase,self.walk,part=self.part+1,
                                  pending=self.part_count)
            else:
                self.journal.show(self.current,phase,self.local if self.relocating else None,
                                  self.match_note,self.pending_count)

    def save(self,journal,path,*args):
        write_sample(path,*args)
        if journal:
            journal.add(path)

    def stream_break(self):
        """A long outage can hide a robot reboot even with matching sensor clocks."""
        self.link=dict(ok=False,reason="STREAM_GAP")
        self.pause_for_anchor()

    def pause_for_anchor(self):
        """Never connect poses across a feedback gap. Only explicit resume seeks an anchor."""
        self.scans.clear()
        self.states.clear()
        self.last=self.origin=self.current=self.saved=None
        self.local=None
        if self.relocating:
            return True
        if self.independent:
            from as2_agent.mapping import survey87
            from as2_agent.mapping.survey_view87 import Journal
            self.walk=None
            self.part+=1
            self.part_count=0
            self.active=self.folder/f"part_{self.part:03d}"
            self.active.mkdir(mode=0o700)
            survey87.store(self.active/"session.json",dict(calibration=parameters(),inherited=0,
                           parent=self.folder.name,discontinuity=self.link))
            self.journal=Journal(self.active)
            self.offset=np.zeros(3)
            print(f"里程计中断，已独立采集第 {self.part+1} 段，结束后检查拼接。",self.link,flush=True)
            return True
        if not self.journal or not self.count:
            return False
        self.relocating=True
        self.parent=None
        print("里程计无法续接",self.link,"请就地停稳，程序将自动在已采地图中定位。",flush=True)
        return True

    def finish(self):
        self.archive.flush()
        if self.job is not None:
            self.job.result()
            self.job=None
        if self.align is not None:
            self.align.result()
            self.align=None

    def reference(self):
        # Only the single survey worker owns the cached reference index.
        from as2_agent.mapping.survey87 import SurveyLocator
        if self.locator is None:
            views=list(zip(self.journal.poses,self.journal.views.values()))
            self.locator=SurveyLocator(self.folder,views)
        return self.locator

    def locate_moving(self,segment,t,odom,raw):
        return self.reference().moving(segment,t,odom,raw)

    def moving_preview(self,pose,t):
        local=self.local
        if self.moving_job is not None and self.moving_job.done():
            segment,when,origin,hint,reason=self.moving_job.result()
            self.moving_job=None
            if segment==self.segment and 0<=t-when<=2.:
                local.hint=(when,origin,hint,reason)
        local.candidate=None
        if local.hint is not None:
            when,origin,hint,reason=local.hint
            if not 0<=t-when<=2.:
                local.hint=None
            elif hint is not None:
                local.candidate=compose(hint,relative(pose,origin))

    def locate_burst(self,pairs,station,pending):
        if pending is not None:
            from as2_agent.mapping import survey87
            path,scans=pending
            if not path.parent.exists():
                path.parent.mkdir(mode=0o700)
                survey87.store(path.parent/"session.json",dict(calibration=parameters(),
                    parent=self.folder.name,unregistered=True,inherited=0))
            jpeg,raw,boxes=pairs[-1]
            write_sample(path,jpeg,raw,scans,boxes)
            print("局部关键帧已保存，尚未并入旧图",path,flush=True)
        return self.reference().locate(pairs,station=station)

    def local_checkpoint(self,pose):
        if len(self.scans[0])!=4:
            return None
        prev=self.local_saved
        if prev is not None and math.dist(prev[:2],pose[:2])<.32 and abs(wrap(prev[2]-pose[2]))<.32:
            return None
        self.local_saved=pose.copy()
        scans=[(relative(p,self.local.origin),*layers) for p,*layers in self.scans]
        path=self.folder/f"local_{self.segment:03d}"/f"sample_{self.pending_count:04d}.npz"
        self.pending_count+=1
        return path,scans

    def reconnect(self,pose):
        if self.align is None:
            if len(self.burst)!=3 or not all(a<b for a,b in zip(self.stamps,self.stamps[1:])):
                self.scans.clear()
                return "WAIT_SCAN"
            station=(self.segment,self.scans[2][0])
            self.align=self.pool.submit(self.locate_burst,self.burst,station,self.local_checkpoint(pose))
            self.anchor_scan=self.scans[0]
            self.anchor_segment,self.anchor_pose=station
            self.anchor_t=self.burst_t
            return "AUTO_LOCATING"
        return "AUTO_LOCATING"

    def accept_alignment(self,pose,t):
        from as2_agent.mapping.survey87 import survey_link
        found,info=self.align.result()
        self.align=None
        if self.segment!=self.anchor_segment:
            self.alignment=dict(reason="SEGMENT_CHANGED")
            return "AUTO_RETRY"
        origin=self.anchor_pose
        stationary=(len(self.scans)==5 and self.scans[0] is self.anchor_scan
                    and math.dist(pose[:2],origin[:2])<=.025 and abs(wrap(pose[2]-origin[2]))<=.025)
        if stationary:
            self.scans.clear()
        self.alignment=info
        if found is None:
            self.retries+=1
            self.match_note=info.get("multi",{}).get("reason",info["reason"])
            if self.retries==1 or self.retries%10==0:
                print("自动定位尚未确认",info["reason"],"将继续重试。可在已采区域内换个视角停稳，无需复现旧照片。",flush=True)
            return "AUTO_RETRY"
        if not stationary:
            # Pose is for the middle scan, not the time the worker finished.
            rows=[v for v in self.states if self.anchor_t<=v["t"]<=t]
            self.link=survey_link(rows,origin,pose)
            if not self.link["ok"]:
                self.alignment=dict(info,reason="ODOM_UNVERIFIED")
                return "AUTO_RETRY"
            info["propagated_s"]=round(t-self.anchor_t,3)
        self.scans.clear()
        self.origin=origin.copy()
        self.saved=origin.copy()
        self.offset=found
        self.parent=info["anchor"]
        self.relocating=False
        self.current=compose(found,relative(pose,origin))
        self.local=None
        self.match_note=""
        self.locator=None
        self.retries=0
        print(f"自动续建对齐通过，{info['source']}，关联关键帧 {self.parent+1}。请换到下一站采集。",flush=True)
        return "ALIGNED"

    def feed(self,r,g,pair,feedback):
        from as2_agent.mapping.survey87 import survey_continuity
        self.link=self.alignment=None
        for row in feedback:
            if not self.states or row["t"]>self.states[-1]["t"]:
                self.states.append(row)
        self.states=self.states[-160:]
        if g is None or not g.diag.get("registered") or not g.diag.get("map47"):
            self.scans.clear()
            return "WAIT_SCAN"
        meta=g.diag
        pose=np.asarray(meta["odom30"],float)
        t=meta["state_t"]
        # A delayed inference can pair a past scan with the *latest* state.
        # Ignore that observation and check the next one against the last
        # usable scan. Never move the odometry origin to the delayed pair.
        if "survey_rx" in r and not abs(t-r["survey_rx"])<=.15:
            self.scans.clear()
            self.link=dict(reason="STATE_SCAN_SKEW",skew_ms=round(1000*(t-r["survey_rx"]),2))
            return "WAIT_STATE"
        stamp=meta["scan_ns"]
        epoch=meta["map47"]["epoch"]
        if pose.shape!=(3,) or not np.isfinite(pose).all():
            self.link=dict(ok=False,reason="BAD_POSE")
            return "ODOM_BREAK"
        if self.last is not None:
            old,prev,ns,k=self.last
            dt=(stamp-ns)*1e-9
            if self.origin is None:
                if self.relocating and (not 0<dt<=2.5 or t<prev or abs(t-prev-dt)>.15
                        or math.dist(pose[:2],old[:2])>1.5*dt+.05
                        or abs(wrap(pose[2]-old[2]))>3*dt+.08):
                    self.local=None
                    self.scans.clear()
                if epoch!=k or not 0<dt<=.2 or t<=prev or abs(t-prev-dt)>.15:
                    self.scans.clear()
            elif 0<dt<=.2 and t==prev and np.array_equal(pose,old):
                # A second scan may share a single feedback row. Do not use
                # it as a fresh sample or advance the original clock anchor.
                self.scans.clear()
                return "WAIT_STATE"
            elif not 0<dt<=2.5 or t<=prev or abs(t-prev-dt)>.15:
                self.link=dict(ok=False,reason="SCAN_CLOCK",dt=dt,state_dt=t-prev)
                return "ODOM_BREAK"
            elif (epoch!=k or dt>.20 or abs(wrap(pose[2]-old[2]))>.10 or math.dist(pose[:2],old[:2])>.10):
                self.link=survey_continuity(self.states,prev,t,old,pose)
                self.link["map_reset"]=meta["map47"].get("reset")
                if not self.link["ok"]:
                    return "ODOM_BREAK"
                self.scans.clear()
        self.last=(pose.copy(),t,stamp,epoch)
        if self.independent and not self.relocating and self.origin is None:
            self.origin=pose.copy()
        if self.independent and not self.relocating:
            from as2_agent.mapping.survey_view87 import LocalTrack
            if self.walk is None:
                self.walk=LocalTrack()
            self.walk.update(pose,r.get("map17"),t)
        if self.relocating:
            if self.local is None:
                from as2_agent.mapping.survey_view87 import LocalTrack
                self.segment+=1
                self.local=LocalTrack()
                self.next_hint=-math.inf
                self.local_saved=None
                self.pending_count=0
                self.match_note=""
            self.local.update(pose,r.get("map17"),t)
            self.moving_preview(pose,t)
            if self.align is not None and self.align.done():
                return self.accept_alignment(pose,t)
        if self.origin is not None:
            self.current=compose(self.offset,relative(pose,self.origin))
        if self.job is not None and self.job.done():
            self.finish()
        boxes=r.get("survey_boxes",())
        if len(boxes)!=r.get("detector_count",0):
            self.scans.clear()
            return "WAIT_CLEAR"
        speed=np.linalg.norm(g.twist[:2])
        turn=abs(g.twist[2])
        if speed>.035 or turn>.045:
            self.scans.clear()
            # Online resume probes are independent of the private offline archive.
            if (self.relocating and self.job is None and self.align is None
                    and self.moving_job is None and t>=self.next_hint
                    and speed<=.60 and turn<=.45 and not boxes and pair
                    and pair[1] is not None and 0<=r.get("gap_ms",999)<=50):
                self.next_hint=t+1.
                self.moving_job=self.pool.submit(self.locate_moving,self.segment,t,
                                                  pose.copy(),np.asarray(pair[1],np.float32).copy())
            if self.relocating and self.align is not None:
                return "AUTO_LOCATING"
            if self.relocating and (self.moving_job is not None or self.local.hint is not None):
                return "MOVING_MATCH"
            return "WAIT_STILL"
        if (not np.isfinite(g.twist).all() or not pair or not pair[0] or pair[1] is None
                or not 0<=r.get("gap_ms",999)<=50):
            self.scans.clear()
            return "WAIT_STILL"
        if self.job is not None:
            return "LOADING" if self.relocating else "SAVING"
        if self.saved is not None and math.dist(self.saved[:2],pose[:2])<.32 and abs(wrap(self.saved[2]-pose[2]))<.32:
            self.scans.clear()
            return "SAVED"
        if self.scans and (math.dist(pose[:2],self.scans[0][0][:2])>.025
                           or abs(wrap(pose[2]-self.scans[0][0][2]))>.025):
            self.scans.clear()
        if self.relocating:
            # Collect three independent observations within the same quiet
            # five-scan window. Keep polling without growing the buffer.
            if len(self.scans)<5:
                if not self.scans:
                    self.burst,self.stamps=[],[]
                if len(self.scans)==2:
                    self.burst_t=t
                if len(self.scans)%2==0:
                    self.stamps.append(pair[3])
                    self.burst.append((bytes(pair[0]),np.asarray(pair[1],np.float32).copy(),boxes))
                self.scans.append(self.observation(r,g,pose,boxes))
            return "SAMPLING" if len(self.scans)<5 else self.reconnect(pose)
        self.scans.append(self.observation(r,g,pose,boxes))
        if len(self.scans)<5:
            return "SAMPLING"
        if self.origin is None:
            self.origin=pose.copy()
        scans=[(compose(self.offset,relative(p,self.origin)),*layers) for p,*layers in self.scans]
        index=self.part_count if self.independent else self.count
        self.job=self.pool.submit(self.save,self.journal,self.active/f"sample_{index:04d}.npz",
                                  bytes(pair[0]),np.asarray(pair[1],np.float32).copy(),scans,boxes,self.parent)
        self.part_count+=1
        self.parent=None
        self.count+=1
        self.saved=pose.copy()
        self.scans.clear()
        print(f"采集关键帧 {self.count}，相对起点 {np.round(scans[-1][0],2).tolist()}。",flush=True)
        return "SAVING"

    @staticmethod
    def observation(r,g,pose,boxes):
        if "map17" not in r:
            return (pose.copy(),)
        grid=r["map17"]
        hazard=np.vstack([np.asarray(grid[name],int).reshape(-1,2)
                          for name in ("occ","weak","drops","distant63")])
        # Exclude people from structural votes, but retain the hazard layer.
        structure=EMPTY if boxes else np.asarray(g.place_features).copy()
        return (pose.copy(),np.asarray(grid["floor50"]).copy(),structure,hazard)


def read_sample(path,*,geometry=False):
    with np.load(path,allow_pickle=False) as data:
        scans=[tuple(data[f"{name}{i}"] for name in ("pose","floor","structure","hazard"))
               for i in range(5)]
        frame=extract(cv2.imdecode(data["jpeg"],cv2.IMREAD_COLOR),data["raw"],data["excluded"])
        if "anchor_sample" in data:
            frame["anchor_sample"]=int(data["anchor_sample"])
        if geometry:
            from as2_agent.mapping import survey87
            survey87.scan(frame,data["raw"],data["excluded"])
    return scans,frame


def build(folder,*,refine_static=True,archive=None,trajectory=None):
    """Offline survey reconstruction. Hold out the last keyframe as a blind query."""
    samples=sorted(folder.glob("sample_*.npz"))
    if len(samples)<3:
        raise ValueError("不足 3 个静止关键帧，未生成地图。")
    refs=[]
    from as2_agent.mapping import survey87
    from as2_agent.mapping import survey_view87
    coverage=survey87.Coverage()
    frames=[]
    training=[read_sample(path,geometry=True) for path in samples[:-1]]
    poses=np.array([scans[-1][0] for scans,_ in training],float)
    views={i:f for i,(_,f) in enumerate(training) if len(f["xyz"])>=20}
    corrected,loops=(refine(poses,{i:f for i,(_,f) in enumerate(training)})
                     if refine_static else (poses,[]))
    for i,(scans,frame) in enumerate(training):
        pose=corrected[i]
        coverage.add([(compose(pose,relative(p,poses[i])),*layers) for p,*layers in scans])
        if i not in views:
            continue
        ref=dict(desc=frame["desc"],xyz=world_points(frame["xyz"],pose))
        out=folder/f"ref_{len(refs):04d}.npz"
        np.savez(out,**ref)
        frames.append(dict(sample=i,pose=pose.tolist(),odom=poses[i].tolist(),features=len(ref["desc"]),
                           sample_digest=hashlib.sha256(samples[i].read_bytes()).hexdigest(),
                           digest=hashlib.sha256(out.read_bytes()).hexdigest()))
        refs.append(ref)
    if len(refs)<2:
        raise ValueError("有效视觉和雷达参考帧不足，未生成可定位地图。")
    rows=coverage.rows
    if not len(rows):
        raise ValueError("没有有效建图观测。")
    scans,frame=read_sample(samples[-1])
    pose=scans[-1][0]
    from as2_agent.localization import lidar86
    index=lidar86.index_for(folder,dict(frames=frames))
    places=None
    with np.load(samples[-1],allow_pickle=False) as data:
        test,result=index.fused(localize(refs,frame),lidar86.cloud(data["raw"]))
        if archive is not None and archive.moving:
            from as2_agent.localization import place91
            from as2_agent.localization import vision89
            places=archive.save(folder,trajectory,digest(rows))
            bank=place91.load(folder,dict(places91=places,revision=digest(rows)))
            candidate,diag=bank.query([vision89.features(data)])
            previous=test
            test=place91.combine(test,[(test,result)],candidate,diag)
            result.update(places91=diag,baseline_reason=result["reason"])
            if previous is None and test is not None:
                result.update(reason="MATCH",source="PLACES91")
            elif previous is not None and test is None:
                result.update(reason=diag["reason"])
                result.pop("source",None)
    result.update(odom=pose.tolist(),pose=None if test is None else test.tolist(),
                  consistent=test is not None and close(test,pose))
    if test is not None:
        result.update(delta_m=round(math.dist(test[:2],pose[:2]),4),
                      delta_deg=round(math.degrees(abs(wrap(test[2]-pose[2]))),2))
    metrics=quality(rows)
    atomic(folder/"current.npz",rows)
    render(folder/"current.png",rows)
    meta=dict(version=86,revision=digest(rows),frames=frames,holdout=result,
              calibration=parameters(),candidate_only=True,loops=loops,**metrics)
    if places:
        meta["places91"]=places
    meta["joins"]=[[v["anchor_sample"],i] for i,(_,v) in enumerate(training) if "anchor_sample" in v]
    meta["coverage"]=survey_view87.report(folder,coverage,poses,corrected,meta)
    survey87.store(folder/"survey.json",meta)
    from as2_agent.inspection import semantic85
    semantic85.render(folder,folder/"zones.html")
    return meta


class StreamWatch:
    """Read-only survey diagnostics. Measure deltas since the last poll, not file presence."""
    def __init__(self,folder):
        self.cloud=folder/"cloud.jsonl"
        self.last=self.due=self.snapshot=self.code=None

    def received(self,now):
        gap=now-self.last if self.last is not None and now-self.last>=1. else None
        self.last,self.due=now,now+1.
        self.snapshot=self.code=None
        return gap

    def check(self,now,counters):
        if self.due is None or now<self.due:
            return None
        self.due=now+1.
        carrier,rx=counters()
        try:
            size=self.cloud.stat().st_size
        except OSError:
            size=None
        prev=self.snapshot
        self.snapshot=(rx,size)
        if carrier==0:
            return "LINK_DOWN","网线链路断开，请检查接口和机器狗供电。"
        if prev is None:
            return "PAIR_GAP","相机和雷达配对暂停，正在检查收包。"
        if rx is not None and rx==prev[0] and size==prev[1]:
            return "NO_NETWORK_RX","网卡收包计数未增长，请检查有线网络和网卡驱动。"
        if size==prev[1]:
            return "NO_LIDAR","雷达记录未增长，请检查雷达数据流。"
        return "NO_RGB_PAIR","有新雷达记录，未取得新的相机配对帧。"


def startup_status(folder,rx_delta,carrier):
    """Only called while waiting for the first synchronized survey observation."""
    def received(name):
        try:
            return (folder/name).stat().st_size>0
        except OSError:
            return False
    if carrier==0:
        return "LINK_DOWN","有线链路未接通，请检查网线和机器狗供电。"
    if rx_delta==0 and not received("cloud.jsonl"):
        return "NO_NETWORK_RX","网卡收到 0 个包，请检查有线网络和驱动。"
    if not received("cloud.jsonl"):
        return "NO_LIDAR","未收到雷达数据，请检查网卡、DDS 域和雷达发布状态。"
    if not received("camera.jsonl"):
        return "NO_RGB_REQUEST","已有雷达记录，尚无相机请求结果。"
    return "NO_RGB_PAIR","已有雷达和相机记录，尚无有效配对帧。"


def survey(args):
    import os,subprocess,sys,tempfile,uuid
    if not sys.stdin.isatty():
        raise ValueError("请在本机交互终端执行建图。")
    token=uuid.uuid4().hex
    folder=HOME/f"survey_{token}"
    if args.resume:
        from as2_agent.mapping import survey87
        n=survey87.fork(args.resume,folder)
        print(f"已复制 {n} 个关键帧。无需重走原路线。在能看到旧图地标的不同位置停稳，程序自动联合匹配。")
        print("LOCAL 窗口显示本段里程计位置。右上角为旧图，对齐后切换到 SURVEY。")
    else:
        print("独立建图，行走中持续记录，断流后分段建图。不加载公共底图。")
    print("只读建图，原图和配对点云仅保存在本机",folder,flush=True)
    if not args.resume:
        print("行走中按位移和转角抽存相机原图及原生雷达包，保存在本机各段的 motion89 目录。")
    print("正常行走即可建图。在路口和设备旁停稳补采定位参考。重访已采区域检查回环，最后留一个熟悉视角，存档后按 Q。",flush=True)
    cmd=["bash","follow.sh","--preview","--mission","station","--station-mode","survey",
         "--command","SURVEY","--mission-id",token,"--map-name","lab","--leg-filter",
         "--corner-review","--width","720","--imgsz","640","--auto-search","--search-step",
         "--interface",args.interface,"--domain",str(args.domain)]
    with tempfile.TemporaryDirectory(prefix="as2-lab-",dir="/dev/shm") as tmp:
        env=dict(os.environ,AS2_LAB_SCRATCH=tmp,AS2_SURVEY_ID=token)
        child=subprocess.run(cmd,cwd=ROOT,env=env)
    report=ROOT/"runs"/("AS2_R6_63_mission_"+token)/"report"/"summary.json"
    if not report.is_file():
        raise ValueError("采集进程未生成报告，已存档的关键帧保留。")
    data=json.loads(report.read_text())
    capture=data.get("capture",{})
    if (data.get("processed")==0 and not capture.get("problem")
            and capture.get("duration_s",0)>=3):
        reason,message=startup_status(report.parent,capture.get("counters_delta",{}).get("rx_packets"),
                                      data.get("network",{}).get("carrier"))
        raise ValueError(f"{reason}  {message} 本轮新增 0 帧，原始采样保留。")
    if child.returncode:
        raise ValueError("采集进程异常，原始数据保留，未生成地图。")
    job=data["mission78"]
    for segment in sorted(folder.glob("local_*")):
        count=len(list(segment.glob("sample_*.npz")))
        if count:
            print(f"独立局部采样共 {count} 帧，未直接并入旧图",segment)
    if not data["preview"] or job["operation"]!="survey" or job["outcome"]!="CAPTURE_ENDED":
        raise ValueError(f"建图中断 {job['outcome']}，未合并可能不连续的记录。")
    if not args.resume:
        from as2_agent.mapping import submaps88
        submaps88.rebuild(folder,report.parent/"trace.jsonl")
        return
    if args.resume and job["samples"]<n+2:
        raise ValueError("续建需要新增至少一个建图帧和一个留出帧，原图未改动。")
    summary(folder,build(folder))


def summary(folder,meta):
    print("覆盖与回环报告",folder/"index.html")
    print("本图区域标记草稿",folder/"zones.html","仅供离线核对，不会覆盖公共地图。")
    for note in meta["coverage"]["notes"]:
        print("提示",note)
    print("独立候选地图",folder,"参考帧",len(meta["frames"]),"结构格",meta["structural"])
    print("初步净空连通区",meta["connected_areas"],"最大连通区面积（平方米）",meta["largest_clear_m2"])
    print("双向匹配通过的回环约束",len(meta["loops"]))
    print("末帧留出检查",meta["holdout"])
    print("原实验室地图未改动。请用 --lab relocalize 从不同起点独立核验。")


def survey_folder(args):
    if args.folder is None:
        files=list(HOME.glob("survey_*/survey.json"))
        files.extend(p for p in HOME.glob("atlas_*/reference/survey.json")
                     if (p.parent.parent/"atlas.json").is_file())
        if not files:
            raise ValueError("没有已完成的候选地图，请先执行 --lab survey。")
        return max(files,key=lambda p:p.stat().st_mtime_ns).parent
    if (args.folder/"atlas.json").is_file():
        return args.folder/"reference"
    return args.folder


def replay_pairs(output,revision):
    original=json.loads((output/"relocalize.json").read_text())
    if original.get("revision")!=revision:
        raise ValueError("本次采样与候选地图版本不一致。")
    frames=[]
    last=0
    for i in range(3):
        with np.load(output/f"pair_{i}.npz",allow_pickle=False) as pair:
            stamp=int(pair["stamp_ns"])
            if stamp<=last or not 0<=float(pair["gap_ms"])<=50:
                raise ValueError("采样重复、时间顺序异常或相机雷达不同步。")
            last=stamp
            frame=dict(image=cv2.imdecode(pair["jpeg"],cv2.IMREAD_COLOR),points=pair["raw"])
            if "excluded" in pair:
                frame["excluded"]=pair["excluded"].tolist()
            frames.append(frame)
    return frames


def capture_query(args,folder,*,title="全局重定位"):
    from as2_agent.agent.vision import VideoTools
    from as2_agent.inspection import finder85
    import tempfile
    print("只读"+title,"停稳后按空格采集。",flush=True)
    output=Path(tempfile.mkdtemp(prefix="query_",dir=folder))
    print("三帧相机原图和点云保存在本机",output,flush=True)
    video=VideoTools("as2",output,.3,3,interface=args.interface,domain=args.domain)
    try:
        frames=finder85.capture(video,"SURVEY",title)
    finally:
        video.close()
    for i,f in enumerate(frames):
        np.savez(output/f"pair_{i}.npz",jpeg=np.frombuffer(f["jpeg"],np.uint8),
                 raw=f["points"],stamp_ns=f["sensor_time"],gap_ms=f["pair"]["gap_ms"],
                 captured_at=f["captured_at"])
    return output,frames


def estimate_frames(folder,frames,meta,refs,queries=None,*,indexes=None):
    from as2_agent.localization import lidar86
    from as2_agent.localization import place91
    from as2_agent.localization import vision89
    from as2_agent.mapping import fusion92
    index=lidar86.index_for(folder,meta) if indexes is None else indexes[0]
    places=place91.load(folder,meta)
    results=[]
    scans=[]
    for i,f in enumerate(frames,1):
        vision=localize(refs,extract(f["image"],f["points"],f.get("excluded",())))
        scans.append(lidar86.cloud(f["points"]))
        result=index.fused(vision,scans[-1])
        results.append(result)
        info=result[1]
        laser=info["lidar"]
        print(f"第 {i} 帧  视觉 {vision[1]['reason']}  雷达 {laser.get('raw_reason',laser['reason'])}"
              f"  联合结果 {info.get('source',info['reason'])}",
              "视觉消歧通过" if laser.get("resolved_by") else "")
    pose=consistent_query(results)
    burst=extended=None
    if pose is None:
        pose,burst=index.recheck_burst(results,scans)
        if pose is not None:
            print("整组复核通过。",burst["visual_fixes"],"帧视觉位姿一致，三帧雷达均支持该位置。")
        elif lidar86.can_extend(results):
            print("近场候选未确认，使用 9 米参考点云做三维配准。")
            wider=lidar86.index_for(folder,meta,radius=lidar86.EXT_RADIUS) if indexes is None else indexes[1]
            pose,extended=lidar86.extended_result([
                wider.extended_fix(lidar86.cloud(f["points"],radius=lidar86.EXT_RADIUS))
                for f in frames])
            for number,row in enumerate(extended["frames"],1):
                print(f"第 {number} 帧  {row['search_m']:g} 米扫描匹配 9 米参考图  {row['reason']}")
            print("扩展范围三帧复核",extended["reason"])
        else:
            print("整组复核未通过",burst["reason"])
    review=fusion=None
    if places is not None:
        if queries is None:
            queries=[vision89.features(dict(image=f["image"],raw=f["points"],excluded=f.get("excluded",[]))) for f in frames]
        if "fusion92" in meta:
            report=fusion92.verify_manifest(folder,meta)
            proposed,review=fusion92.burst(places,queries,folder=folder,meta=meta)
            if review.get("isolated_count"):
                print("三帧复核保留匹配",review["stable_count"],"排除未重复的匹配",review["isolated_count"],
                      "其中位置冲突",review["isolated_conflicts"])
            if review.get("method")=="WIDE_ICP":
                print("视觉引导的 9 米点云配准通过，三帧均由不同位置的参考视角支持。")
            secondary=None
            fusion=dict(primary=None if pose is None else pose.tolist(),
                        local=None if proposed is None else proposed.tolist())
            if proposed is None and pose is None and review["reason"]!="AMBIGUOUS_POSE":
                donor=folder.parent.parent/report["donor"]/"reference"
                if (donor.parent.parent==folder.parent.parent and (donor/"survey.json").is_file()
                        and hashlib.sha256((donor/"survey.json").read_bytes()).hexdigest()==report["donor_hash"]):
                    print("主图尚未定位，复核补充图。仅在已对齐范围内换算坐标。")
                    other=json.loads((donor/"survey.json").read_text())
                    if "fusion92" in other:
                        raise ValueError("不支持链式地图转移")
                    native,_=estimate_frames(donor,frames,other,load(donor),queries)
                    secondary=fusion92.local_transfer(native,report)
                    fusion.update(donor_pose=None if native is None else native.tolist(),
                                  transferred=None if secondary is None else secondary.tolist())
                    if native is not None and secondary is None:
                        print("补充图可定位，但当前位置缺少可靠的跨图对应，未转入主图。")
                else:
                    fusion.update(donor_error="MISSING_OR_CHANGED")
            pose,status=fusion92.combine(pose,results,proposed,review,secondary)
            fusion.update(reason=status,**fusion92.evidence(pose,review,extended,secondary))
            label={"PRIMARY":"主图匹配","LOCAL_TRANSFER":"补充图局部换算",
                   "MULTI_REFERENCE":"多个参考视角支持","SINGLE_REFERENCE":"单个参考视角，需换角度复测",
                   "UNRESOLVED":"未确认"}[fusion["kind"]]
            print("主图融合复核",status,label,"图像候选",len(review["image"]),"雷达候选",len(review["scan"]))
            if fusion["rejected_delta_m"] is not None and fusion["rejected_delta_m"]>.15:
                print("另有未通过高度复核的雷达候选，与当前位置相差",fusion["rejected_delta_m"],"米。请复测。")
        else:
            proposed,review=places.query(queries)
            pose=place91.combine(pose,results,proposed,review)
        if fusion is None:
            print("行走参考库联合复核",review["reason"],"候选视角",len(review["retrieved"]),
                  "支持帧数",review.get("support_frames",0))
    record=dict(candidate_only=True,revision=meta["revision"],burst=burst,extended=extended,fusion92=fusion,
                places91=review,
                calibration_verified=parameters()["verified"],pose=None if pose is None else pose.tolist(),
                results=[dict(info,pose=p.tolist() if p is not None else None) for p,info in results])
    return pose,record


def relocalize(args):
    import time
    from types import SimpleNamespace
    replay=getattr(args,"replay",None)
    against=getattr(args,"against",None)
    if against is not None and not replay:
        raise ValueError("跨图验证仅支持离线回放")
    source=replay.resolve().parent if replay else survey_folder(args)
    if replay and source.name.startswith("track_") and not (source/"survey.json").exists():
        source=source.parent
    folder=survey_folder(SimpleNamespace(folder=against.resolve())) if against else source
    refs=load(folder)
    meta=json.loads((folder/"survey.json").read_text())
    if replay:
        print("离线回放，不连接设备。")
        output=replay.resolve()
        original=json.loads((source/"survey.json").read_text())
        if against:
            load(source)
            output=folder/"checks92"/(source.parent.name+"_"+replay.resolve().name)
            output.mkdir(mode=0o700,parents=True,exist_ok=True)
        frames=replay_pairs(replay.resolve(),original["revision"])
    else:
        output,frames=capture_query(args,folder)
    start=time.monotonic()
    from as2_agent.localization import zone96
    zone=getattr(args,"zone",None)
    if zone:
        pose,record=zone96.localize(folder,frames,meta,zone,atlas_retry_enabled=True)
    else:
        pose,record=estimate_frames(folder,frames,meta,refs)
        if pose is None:
            pose,record=zone96.global_retry(folder,frames,meta,record)
        if pose is None and meta.get("source")=="GLIM99":
            from as2_agent.localization import fine99
            if replay and original["calibration"]!=meta["calibration"]:
                raise ValueError("采样和候选地图的投影参数不一致")
            pose,record=fine99.retry(folder,frames,meta,record)
    record.update(replay=bool(replay),processing_s=round(time.monotonic()-start,4))
    if "fusion92" in meta:
        record.update(fusion_revision=meta["fusion92"]["sha256"])
    if replay:
        record.update(source_revision=original["revision"],query=replay.resolve().name)
    path=output/((f"replay_{zone}.json" if zone else "replay.json") if replay else "relocalize.json")
    path.write_text(json.dumps(record,allow_nan=False,indent=2))
    print("重定位报告",path)
    if pose is None:
        if record.get("fine99",{}).get("axis_review"):
            raise ValueError("沿一个方向位置不确定。可换一个能同时看到墙面和门框或墙角的视角复测。")
        raise ValueError("匹配不足、位置不一致或传感器冲突，未确认位置。")
    print("候选图中的位置（米、米、度）",np.round([*pose[:2],math.degrees(pose[2])],3).tolist(),
          "未写入巡检站位。")
    if meta.get("source")=="GLIM99" and (folder/"grid.png").is_file():
        from as2_agent.mapping import passage99
        passage99.plot_pose(folder,output,pose,meta["revision"])
