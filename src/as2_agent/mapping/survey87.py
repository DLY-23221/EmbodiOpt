"""Stationary survey checkpoints and loop measurements. No motion or map promotion."""
import hashlib
import json
import math
import shutil
import uuid

import cv2
import numpy as np
from scipy.spatial import cKDTree

from as2_agent.localization import map86 as m
from as2_agent.localization import lidar86 as lidar


def survey_link(rows,start,end):
    """Read-only manual survey. Never authorizes motion or carries a local grid."""
    from as2_agent.inspection.station85 import feedback_chain
    from limits6 import XY_WIRE_LIMIT
    diag=dict(ok=False,reason="FEEDBACK_CHAIN",states=len(rows))
    if not feedback_chain(rows,start,end):
        return diag
    xy=np.array([s["position"][:2] for s in rows])
    dt=np.diff([s["source_ns"] for s in rows])*1e-9
    delta=np.diff(xy,axis=0)
    step=np.linalg.norm(delta,axis=1)
    diag.update(max_step_m=round(float(step.max()),5),distance_m=round(math.dist(start[:2],end[:2]),5))
    if abs(dt.sum()-(rows[-1]["t"]-rows[0]["t"]))>.055:
        return dict(diag,reason="STATE_CLOCK")
    if np.any(step>XY_WIRE_LIMIT*dt+.010):
        return dict(diag,reason="STEP_JUMP")
    if step.max()<=.055 and np.linalg.norm(xy-xy[0],axis=1).max()<=.055:
        return dict(diag,ok=True,reason="TURN")
    # A sustained pivot may move the body centre slightly. The gyro and
    # every state transition have already passed feedback_chain above.
    if (abs(m.wrap(end[2]-start[2]))>.5 and step.max()<=.015
            and np.linalg.norm(xy-xy[0],axis=1).max()<=.10
            and max(s["speed"] for s in rows)<.35):
        return dict(diag,ok=True,reason="TURN")
    try:
        velocity=np.array([m.rot(s["heading"])@np.asarray(s["velocity"][:2],float) for s in rows])
    except (ValueError,TypeError,KeyError,IndexError):
        return dict(diag,reason="BAD_VELOCITY")
    if not np.isfinite(velocity).all() or not np.allclose(
            np.linalg.norm(velocity,axis=1),[s["speed"] for s in rows],atol=.001):
        return dict(diag,reason="BAD_VELOCITY")
    # Allow velocity sampling at either endpoint or the midpoint. Require
    # one convention to fit all steps and the total displacement together.
    choices=np.array([velocity[:-1],(velocity[:-1]+velocity[1:])*.5,velocity[1:]])
    error=delta-choices*dt[:,None]
    residual=np.maximum(np.linalg.norm(error,axis=2).max(axis=1),
                        np.linalg.norm(error.sum(axis=1),axis=1))
    best=int(np.argmin(residual))
    diag.update(error_m=round(float(residual[best]),5),velocity_sample=("START","MEAN","END")[best])
    if residual[best]>.025:
        return dict(diag,reason="VELOCITY_CONFLICT")
    return dict(diag,ok=True,reason="WALK")


TREND_MAX_S = 1.0  # Read-only survey fallback after a rejected velocity check.


def survey_continuity(history,prev,t,start,end):
    """Check one read-only survey interval, then resolve short gait transients.

    Only applies within one feedback stream, never to a motion command, a
    cross-session pose or a discontinuity in device time.
    """
    from as2_agent.inspection.station85 import feedback_chain
    from limits6 import XY_WIRE_LIMIT
    link=[v for v in history if prev<=v["t"]<=t]
    if not link or link[0]["t"]!=prev or link[-1]["t"]!=t:
        return dict(ok=False,reason="MISSING_ENDPOINT",states=len(link))
    strict=survey_link(link,start,end)
    if strict["reason"] not in ("VELOCITY_CONFLICT","STEP_JUMP") or t-prev>TREND_MAX_S:
        return strict
    # A fast turn can suppress several scans without interrupting the
    # 20 Hz odometry. For long intervals check the ENTIRE missing span.
    # Never use the last half second to certify an earlier jump.
    extended=t-prev>.50
    if extended and strict["reason"]!="VELOCITY_CONFLICT":
        return strict
    rows=link if extended else [v for v in history if t-.525<=v["t"]<=t]
    if len(rows)<8 or t-rows[0]["t"]<.40:
        return strict
    origin=[*rows[0]["position"][:2],rows[0]["heading"]]
    if not feedback_chain(rows,origin,end):
        return strict
    times=np.array([v["source_ns"] for v in rows],np.int64)
    seconds=(times-times[0])*1e-9
    dt=np.diff(seconds)
    if abs(seconds[-1]-(t-rows[0]["t"]))>.055 or dt.max()>.08:
        return strict
    xy=np.array([v["position"][:2] for v in rows])
    try:
        velocity=np.array([m.rot(v["heading"])@np.asarray(v["velocity"][:2],float) for v in rows])
    except (KeyError,TypeError,ValueError):
        return strict
    if not np.allclose(np.linalg.norm(velocity,axis=1),[v["speed"] for v in rows],atol=.001):
        return strict
    # Require smooth progress over the whole window, even when instantaneous
    # gait velocities reverse. Reject a jump at rest or an opposing track.
    delta=xy[-1]-xy[0]
    travel=np.linalg.norm(delta)
    increments=(velocity[:-1]+velocity[1:])*.5*dt[:,None]
    prediction=increments.sum(axis=0)
    distance=np.linalg.norm(prediction)
    if not (.08<=travel<=XY_WIRE_LIMIT*seconds[-1] and .4*travel<=distance<=1.6*travel
            and prediction@delta>=.95*distance*travel):
        return strict
    if extended:
        # Bound both single-step disagreement and accumulated drift. A
        # later correction must not hide a transient jump early in the gap.
        err=np.diff(xy,axis=0)-increments
        if (np.linalg.norm(err,axis=1).max()>.025 or
                np.linalg.norm(np.cumsum(err,axis=0),axis=1).max()>min(.08,.30*travel)):
            return strict
    residual=xy-xy[0]-seconds[:,None]/seconds[-1]*delta
    if (np.linalg.norm(residual,axis=1).max()>.08 or
            np.any(np.linalg.norm(np.diff(xy,axis=0),axis=1)>XY_WIRE_LIMIT*dt+.04)):
        return strict
    return dict(ok=True,reason="WALK_TREND",states=len(rows),interval=strict,
                span_s=round(float(seconds[-1]),4),full_span=extended,
                displacement_m=round(float(travel),4),integrated_m=round(float(distance),4))


def store(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(path)


def source_files(folder):
    paths = sorted(folder.glob("sample_*.npz"))
    if not paths or any(p.name != f"sample_{i:04d}.npz" for i,p in enumerate(paths)):
        raise ValueError("采样为空或编号不连续，无法续建。")
    meta = folder/"survey.json"
    if not meta.exists():
        meta = folder/"session.json"
    if not meta.exists() or json.loads(meta.read_text()).get("calibration") != m.parameters():
        raise ValueError("未能核实原采样的标定参数，无法续建。")
    return paths


def fork(source, dest):
    """Copy closed files only. Never copy old reference poses, queries or derived maps."""
    if str(source) == "latest":
        raw=(p for p in m.HOME.glob("survey_*/sample_*.npz")
             if (p.parent/"session.json").exists() or (p.parent/"survey.json").exists())
        dense=(p for p in m.HOME.glob("atlas_*/reference/survey.json")
               if (p.parent.parent/"atlas.json").exists())
        from itertools import chain
        eligible=chain(raw,dense)
        last = max(eligible, key=lambda p:(p.stat().st_mtime_ns,p.name=="survey.json"), default=None)
        if last is None:
            raise ValueError("没有可以续建的采样。")
        source = last.parent
    if (source/"atlas.json").is_file():
        source=source/"reference"
        if not (source/"survey.json").exists():
            raise ValueError("本图缺少已建好的定位参考库，无法续建。")
    paths = source_files(source)
    checks = {}
    if (source/"survey.json").exists():
        meta = json.loads((source/"survey.json").read_text())
        checks = {f["sample"]:f["sample_digest"] for f in meta["frames"] if "sample_digest" in f}
    dest.mkdir(mode=0o700, parents=True)
    for i,path in enumerate(paths):
        tmp = dest/(path.stem+".part")
        shutil.copyfile(path,tmp)
        if i in checks and hashlib.sha256(tmp.read_bytes()).hexdigest()!=checks[i]:
            raise ValueError("原采样文件已改变，停止复制。")
        with np.load(tmp,allow_pickle=False) as f:
            if f["pose4"].shape!=(3,) or not np.isfinite(f["pose4"]).all():
                raise ValueError("原采样的里程计数据损坏。")
        tmp.replace(dest/path.name)
    store(dest/"session.json",dict(parent=source.name,inherited=len(paths),calibration=m.parameters()))
    return len(paths)


def rebuild(source):
    from as2_agent.mapping import submaps88
    trace=submaps88.trace_for(source)
    if trace is not None:
        return submaps88.rebuild(source,trace)
    dest = m.HOME/("rebuild_"+uuid.uuid4().hex)
    fork(source,dest)
    m.summary(dest,m.build(dest))
    return dest


def reciprocal(a,b):
    pose,info = m.localize([a],b)
    if pose is None:
        return None
    reverse,_ = m.localize([b],a)
    if reverse is None:
        return None
    cycle = m.compose(pose,reverse)
    if np.linalg.norm(cycle[:2])>.05 or abs(cycle[2])>.035:
        return None
    return pose,info["inliers"]


class ViewHistory:
    """Short baseline of independent stationary views in a single odometry segment."""
    def __init__(self):
        self.segment=None
        self.views=[]

    def push(self,segment,pose,points):
        if self.segment!=segment:
            self.views=[]
            self.segment=segment
        def keep(old):
            d=math.dist(old[:2],pose[:2])
            return d<=4. and (d>=.30 or abs(m.wrap(old[2]-pose[2]))>=.32)
        self.views=[v for v in self.views if keep(v[0])][-3:]
        self.views.append((pose.copy(),points))

    def stack(self):
        current=self.views[-1][0]
        return np.vstack([m.world_points(v,m.relative(p,current)) for p,v in self.views])

    @staticmethod
    def distinct(tree,points,pose,diag):
        # Parallel walls can slide along the corridor without changing the
        # alignment. Probe beyond the 15 cm consensus radius in 24 directions.
        world=m.world_points(points[::max(1,len(points)//2500)],pose)
        def quality(delta):
            d=tree.query(world+delta,distance_upper_bound=.30)[0]
            return float(np.exp(-.5*(d/lidar.VOXEL[0])**2).mean())
        score=quality(np.zeros(3))
        offsets=[quality([.20*math.cos(a),.20*math.sin(a),0.])
                 for a in np.arange(24)*math.pi/12]
        other=max(offsets)
        diag["shift_margin"]=round(score-other,4)
        if score-other<.04:
            diag["weak_axes_deg"]=sorted({(k*15)%180 for k,s in enumerate(offsets) if score-s<.04})
        return score-other>=.04

    def match(self,index,clouds):
        from as2_agent.navigation.maps57 import match60,score60,MATCH_MIN_SCORE
        diag=dict(views=len(self.views))
        if len(self.views)<2:
            return None,diag
        combined=self.stack()
        live=lidar.columns(combined)
        try:
            seed=match60(index.fixed,live,diag,template_limit=180)
        except (ValueError,cv2.error,np.linalg.LinAlgError):
            return None,dict(diag,reason="FIT_ERROR")
        if seed is None:
            return None,diag
        initial=seed*[m.CELL,m.CELL,1.]
        vox=lidar.voxels(combined)*lidar.VOXEL
        pose=index.refine_3d(vox,initial)
        if pose is None or not m.close(initial,pose):
            return None,dict(diag,reason="ICP_CONFLICT")
        if not self.distinct(index.tree,vox,pose,diag):
            return None,dict(diag,reason="AMBIGUOUS_SHIFT")
        # Each observation must independently support the same rigid transform.
        # A strong wall at one station cannot hide disagreement at another.
        tree=cKDTree(index.fixed)
        current=self.views[-1][0]
        checks=[(m.compose(pose,m.relative(p,current)),v) for p,v in self.views[:-1]]
        checks.extend((pose,p) for p in clouds)
        for expected,points in checks:
            cols=lidar.columns(points)
            v=lidar.voxels(points)*lidar.VOXEL
            if len(cols)<36 or not index.height_ok(v,expected,{}):
                return None,dict(diag,reason="HEIGHT_CONFLICT")
            refined=index.refine_3d(v,expected)
            if refined is None or not m.close(expected,refined):
                return None,dict(diag,reason="VIEW_CONFLICT")
            score=score60(tree,cols,expected[2],expected[:2]/m.CELL)
            if score is None or score<MATCH_MIN_SCORE:
                return None,dict(diag,reason="VIEW_CONFLICT")
        return pose,diag


class MovingHints:
    """Compare two independent LiDAR solutions in a common odometry frame.

    These are display hints only. No moving scan can write a reference pose.
    """
    def __init__(self):
        self.previous=None

    def add(self,segment,t,odom,pose):
        prev=self.previous
        self.previous=None if pose is None else (segment,t,odom,pose)
        if pose is None or prev is None or segment!=prev[0] or not 0<t-prev[1]<=3.:
            return None
        delta=m.relative(odom,prev[2])
        if math.hypot(*delta[:2])<.15 and abs(delta[2])<.15:
            return None
        expected=m.compose(prev[3],delta)
        return m.consensus([pose,expected])


class SurveyLocator:
    """Match a stationary burst in the checkpoint's raw coordinate system.

    The worker owns these caches until the next successful alignment. The map
    is immutable during recovery. No live unregistered points enter the index.
    """
    def __init__(self,folder,views):
        self.folder=folder
        self.views=views
        self.refs=[dict(xyz=m.world_points(v["xyz"],p),desc=v["desc"]) for p,v in views]
        self.indexes={}
        self.history=ViewHistory()
        self.hints=MovingHints()
        from as2_agent.localization.tracking96 import Predictor
        self.tracker=Predictor()

    def moving(self,segment,t,odom,raw):
        index=self.index(lidar.NEAR_RADIUS)
        points=lidar.cloud(raw)
        seed=self.tracker.predict(segment,t,odom,age=3.)
        if seed is not None:
            from as2_agent.localization.tracking96 import stable_fit
            fit=stable_fit(index,lidar.voxels(points)*lidar.VOXEL,seed)
            if fit is not None:
                self.tracker.anchor(segment,t,odom,fit)
                return segment,t,odom,fit,"MAP_ICP"
            self.tracker.fix=None
            self.hints=MovingHints()
        pose,info=index.locate(points)
        if pose is not None and not ViewHistory.distinct(index.tree,lidar.voxels(points)*lidar.VOXEL,pose,info):
            pose=None
            info["reason"]="AMBIGUOUS_SHIFT"
        hint=self.hints.add(segment,t,odom,pose)
        if hint is not None:
            self.tracker.anchor(segment,t,odom,hint)
        return segment,t,odom,hint,info["reason"]

    def index(self,radius):
        if radius not in self.indexes:
            scans=[]
            centers=[]
            for i,(pose,_) in enumerate(self.views):
                with np.load(self.folder/f"sample_{i:04d}.npz",allow_pickle=False) as data:
                    points=lidar.cloud(data["raw"],radius=radius)
                scans.append(m.world_points(points,pose))
                centers.append(pose[:2])
            self.indexes[radius]=lidar.Index(scans,centers=centers if radius==lidar.EXT_RADIUS else None)
        return self.indexes[radius]

    def visual_fix(self,frames,observations=None):
        if observations is None:
            observations=[m.localize(self.refs,frame) for frame in frames]
        estimates=[]
        anchors=[]
        for frame,(pose,info) in zip(frames,observations):
            if info["reason"]=="AMBIGUOUS":
                return None,dict(reason="AMBIGUOUS")
            if pose is None:
                continue
            i=info["keyframe"]
            origin,view=self.views[i]
            back,_=m.localize([frame],view)
            if back is None:
                continue
            cycle=m.compose(m.relative(pose,origin),back)
            if np.linalg.norm(cycle[:2])>.05 or abs(cycle[2])>.035:
                return None,dict(reason="CYCLE_CONFLICT")
            estimates.append(pose)
            anchors.append(i)
        candidate=m.consensus(estimates)
        if candidate is None:
            return None,dict(reason="CONFLICT" if len(estimates)>=2 else "WEAK_VISION")
        if any(p is not None and not m.close(p,candidate) for p,_ in observations):
            return None,dict(reason="CONFLICT")
        return candidate,dict(reason="MATCH",source="PNP_DEPTH",anchor=anchors[0])

    def locate(self,pairs,*,station=None):
        if len(pairs)!=3:
            return None,dict(reason="SHORT_BURST")
        frames=[m.extract(cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR),raw,boxes)
                for jpeg,raw,boxes in pairs]
        observations=[m.localize(self.refs,frame) for frame in frames]
        pose,diag=self.visual_fix(frames,observations)
        if diag["reason"]!="WEAK_VISION" or len(self.views)<2:
            return pose,diag

        # Sparse visual overlap: use the same independent global hypotheses,
        # height tests and ambiguity handling as --lab relocalize.
        index=self.index(lidar.NEAR_RADIUS)
        clouds=[lidar.cloud(raw) for _,raw,_ in pairs]
        results=[index.fused(v,p) for v,p in zip(observations,clouds)]
        multi=None
        source="FUSED"
        pose=m.consistent_query(results)
        if pose is not None and sum(info.get("source") in ("LIDAR","BOTH") for _,info in results)<2:
            pose=None
        shift=None
        if pose is not None and all(info.get("source")!="BOTH" for _,info in results):
            # A stationary burst can repeat the same false alignment on a long
            # wall. Use the same observability test as moving and multi-view fits.
            votes=[]
            for (candidate,info),points in zip(results,clouds):
                if candidate is None or info.get("source")!="LIDAR":
                    continue
                vote={}
                vote["distinct"]=ViewHistory.distinct(index.tree,lidar.voxels(points)*lidar.VOXEL,
                                                       candidate,vote)
                votes.append(vote)
            ok=sum(v["distinct"] for v in votes)>=2
            shift=dict(reason="MATCH" if ok else "AMBIGUOUS_SHIFT",votes=votes)
            if not ok:
                pose=None
        if pose is None:
            pose,_=index.recheck_burst(results,clouds)
        if (pose is None and station is not None
                and all(v["reason"] in ("NO_MATCH","SMALL_PATCH","PNP_UNCERTAIN",
                        "NO_QUERY_DEPTH","FEW_MATCHES") for _,v in observations)
                and all(info["lidar"]["reason"] in ("AMBIGUOUS_POSE","LOW_SCORE","MATCH")
                        for _,info in results)):
            segment,odom=station
            self.history.push(segment,odom,clouds[1])
            pose,multi=self.history.match(index,clouds)
            if pose is not None and any(p is not None and not m.close(p,pose) for p,_ in results):
                pose=None
                multi["reason"]="SENSOR_CONFLICT"
            source="MULTIVIEW"
        if pose is None and lidar.can_extend(results):
            extended=self.index(lidar.EXT_RADIUS)
            pose,_=lidar.extended_result([extended.extended_fix(lidar.cloud(raw,radius=lidar.EXT_RADIUS))
                                          for _,raw,_ in pairs])
            source="ICP_9M"
        diag=dict(vision=[v["reason"] for _,v in observations],
                  lidar=[v["lidar"]["reason"] for _,v in results])
        if shift is not None:
            diag["shift"]=shift
        if multi is not None:
            diag["multi"]=multi
        if pose is None:
            return None,dict(diag,reason="NO_CONSENSUS")
        # Attach the next graph segment near the actual fix, not at the old tail.
        i=min(range(len(self.views)),key=lambda j: math.dist(pose[:2],self.views[j][0][:2]))
        return pose,dict(diag,source=source,reason="MATCH",anchor=i)


def geometric(a,b,seed):
    """Bidirectional level-floor ICP. Reject single walls and weak height support."""
    def fit(target,source,init):
        tree=cKDTree(target)
        p=lidar.refine_scan(tree,source,init)
        if p is None:
            return None
        d,_=tree.query(m.world_points(source,p))
        good=d<.105
        if good.mean()<.78 or np.median(d)>.065:
            return None
        for band in (source[:,2]<.85,source[:,2]>=.85):
            if band.sum()<75 or good[band].mean()<.70:
                return None
        # Reject a single wall and parallel corridors with no axial constraint.
        pts=source[good,:2]
        if np.linalg.eigvalsh(np.cov(pts.T))[0]<.08:
            return None
        hits=m.world_points(source[good],p)
        radius,idx=tree.query(hits[::max(1,len(hits)//500)],k=12)
        patch=target[idx[radius[:,-1]<.40]]
        if len(patch)<60:
            return None
        patch-=patch.mean(axis=1,keepdims=True)
        eig,basis=np.linalg.eigh(patch.transpose(0,2,1)@patch)
        normals=basis[:,:,0]
        horizontal=normals[(eig[:,0]<.2*eig[:,1])&(abs(normals[:,2])<.45),:2]
        if len(horizontal)<50 or np.linalg.eigvalsh(horizontal.T@horizontal)[0]<.06*len(horizontal):
            return None
        return p
    if min(len(a),len(b))<300:
        return None
    p=fit(a,b,seed)
    if p is None or not m.close(p,seed):
        return None
    q=fit(b,a,m.relative(np.zeros(3),seed))
    if q is None:
        return None
    cycle=m.compose(p,q)
    if np.linalg.norm(cycle[:2])>.035 or abs(cycle[2])>.018:
        return None
    return p


def scan(frame,raw,excluded):
    # Loop fitting needs static points. With people present, only use the
    # calibrated projection domain and mask both possible projections.
    if len(excluded):
        _,p,uv,alt=m.project_pair(raw)
        good=(p[:,0]>.58)&(p[:,2]>.10)&(p[:,2]<2.30)&(np.linalg.norm(p[:,:2],axis=1)<lidar.NEAR_RADIUS)
        for x,y,u,v in excluded:
            for a,b in (uv.T,alt.T):
                good&=~((a>=x-32)&(a<=u+32)&(b>=y-32)&(b<=v+32))
        points=p[good]
    else:
        points=lidar.cloud(raw)
    frame["cloud"]=lidar.voxels(points)*lidar.VOXEL


def loop_for(poses,views,j):
    if j<3 or j not in views:
        return None
    near=sorted((math.dist(poses[i][:2],poses[j][:2]),i) for i in views
                if i<=j-3 and abs(m.wrap(poses[i][2]-poses[j][2]))<.8)
    near=[(d,i) for d,i in near if d<=1.5]
    # Reserve slots for older revisits even if multiple recent views are closer.
    picks=dict.fromkeys([i for _,i in sorted(near,key=lambda x:x[1])[:2]+near[:4]])
    for i in picks:
        hit=reciprocal(views[i],views[j])
        if hit is None:
            continue
        measured,n=hit
        delta=m.relative(poses[j],poses[i])-measured
        if np.linalg.norm(delta[:2])<=.30 and abs(m.wrap(delta[2]))<=.16:
            return dict(pair=[i,j],source="PNP",inliers=n,relative=measured.tolist())
    if "cloud" in views[j]:
        # Allow crossing views, including when the robot walked back in the
        # opposite direction. Geometric overlap still has to pass both ways.
        cross=sorted((math.dist(poses[i][:2],poses[j][:2]),i) for i in views if i<=j-3)
        for distance,i in cross[:5]:
            seed=m.relative(poses[j],poses[i])
            if distance>.70 or "cloud" not in views[i]:
                continue
            measured=geometric(views[i]["cloud"],views[j]["cloud"],seed)
            if measured is not None:
                return dict(pair=[i,j],source="ICP",relative=measured.tolist())
    return None


class Coverage:
    """One vote per keyframe for coverage, five individual votes for the map."""
    def __init__(self):
        self.rows=np.empty((0,5),np.int32)
        self.counts=np.empty((0,5),np.int32)

    def add(self,scans):
        try:
            part=m.fuse(scans)
        except ValueError:
            if any(len(points) for _,*layers in scans for points in layers):
                raise
            return
        self.rows=m.consolidate(np.vstack([self.rows,part]))
        self.rows[(self.rows[:,3]>=3)|(self.rows[:,4]>0),2]=0
        part[:,2:]=(part[:,2:]>0)
        self.counts=m.consolidate(np.vstack([self.counts,part]))

    @property
    def ground(self):
        r=self.rows
        return (r[:,2]>=2)&(r[:,3]==0)&(r[:,4]==0)

    def metrics(self):
        floor=self.ground
        repeated=int((floor&(self.counts[:,2]>=2)).sum())
        return dict(floor_cells=int(floor.sum()),repeated_floor_cells=repeated,
                    floor_m2=round(int(floor.sum())*m.CELL**2,3),
                    repeated_m2=round(repeated*m.CELL**2,3))
