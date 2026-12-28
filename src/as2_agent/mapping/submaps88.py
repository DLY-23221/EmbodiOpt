"""Offline survey atlas. The dense observation map never supplies a drive command."""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from as2_agent.localization import map86 as m
from as2_agent.localization import history89
from as2_agent.navigation.maps57 import match60
from as2_agent.mapping.survey87 import store


def length(path):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:,2:4],axis=0),axis=1))]


def revisits(path):
    """One minimum-distance pair per crossing. Heading is not a search gate."""
    distance=length(path)
    ids=np.unique(np.searchsorted(distance,np.arange(0,distance[-1],.12)))
    xy=path[:,2:4]
    pairs=cKDTree(xy[ids]).query_pairs(.65,output_type="ndarray")
    ranked=[]
    for i,j in ids[pairs]:
        if distance[j]-distance[i]<5. or np.max(np.linalg.norm(xy[i:j]-xy[i],axis=1))<2.:
            continue
        ranked.append((math.dist(xy[i],xy[j]),int(i),int(j)))
    kept=[]
    for _,i,j in sorted(ranked):
        if not any(abs(distance[i]-distance[a])<2. and abs(distance[j]-distance[b])<2.
                   for a,b in kept):
            kept.append((i,j))
    return sorted(kept,key=lambda pair:pair[1])


def consensus(matches):
    """Agreement of distinct views in two odometry frames, independent of a shared origin."""
    fixes=[]
    positions=[]
    joint=False
    for local,world,kind in matches:
        tf=m.compose(world,m.relative(np.zeros(3),local))
        if any(not m.close(m.compose(other,local),world) for other in fixes):
            return None
        if any(math.dist(local[:2],p[:2])<.30 for p in positions):
            continue
        fixes.append(tf)
        positions.append(local)
        joint|=kind=="BOTH"
    if len(fixes)<(2 if joint else 3):
        return None
    avg=m.consensus(fixes)
    if avg is not None and all(m.close(m.compose(avg,p),q) for p,q,_ in matches):
        return avg
    return None


def structure(row):
    # Diagnostic cluster cells in old reports are only used to test a loop,
    # never to mark free space or to seed a persistent wall.
    info=row["survey86"]
    if "structure" in info:
        return info["structure"]
    groups=row["path"].get("evidence19",{}).get("clusters",())
    if row.get("survey_boxes"):
        return []
    return [xy for g in groups if g.get("sign")==1 and g.get("points",0)>=100
            for xy in g.get("cells",[])]


def project(points,pose):
    return np.rint(points@m.rot(pose[2]).T+pose[:2]/m.CELL).astype(np.int32)


class Track:
    def __init__(self):
        self.path=[]
        self.layers=[]
        self.evidence=[]
        self.legacy=False

    def add(self,row):
        s=row["survey86"]
        grid=row["map17"]
        pose=s["pose"]
        if len(pose)!=3 or not np.isfinite(pose).all():
            raise ValueError("无效轨迹坐标")
        self.path.append([row["seq"],row["t_s"],*pose])
        self.legacy|="structure" not in s
        hazard=[v for k in ("occ","weak","drops","distant63") for v in grid.get(k,())]
        self.evidence.append(history89.observations(row,hazard))
        self.layers.append(tuple(np.asarray(a,np.int16).reshape(-1,2) for a in
                          (grid.get("floor50",()),structure(row),hazard)))

    def cells(self,trajectory=None):
        # Aggregate in batches, one vote per layer and observation.
        chunks=[]
        trajectory=self.path if trajectory is None else trajectory
        for start in range(0,len(self.path),128):
            parts=[]
            for path,layers in zip(trajectory[start:start+128],self.layers[start:start+128]):
                for k,pts in enumerate(layers):
                    if not len(pts) or (k==1 and self.legacy):
                        continue
                    xy=project(pts,np.asarray(path[2:]))
                    packed=np.unique(np.ascontiguousarray(xy).view(np.int64).ravel())
                    part=np.zeros((len(packed),5),np.int32)
                    part[:,:2]=packed.view(np.int32).reshape(-1,2)
                    part[:,k+2]=1
                    parts.append(part)
            if parts:
                chunks.append(m.consolidate(np.vstack(parts)))
        if not chunks:
            raise ValueError("无栅格观测")
        rows=m.consolidate(np.vstack(chunks))
        return rows[:,:2],rows[:,2:]

    def patch(self,idx,dist):
        points=[]
        center=np.array(self.path[idx][2:4])
        for j in np.flatnonzero(abs(dist-dist[idx])<=1.75):
            pts=self.layers[j][1]
            if len(pts):
                q=project(pts,np.asarray(self.path[j][2:]))
                points.append(np.unique(q,axis=0))
        if not points:
            return np.empty((0,2))
        xy,n=np.unique(np.vstack(points),axis=0,return_counts=True)
        xy=xy-center/m.CELL
        return np.rint(xy[(n>=3)&(np.linalg.norm(xy,axis=1)<=48)]).astype(int)

    def test_loops(self):
        path=np.asarray(self.path)
        dist=length(path)
        results=[]
        for i,j in revisits(path):
            a,b=self.patch(i,dist),self.patch(j,dist)
            diag=dict(pair=[i,j],seq=[self.path[i][0],self.path[j][0]],
                      distance_m=round(math.dist(path[i,2:4],path[j,2:4]),3),
                      angle_deg=round(abs(math.degrees(m.wrap(path[j,4]-path[i,4]))),1),
                      support=[len(a),len(b)],forward={},reverse={})
            results.append(diag)
            p=match60(a,b,diag["forward"])
            q=match60(b,a,diag["reverse"])
            if p is None or q is None:
                diag["reason"]=next(d["reason"] for d in (diag["forward"],diag["reverse"])
                                    if d["reason"]!="MATCH")
                continue
            p=p*[m.CELL,m.CELL,1.]
            q=q*[m.CELL,m.CELL,1.]
            cycle=m.compose(p,q)
            if np.linalg.norm(cycle[:2])>.05 or abs(cycle[2])>.035:
                diag["reason"]="CYCLE_CONFLICT"
                continue
            corrected=np.r_[path[i,2:4]+p[:2],path[j,4]+p[2]]
            diag["residual_m"]=round(math.dist(corrected[:2],path[j,2:4]),4)
            # Dense traversals can be much longer than a pair of static views.
            # Still reject axial sliding and displacements beyond the local patch.
            limit=min(.50,.10+.005*(dist[j]-dist[i]))
            if diag["residual_m"]>limit or abs(p[2])>.16:
                diag["reason"]="ODOM_CONFLICT"
                continue
            diag["margins"]=[shift_margin(a,b,p),shift_margin(b,a,q)]
            if min(diag["margins"])<.04:
                diag["reason"]="AMBIGUOUS_SHIFT"
                continue
            diag.update(reason="VERIFIED",relative=m.relative(corrected,path[i,2:]).tolist())
        return results


def collect(trace):
    tracks={}
    with Path(trace).open() as stream:
        for line in stream:
            row=json.loads(line)
            s=row.get("survey86") or {}
            if (not s.get("pose") or s.get("phase") in ("WAIT_STATE","WAIT_SCAN","NEW_SUBMAP")
                    or not row.get("map17") or not row.get("path",{}).get("registered")):
                continue
            if s.get("frame")=="LOCAL":
                key=f"local_{s['segment']:03d}"
            elif s.get("frame")=="SURVEY":
                key=f"part_{s['part']:03d}" if s.get("part") else "."
            else:
                continue
            if key not in tracks:
                tracks[key]=Track()
            tracks[key].add(row)
    return tracks


def shift_margin(a,b,pose):
    tree=cKDTree(a)
    pts=b@m.rot(pose[2]).T+pose[:2]/m.CELL
    def score(delta):
        return float(np.exp(-.5*tree.query(pts+delta)[0]**2).mean())
    return round(score(0)-max(score(4*np.array([math.cos(t),math.sin(t)]))
                              for t in np.arange(24)*math.pi/12),4)


def optimize(path,tests):
    """Solve a sparse SE(2) graph. Interpolate the corrections, not the actual motion."""
    pairs=[v for v in tests if v["reason"]=="VERIFIED"]
    if not pairs:
        return path.copy()
    ids={0,len(path)-1}
    last=0
    for i in range(1,len(path)):
        if math.dist(path[i,2:4],path[last,2:4])>.55 or abs(m.wrap(path[i,4]-path[last,4]))>.55:
            ids.add(i)
            last=i
    for v in pairs:
        ids.update(v["pair"])
    ids=sorted(ids)
    poses=path[ids,2:5]
    edges=[(j-1,j,m.relative(p,poses[j-1]),[.035,.035,.025]) for j,p in enumerate(poses) if j]
    # Long stretches with no second loop are weakly constrained. Regularize
    # their drift with a soft prior every 4 m, independent of sampling rate.
    arc=length(path)[ids]
    from as2_agent.localization.vision89 import drift_limit
    limits=drift_limit(arc)
    for j in np.unique(np.searchsorted(arc,np.arange(4.,arc[-1],4.))):
        edges.append((0,j,m.relative(poses[j],poses[0]),[limits[j],limits[j],.16]))
    loops=[]
    for v in pairs:
        i,j=map(ids.index,v["pair"])
        sigma=[.04,.04,.025] if v.get("method")=="PNP" else [.06,.06,.04]
        edges.append((i,j,v["relative"],sigma))
        loops.append(dict(pair=[i,j],relative=v["relative"]))
    try:
        fixed,_=m.solve_graph(poses,edges,loops,max_shift=limits)
    except ValueError as e:
        for v in pairs:
            v.update(reason="GRAPH_REJECTED",error=str(e))
        return path.copy()
    delta=fixed-poses
    delta[:,2]=(delta[:,2]+np.pi)%(2*np.pi)-np.pi
    result=path.copy()
    for k in range(3):
        result[:,k+2]+=np.interp(path[:,1],path[ids,1],delta[:,k])
    for v,loop in zip(pairs,loops):
        v.update(before_m=loop["before_m"],after_m=loop["after_m"])
    return result


def register(folder,source,raw,fixed):
    """Place a separate segment only with multiple distinct positions and 3-D evidence."""
    from as2_agent.localization import lidar86 as lidar
    from as2_agent.mapping.survey87 import ViewHistory,source_files
    if not (folder/"survey.json").exists() or not any(source.glob("sample_*.npz")):
        return None,dict(reason="NO_REFERENCE")
    refs=m.load(folder)
    meta=json.loads((folder/"survey.json").read_text())
    index=lidar.index_for(folder,meta)
    diag=dict(checks=[])
    matches=[]
    for f in source_files(source):
        with np.load(f,allow_pickle=False) as data:
            local=data["pose4"]
            image=cv2.imdecode(data["jpeg"],cv2.IMREAD_COLOR)
            vision=m.localize(refs,m.extract(image,data["raw"],data["excluded"]))
            cloud=lidar.cloud(data["raw"])
            pose,info=index.fused(vision,cloud)
            check=dict(sample=f.name,visual=vision[1]["reason"],lidar=info["lidar"]["reason"],
                       reason=info["reason"])
            diag["checks"].append(check)
            if pose is None or info["source"]=="VISION":
                continue
            if not ViewHistory.distinct(index.tree,lidar.voxels(cloud)*lidar.VOXEL,pose,check):
                check["reason"]="AMBIGUOUS_SHIFT"
                continue
            # pose4 was saved directly from the corresponding trace sample.
            hits=np.flatnonzero(np.all(np.isclose(raw[:,2:5],local,rtol=0,atol=1e-7),axis=1))
            if len(hits)!=1:
                check["reason"]="NO_UNIQUE_STAMP"
                continue
            matches.append((fixed[hits[0],2:],pose,info["source"]))
    tf=consensus(matches)
    return tf,dict(diag,reason="ALIGNED" if tf is not None else "NO_CONSENSUS",votes=len(matches))


def reference(source,dest,raw,fixed,archive=None):
    """Reference frames share the dense coordinate system. Do not use the test scan for matching."""
    from as2_agent.mapping.survey87 import fork
    if len(list(source.glob("sample_*.npz")))<3:
        return {"reason":"FEW_KEYFRAMES"}
    fork(source,dest)
    # Save dense corrections per sample in this isolated copy only.
    if not np.array_equal(raw,fixed):
        for f in sorted(dest.glob("sample_*.npz")):
            with np.load(f,allow_pickle=False) as data:
                arrays=dict(data)
            p=arrays["pose4"]
            i=int(np.argmin(np.linalg.norm(raw[:,2:4]-p[:2],axis=1)+
                abs((raw[:,4]-p[2]+np.pi)%(2*np.pi)-np.pi)))
            if not m.close(p,raw[i,2:]):
                return {"reason":"MISSING_POSE"}
            for k in range(5):
                key=f"pose{k}"
                arrays[key]=m.compose(fixed[i,2:],m.relative(arrays[key],raw[i,2:]))
            np.savez(f,**arrays)
    try:
        meta=m.build(dest,refine_static=False,archive=archive,trajectory=fixed)
    except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
        return dict(reason="NO_REFERENCE",error=str(exc))
    return dict(reason="BUILT",references=len(meta["frames"]),places91=meta.get("places91"),
                last=meta["holdout"]["reason"],
                consistent=meta["holdout"]["consistent"])


def write_map(dest,rows,info,paths,tracks):
    from as2_agent.inspection import semantic85
    rows=m.consolidate(rows)
    evidence=history89.audit(rows,tracks,paths,project)
    info["layers"]={str(k):int(n) for k,n in zip(*np.unique(evidence["layer"],return_counts=True))}
    rows[(rows[:,3]>0)|(rows[:,4]>0),2]=0
    info.update(revision=m.digest(rows),cell_m=m.CELL,candidate_only=True,
                **m.quality(rows))
    info["area_m2"]=round(info["floor"]*m.CELL**2,2)
    m.atomic(dest/"current.npz",rows)
    np.savez_compressed(dest/"evidence.npz",revision=info["revision"],**evidence)
    m.render(dest/"current.png",rows)
    info["review"],overlay=history89.review(semantic85._Snapshot(dest),evidence,paths)
    store(dest/"review.json",overlay)
    store(dest/"atlas.json",info)
    semantic85.render(dest,dest/"zones.html")
    image=cv2.imread(str(dest/"current.png"))
    hi=rows[:,:2].max(0)
    scale=image.shape[:2]/(np.ptp(rows[:,:2],axis=0)+13)
    def pixels(xy):
        return np.rint(((hi+6.5-xy/m.CELL)*scale-.5)[:,::-1]).astype(np.int32)
    for path in paths:
        points=pixels(path[:,2:4])
        cv2.polylines(image,[points],False,(80,221,255),2,cv2.LINE_AA)
        cv2.circle(image,points[0],6,(100,250,117),-1)
        cv2.circle(image,points[-1],6,(84,86,251),-1)
    cv2.imwrite(str(dest/"track.png"),image)
    payload=dict(info,overlay=overlay,hi=hi.tolist(),shape=(np.ptp(rows[:,:2],axis=0)+13).tolist(),
                 paths=[np.round(t,5).tolist() for t in paths])
    template=Path(__file__).with_suffix(".html").read_text()
    (dest/"index.html").write_text(template.replace("/*DATA*/",
        json.dumps(payload,allow_nan=False).replace("<",r"\u003c")))


def build(source,dest,tracks,detector=None):
    if not tracks:
        raise ValueError("没有带位姿的连续观测")
    names=sorted(tracks,key=lambda k:len(tracks[k].path),reverse=True)
    dest.mkdir(mode=0o700,parents=True)
    info=dict(primary=names[0],source=source.name,observations=0,segments=[],detector=detector)
    included=[]
    joined=[]
    paths=[]
    for number,name in enumerate(names):
        t=tracks[name]
        tests=t.test_loops()
        raw=np.asarray(t.path,float)
        from as2_agent.localization import vision89
        from as2_agent.localization import place91
        from as2_agent.localization import loops91
        archive=place91.Archive()
        visual=vision89.constraints(source/name,raw,archive=archive)
        if archive.views:
            loops91.review(raw,tests,archive.views)
        fixed=optimize(raw,tests+visual)
        if any(v["reason"]=="GRAPH_REJECTED" for v in tests+visual):
            # A rejected added constraint must not discard an otherwise valid LiDAR graph.
            tests=t.test_loops()
            fixed=optimize(raw,tests)
        print(name,"视觉雷达约束",sum(v["reason"]=="VERIFIED" for v in visual),"/",len(visual),flush=True)
        entry=dict(name=name,observations=len(raw),loops=tests,
                   visual=visual,
                   max_shift_m=round(float(np.linalg.norm(raw[:,2:4]-fixed[:,2:4],axis=1).max()),4),
                   keyframes=len(list((source/name).glob("sample_*.npz"))))
        info["segments"].append(entry)
        if number==0:
            entry["registration"]=dict(reason="PRIMARY")
            info["reference"]=reference(source/name,dest/"reference",raw,fixed,archive)
            if info["reference"]["reason"]=="BUILT":
                info["cloud"]=vision89.color_cloud(dest/"reference")
                print("本机彩色点云预览",dest/"reference/preview.ply",flush=True)
            if t.legacy and info["reference"]["reason"]=="BUILT":
                # Historical logs do not contain per-frame structural features.
                # Reuse only measured structures from the registered keyframes.
                walls=m.unpack(dest/"reference/current.npz")
                walls=walls[walls[:,3]>=3].copy()
                walls[:,[2,4]]=0
                included.append(walls)
        else:
            tf,entry["registration"]=register(dest/"reference",source/name,raw,fixed)
            if tf is None:
                folder=dest/f"segment_{number:03d}"
                folder.mkdir(mode=0o700)
                entry["folder"]=folder.name
                xy,v=t.cells(fixed)
                write_map(folder,np.column_stack((xy,v)),dict(primary=name,observations=len(raw),
                    detector=detector,segments=[dict(entry,folder=None)]),[fixed],[t])
                continue
            entry["registration"]["transform"]=tf.tolist()
            fixed[:,2:4]=fixed[:,2:4]@m.rot(tf[2]).T+tf[:2]
            fixed[:,4]=(fixed[:,4]+tf[2]+np.pi)%(2*np.pi)-np.pi
        xy,v=t.cells(fixed)
        included.append(np.column_stack((xy,v)))
        entry["path_index"]=len(paths)
        paths.append(fixed)
        joined.append(t)
        info["observations"]+=len(raw)
    write_map(dest,np.vstack(included),info,paths,joined)
    print("行走观测主图",dest/"index.html","有效观测",info["observations"],"地面面积",info["area_m2"],"平方米")
    for s in info["segments"]:
        returns=sum(v["reason"]=="VERIFIED" and v.get("travel_m",0)>=5 for v in s["visual"])
        print(s["name"],s["observations"],"帧",s["registration"]["reason"],
              "纯雷达回访候选",len(s["loops"]),"通过",sum(v["reason"]=="VERIFIED" for v in s["loops"]),
              "另有视觉雷达联合回访（行程至少 5 米）",returns)
    ref=info["reference"]
    if ref.get("places91"):
        print("定位参考视角",ref["places91"]["views"],"其中行走视角",ref["places91"]["moving"],
              "留出末帧",ref["last"],"与优化轨迹一致",ref["consistent"])
    print("候选图标注",dest/"zones.html","未覆盖公共地图。")
    return dest


def trace_for(source):
    import re
    match=re.fullmatch(r"survey_([a-f0-9]{32})",source.name)
    if not match or not (source/"session.json").is_file():
        return None
    if json.loads((source/"session.json").read_text()).get("inherited",0):
        return None
    trace=m.ROOT/"runs"/("AS2_R6_63_mission_"+match[1])/"report"/"trace.jsonl"
    return trace if trace.is_file() else None


def rebuild(source,trace):
    import uuid
    import tempfile
    from as2_agent.localization import recover91
    session=json.loads((source/"session.json").read_text())
    if session.get("calibration")!=m.parameters():
        raise ValueError("采样标定与当前配置不一致。")
    print("从行走栅格离线建图，分段验证回环和坐标。",flush=True)
    dest=m.HOME/("atlas_"+uuid.uuid4().hex)
    summary=Path(trace).with_name("summary.json")
    meta=json.loads(summary.read_text()) if summary.exists() else {}
    if not session.get("inherited"):
        with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
            recovered=recover91.replay(source,trace,tmp)
            if recovered is not None:
                base,track,record=recovered
                print("已按完整里程计反馈复核断点",len(record["recovered"]),"处。仅重建副本。")
                result=build(base,dest,{".":track},meta.get("obstacle_method64","UNKNOWN"))
                store(result/"recovery.json",record)
                return result
    tracks=collect(trace)
    if not tracks:
        raise ValueError("未找到有效观测。停稳关键帧仍可单独重建。")
    return build(source,dest,tracks,meta.get("obstacle_method64","UNKNOWN"))
