"""Station-aware registration. This module never publishes a control pose."""
from collections import defaultdict
import hashlib

import cv2
import numpy as np
from scipy.spatial import cKDTree

from as2_agent.mapping import fusion92 as fusion
from as2_agent.localization import lidar86 as lidar
from as2_agent.localization import map86 as m
from as2_agent.localization import place91
from as2_agent.localization import vision89
from as2_agent.localization import visual96
from as2_agent.inspection.assets85 import ZONE_NAMES


def semantic_ids(meta, zone):
    """Only curated map references can seed a zone, never test photos or query poses."""
    from as2_agent.localization.references95 import directory, key, read
    if zone not in ZONE_NAMES:
        raise ValueError("未知巡检区域")
    path = directory(meta)/"curated.json"
    if not path.is_file():
        return set()
    curated = read(path)
    if curated["atlas"] != key(meta):
        raise ValueError("区域参考不属于这张地图")
    return {v["seq"] for v in curated["views"]
            if v["zone"] == zone and isinstance(v.get("seq"), int)}


def decide(hits):
    """All frames must agree. A repeatable alternative vetoes a unique candidate."""
    groups = defaultdict(dict)
    for ref, frame, pose in hits:
        groups[ref][frame] = pose
    complete = []
    for ref, frames in groups.items():
        if set(frames) == {0,1,2}:
            pose = m.consensus(list(frames.values()))
            if pose is not None:
                complete.append((ref,pose))
    if not complete:
        return None, "NO_CONSENSUS", []
    poses = [p for _,p in complete]
    candidate = poses[0] if len(poses)==1 else m.consensus(poses)
    if candidate is None:
        return None, "AMBIGUOUS_POSE", []
    rivals = [(j,p) for _,j,p in hits if not m.close(p,candidate)]
    if any(j!=k and m.close(p,q) for j,p in rivals for k,q in rivals):
        return None, "AMBIGUOUS_POSE", []
    return candidate, "SINGLE_REFERENCE" if len(complete)==1 else "MULTI_REFERENCE", [i for i,_ in complete]


def load_ref(folder, meta, seq, excluded):
    # In fused banks negative ids are the raw base views. Extra views have
    # verified descriptors and clouds but may not have their raw scans here.
    if seq>=0:
        return None
    sample = -1-seq
    item = next(f for f in meta["frames"] if f["sample"]==sample)
    path = folder/f"sample_{sample:04d}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=item["sample_digest"]:
        raise ValueError("主图原始参考帧校验失败")
    with np.load(path, allow_pickle=False) as data:
        return dict(image=cv2.imdecode(data["jpeg"],cv2.IMREAD_COLOR),
                    points=data["raw"], excluded=excluded)


def scan_tree(frame):
    points = lidar.voxels(lidar.cloud(frame["points"],radius=lidar.EXT_RADIUS))*lidar.VOXEL
    return cKDTree(points[fusion.wide_visible(points,frame.get("excluded",()))])


def features(frame):
    return vision89.features(dict(image=frame["image"], raw=frame["points"],
                                  excluded=frame.get("excluded",())))


def image_fit(ref, live, a, b, tree, info):
    pairs = visual96.correspondences(a,b,info)
    if pairs is None or tree.n<400:
        return None
    return fusion.fit_pairs(ref,live,tree,info,*pairs,learned=True)


def fast_seed(proposals):
    """A repeated pose from one reference can seed, but cannot authorize, a fix."""
    groups = defaultdict(dict)
    for seq,j,pose in proposals:
        groups[seq][j] = pose
    repeated = [pose for group in groups.values() if len(group)>=2 for pose in group.values()]
    seed = m.consensus(repeated)
    if seed is None or any(not m.close(seed,p) for _,_,p in proposals):
        return None
    return seed


def quick_zone(folder,meta,bank,frames,queries,indices,cache):
    """Try depth-matched SIFT before LightGlue. Verify every scan against the atlas."""
    from as2_agent.localization.tracking96 import verify_scans
    proposals = []
    info = dict(candidates=[],checks=[])
    for i in indices:
        seq = int(bank.seq[i])
        ref = bank.views[i]
        raw = load_ref(folder,meta,seq,ref["excluded"])
        if raw is None:
            continue
        tree = scan_tree(raw)
        wide = []
        cache[i] = raw,tree,wide
        if tree.n<400:
            continue
        for j,live in enumerate(queries):
            row = {}
            fit = fusion.wide_fit(ref,live,tree,row,proposal=True)
            wide.append((fit,row))
            # A partial overlap is only a search hint. Keep the height,
            # uniqueness and spatial coverage tests before rechecking it.
            if fit is None:
                if (row.get("support",0)<.65 or row.get("margin",0)<.08
                        or sum(b>=.60 for b in row.get("bands",()))<2
                        or row.get("unique_voxels",0)<.25*row.get("visible",0)):
                    continue
                fit = row.get("proposal")
                if fit is None:
                    continue
            pose = m.compose(bank.poses[i],fit)
            proposals.append((seq,j,pose))
            info["candidates"].append(dict(seq=seq,frame=j,pose=pose.tolist(),support=row["support"]))
    seed = fast_seed(proposals)
    if seed is None:
        return None,info
    info["seed"] = seed.tolist()
    index = lidar.index_for(folder,meta,radius=lidar.EXT_RADIUS)
    return verify_scans(index,frames,seed,info["checks"]),info


def verify(folder, meta, bank, frames, queries, indices, *, zone, cache=None):
    hits,checks = [],[]
    for i in indices:
        seq = int(bank.seq[i])
        ref = bank.views[i]
        if cache and i in cache:
            raw,tree,wide = cache[i]
        else:
            raw = load_ref(folder,meta,seq,ref["excluded"])
            tree = scan_tree(raw) if raw is not None else None
            wide = None
        for j,(frame,live) in enumerate(zip(frames,queries,strict=True)):
            row = dict(seq=seq,frame=j)
            checks.append(row)
            pose = None
            if raw is not None:
                row["learned"] = {}
                pose = image_fit(ref,live,raw,frame,tree,row["learned"])
                method = "LIGHTGLUE_ICP"
            if pose is None and zone:
                row["classic"] = {}
                pose = vision89.match(ref,live,row["classic"])
                method = "RGB_DEPTH"
                if pose is None:
                    row["joint"] = {}
                    pose = fusion.joint(ref,live,row["joint"],3)
                    method = "RGB_ICP"
                if pose is None and tree is not None and tree.n>=400:
                    if wide:
                        pose,row["wide"] = wide[j]
                    else:
                        row["wide"] = {}
                        pose = fusion.wide_fit(ref,live,tree,row["wide"])
                    method = "WIDE_ICP"
            if pose is not None:
                world = m.compose(bank.poses[i],pose)
                row.update(method=method,pose=world.tolist())
                hits.append((seq,j,world))
    candidate,reason,refs = decide(hits)
    return candidate,dict(mode="ZONE" if zone else "GLOBAL",zone=zone,
                          searched=[int(bank.seq[i]) for i in indices],
                          reason=reason,references=refs,checks=checks)


def record(meta, pose, diag):
    reason = diag["reason"]
    return dict(candidate_only=True, revision=meta["revision"],
                calibration_verified=m.parameters()["verified"],
                pose=None if pose is None else pose.tolist(),
                fusion92=dict(reason="MATCH" if pose is not None else reason,
                              kind=reason if pose is not None else "UNRESOLVED"),
                localization96=diag)


def atlas_retry(folder, meta, frames, diag):
    """Use partial zone matches only as seeds for a fresh full-map check."""
    if diag.get("reason")!="NO_CONSENSUS" or not diag.get("checks"):
        return None
    # A verified camera/depth match, or repeated joint estimates from
    # different frames with distributed 3D inliers and reciprocal support.
    direct,weak = [],defaultdict(dict)
    for row in diag["checks"]:
        if "pose" in row:
            direct.append(np.asarray(row["pose"],float))
        joint = row.get("joint",{})
        overlaps = joint.get("overlap",[])
        if ("relative" in joint and joint.get("inliers",0)>=10 and joint.get("bands",0)>=2
                and len(overlaps)==2 and all(o["support"]>=.60 and o["margin"]>=.07
                and o["visible"]>=250 and o["visible"]>=.35*o["total"] for o in overlaps)):
            weak[row["seq"]][row["frame"]] = joint["relative"]
    if weak:
        bank = place91.load(folder,meta)
        origins = dict(zip(bank.seq,bank.poses))
        for seq,group in weak.items():
            if len(group)>=2:
                direct.extend(m.compose(origins[seq],p) for p in group.values())
    if not direct:
        return None
    seed = direct[0] if len(direct)==1 else m.consensus(direct)
    if seed is None:
        diag["atlas_reject"]="CONFLICT"
        return None
    from as2_agent.localization.tracking96 import verify_scans
    info = diag["atlas_retry"] = dict(seed=seed.tolist(),checks=[])
    index = lidar.index_for(folder,meta,radius=lidar.EXT_RADIUS)
    fit = verify_scans(index,frames,seed,info["checks"])
    if fit is not None:
        diag["reason"]="ZONE_MAP_ICP"
    return fit


def localize(folder, frames, meta, zone, *, atlas_retry_enabled=False):
    if "fusion92" not in meta or len(frames)!=3:
        raise ValueError("区域定位需要融合参考库与三帧同步观测")
    fusion.verify_manifest(folder,meta)
    bank = place91.load(folder,meta)
    ids = semantic_ids(meta,zone)
    indices = [i for i,n in enumerate(bank.seq) if int(n) in ids]
    if not indices:
        raise ValueError("当前地图没有该区域的已标注参考视角，未扩大到全图猜测。")
    missing = ids-set(map(int,bank.seq[indices]))
    if missing:
        print("以下沿途视角没有通过地图融合，仅保留照片",sorted(missing),flush=True)
    print("区域定位",zone,"仅检查本区参考",bank.seq[indices].tolist(),flush=True)
    cache = {}
    if atlas_retry_enabled:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            queries = list(pool.map(features,frames))
        pose,quick = quick_zone(folder,meta,bank,frames,queries,indices,cache)
        if pose is not None:
            print("区域快速定位通过三帧全图雷达复核",flush=True)
            return pose,record(meta,pose,dict(mode="ZONE",zone=zone,reason="FAST_ZONE_ICP",
                searched=[int(bank.seq[i]) for i in indices],quick=quick,
                references=sorted({v["seq"] for v in quick["candidates"]})))
    else:
        queries = list(map(features,frames))
    pose,diag = verify(folder,meta,bank,frames,queries,indices,zone=zone,cache=cache)
    if atlas_retry_enabled:
        diag["quick"] = quick
    if pose is None and atlas_retry_enabled:
        pose = atlas_retry(folder,meta,frames,diag)
    if diag["reason"]=="ZONE_MAP_ICP":
        print("区域候选经三帧全图雷达校正通过",flush=True)
    else:
        print("区域复核",diag["reason"],"支持参考",diag["references"],flush=True)
    return pose,record(meta,pose,diag)


def global_retry(folder,frames,meta,baseline):
    """Re-rank visual proposals only when the global solver has no solution."""
    if ("fusion92" not in meta or baseline.get("pose") is not None or
            baseline["fusion92"]["reason"]!="NO_CONSENSUS"):
        return None,baseline
    bank = place91.load(folder,meta)
    queries = list(map(features,frames))
    votes = defaultdict(int)
    for q in queries:
        for i,n in fusion.visual_rank(bank.views,q):
            if bank.seq[i]<0:
                votes[i]+=n
    indices = sorted(votes,key=votes.get,reverse=True)[:3]
    pose,diag = verify(folder,meta,bank,frames,queries,indices,zone=None)
    baseline["localization96"] = diag
    if pose is not None:
        # Don't let a fallback contradict a frame already localized by another sensor.
        for row in baseline["results"]:
            if any(p is not None and not m.close(pose,p) for p in (row.get("pose"),row.get("visual",{}).get("pose"))):
                diag["reason"]="POSE_CONFLICT"
                return None,baseline
        baseline["pose"]=pose.tolist()
        baseline["fusion92"].update(reason="MATCH",kind=diag["reason"])
    print("全局视觉复核",diag["reason"],flush=True)
    return pose,baseline


def bridge(center,frames,origin):
    """One-hop diagnostic for a labelled side view. Never promote it to an anchor."""
    ref = features(center)
    tree = scan_tree(center)
    checks = []
    poses = []
    scans = list(map(features,frames))
    for live,frame in zip(scans,frames,strict=True):
        info = {}
        poses.append(image_fit(ref,live,center,frame,tree,info))
        checks.append(info)
    seed = m.consensus(poses)
    if seed is None:
        return None,checks
    # Re-check every scan, including the frame that may lack a visual fix.
    refined = []
    for live,row in zip(scans,checks):
        pose = fusion.coarse_fit(tree,live["cloud"],seed)
        row["scan"] = {}
        if pose is None or not m.close(pose,seed) or fusion.verify_wide(
                ref,live["cloud"],tree,pose,row["scan"]) is None:
            return None,checks
        refined.append(pose)
    delta = m.consensus(refined)
    if delta is None:
        return None,checks
    return m.compose(np.asarray(origin),delta),checks
