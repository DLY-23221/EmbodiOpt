"""Offline controlled wall test. Extrapolations never create or remove occupancy."""
import json
from collections import Counter
from contextlib import ExitStack

import numpy as np

from geometry42 import basis
from motion612 import decode
from path6 import MID


def reference(points, plane):
    # Fit away from the measurement region. Require one dominant, long,
    # vertically extended patch, independent of the live WALL label.
    x,y,_,h,sign = points.T
    far = points[(x>=1250)&(x<=2550)&(abs(y)<=850)&(h>=200)&(sign>0)]
    if len(far)<200:
        return None
    frame = basis(plane)[:,:2]
    xy = far[:,:3] @ frame
    keep = np.ones(len(xy),bool)
    for _ in range(3):
        n = np.linalg.eigh(np.cov(xy[keep].T))[1][:,0]
        offset = np.median(xy[keep] @ n)
        residual = abs(xy@n-offset)
        keep = residual<90
        if keep.mean()<.8:
            return None
    if (np.ptp(far[keep,3])<180 or np.ptp(xy[keep] @ [-n[1],n[0]])<700
            or abs(offset)<300 or np.percentile(residual,95)>80):
        return None
    return (frame @ n) * np.sign(offset), abs(offset), np.percentile(residual,95)


def region(xyz, n, offset):
    delta = offset - xyz @ n
    near = ((xyz[:,0]>=360)&(xyz[:,0]<=1200)&(abs(xyz[:,1])<=900)
            & (delta<550)&(delta>=-150)&(delta<offset))
    return delta, near


def compare(data, nav):
    pts = data["points"]
    channels = {}
    packet, _, _ = decode(data["cdr"].tobytes(),int(data["ns"]),channels=channels)
    source = data["source"]
    raw = packet[source]
    if not np.array_equal(raw,data["before_xyz_m"]) or not np.array_equal(channels["ring"][source],data["ring"]):
        raise ValueError("原始点云索引不一致")
    ref = reference(pts,data["plane"])
    if ref is None:
        return None
    n,off,err = ref
    before = raw.astype(float)*1000
    after = pts[:,:3]
    delta,near = region(before,n,off)
    near &= pts[:,4]>0
    if near.sum()<100:
        return None
    protruding = near & (delta>=150)
    strong = near & (abs(delta)<=30)
    corrected = off-after@n
    height = pts[:,3]
    intensity = data["intensity"]
    result = dict(seq=int(data["seq"]), normal=n.tolist(), offset_mm=float(off),
                  far_p95_mm=float(err), near=int(near.sum()), before=int(protruding.sum()),
                  after=int((near & (corrected>=150)).sum()),
                  near_p99_mm=float(np.percentile(delta[near],99)),
                  deskew_max_mm=float(np.linalg.norm(after-before,axis=1).max()),
                  rings=len(np.unique(data["ring"][protruding])),
                  heights=np.histogram(height[protruding],[0,200,300,400,500,600,700,800,np.inf])[0].tolist())
    for name, select in (("inward",protruding),("surface",strong)):
        if select.any():
            result[name+"_intensity"] = float(np.median(intensity[select]))
    for name,xy in (("occupied",(np.argwhere(data["occupied"])-MID)*50),
                    ("boundary",data["plan_edges_m"]*1000),
                    ("history",np.asarray(nav.get("history_edges70",[]),float).reshape(-1,2)*1000)):
        dist,roi = region(xy,n[:2],off)
        result[name] = int((roi & (dist>=150)).sum())
    return result


def inspect_run(folder, output=None):
    counts = Counter()
    samples = []
    policies = Counter()
    with ExitStack() as stack:
        log = stack.enter_context((folder/"report/trace.jsonl").open())
        out = stack.enter_context(output.open("x")) if output else None
        for row in map(json.loads,log):
            path = row.get("path") or {}
            ev = path.get("evidence19")
            if not ev:
                continue
            counts["frames"] += 1
            counts["confirmed_wall"] += int(any(g["kind42"]=="WALL" and g["decision"]=="CONFIRMED"
                                                for g in ev["clusters"]))
            counts["wall70"] += int(bool(ev.get("wall70")))
            policies[(row.get("usage57") or {}).get("prior_policy")] += 1
            file = folder/"local/wall_samples"/f'{row["seq"]:08d}.npz'
            if not file.is_file():
                counts["missing"] += 1
                continue
            with np.load(file,allow_pickle=False) as data:
                if int(data["ns"])!=path["scan_ns"] or int(data["seq"])!=row["seq"]:
                    raise ValueError(f"时戳或帧号不匹配 {file}")
                record = compare(data,row.get("nav50") or {})
            counts["packet_verified"] += 1
            if record is None:
                counts["no_reference"] += 1
                continue
            samples.append(record)
            if out:
                print(json.dumps(record,allow_nan=False),file=out)
    summary = dict(counts=dict(counts),policy=dict(policies),used=len(samples))
    if samples:
        summary["medians"] = {k:round(float(np.median([r[k] for r in samples if k in r])),3)
                              for k in set().union(*samples)-{"seq","normal","heights"}}
        summary["deskew_max_mm"] = round(max(r["deskew_max_mm"] for r in samples),3)
        summary["height_counts"] = np.sum([r["heights"] for r in samples],axis=0).tolist()
        summary["frames_with_protrusion"] = {k:sum(r[k]>0 for r in samples)
                                            for k in ("before","after","occupied","boundary","history")}
    return summary
