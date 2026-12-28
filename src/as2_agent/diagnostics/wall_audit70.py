"""Offline comparison of finite side planes, sensor returns and planning layers."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.spatial import cKDTree

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root / "core"), str(root)]
from wall70 import HEIGHTS, inward


def returns(xyz, heights, rings, plane):
    delta, valid = inward(xyz, plane)
    select = valid & (xyz[:, 0] >= -400) & (xyz[:, 0] <= 1200) & (delta >= 150) & (delta < 550)
    return dict(points=int(select.sum()), rings=len(np.unique(rings[select])),
                max_mm=int(delta[select].max()) if select.any() else 0,
                layers=np.bincount(np.searchsorted(HEIGHTS, heights[select], side="right"),
                                   minlength=8).tolist())


def audit(src, output=None):
    counts = Counter()
    heights = Counter()
    policies = Counter()
    largest = []
    with ExitStack() as stack:
        if src.suffix == ".zip":
            z = stack.enter_context(zipfile.ZipFile(src))
            handle = stack.enter_context(z.open("trace.jsonl"))
            folder = src.parent
        else:
            path = src if src.is_file() else src/"trace.jsonl"
            if not path.is_file():
                path = src/"report/trace.jsonl"
            handle = stack.enter_context(path.open("rb"))
            folder = path.parent.parent if path.parent.name=="report" else path.parent
        out = stack.enter_context(output.open("x")) if output else None
        for row in map(json.loads,handle):
            ev = (row.get("path") or {}).get("evidence19")
            if not ev:
                continue
            counts["frames"] += 1
            policies[(row.get("usage57") or {}).get("prior_policy","NO_DATA")] += 1
            stats = ev.get("range64", {})
            counts["ray_checks"] += stats.get("ray_checks",0)
            counts["ray_cleared"] += len(stats.get("ray_free64",()))
            groups = [g for g in ev["clusters"] if g["decision"]=="CONFIRMED"]
            planes = ev.get("geometry42",{}).get("planes",[])
            ids = sorted({g["plane42"] for g in groups if g["kind42"]=="WALL"})
            ids = [j for j in ids if abs(planes[j]["normal_xyz"][1])>=.9 and
                   380<planes[j]["offset_mm"]<1400 and planes[j]["span_mm"]>=500]
            if not ids:
                continue
            counts["side_frames"] += 1
            seq = row["seq"]
            nav = row.get("nav50") or {}
            edges = np.asarray(nav.get("edges", []),float).reshape(-1,2)
            live = np.asarray(ev["confirmed"],float).reshape(-1,2)*.05
            tree = cKDTree(live)
            seen = set()
            sample = folder/"local"/"wall_samples"/f"{seq:08d}.npz"
            scans = {}
            if sample.is_file():
                with np.load(sample,allow_pickle=False) as data:
                    scans = {k:data[k] for k in ("points","before_xyz_m","ring","ns") if k in data}
                if int(scans["ns"]) != row["path"]["scan_ns"]:
                    raise ValueError(f"scan timestamp mismatch at {seq}")
                counts["point_frames"] += 1
            for j in ids:
                plane = planes[j]
                record = dict(seq=seq, plane=j, mode=nav.get("mode"))
                if scans:
                    pts = scans["points"]
                    rings = scans.get("ring",np.zeros(len(pts)))
                    if "before_xyz_m" in scans:
                        record["before"] = returns(scans["before_xyz_m"]*1000,pts[:,3],rings,plane)
                    record["after"] = returns(pts[:,:3],pts[:,3],rings,plane)
                # 2-D map at body z=0. Legacy reports lack exact hit provenance.
                def projected(q):
                    n = np.asarray(plane["normal_xyz"][:2])
                    a,b = np.asarray(plane["ends_mm"])[:,:2]*.001
                    v = (b-a)/max(1.e-8,np.linalg.norm(b-a))
                    along = (q-a)@v
                    d = plane["offset_mm"]*.001-q@n
                    keep = ((q[:,0]>=-.4)&(q[:,0]<=1.2)&(q[:,1]*n[1]>0)&
                            (d>=.15)&(d<.55)&(along>0)&(along<plane["span_mm"]*.001))
                    return q[keep],d[keep]
                current,dist = projected(live)
                q,delta = projected(edges)
                record.update(current=len(current),planning=len(q),
                              current_max_mm=round(float(dist.max(initial=0))*1000),
                              plan_max_mm=round(float(delta.max(initial=0))*1000))
                if len(q):
                    seen.add("inward_frames")
                    largest.append((record["plan_max_mm"],seq))
                    d,index = tree.query(q)
                    record["far_from_live"] = int((d>.075).sum())
                    counts["far_pairs"] += record["far_from_live"]
                    counts["near_pairs"] += int((d<=.075).sum())
                    if (d>.075).any():
                        seen.add("far_frames")
                    if (d<=.075).any():
                        seen.add("near_frames")
                    if "history_edges70" in nav:
                        hist = np.asarray(nav["history_edges70"],float).reshape(-1,2)
                        record["historical"] = len(projected(hist)[0])
                    for cell in np.rint(live[index[d<=.075]]/.05).astype(int).tolist():
                        for g in groups:
                            if cell not in g["cells"]:
                                continue
                            counts[g["kind42"]+"_pairs"] += 1
                            if g.get("cell_height_mm63"):
                                h = g["cell_height_mm63"][g["cells"].index(cell)]
                                heights[str(h//100*10)+"cm"] += 1
                            break
                if out:
                    print(json.dumps(record,ensure_ascii=False),file=out)
            counts.update(seen)
    return dict(counts=dict(counts), policy=dict(policies), cell_height_bins=dict(heights),
                max_mm_seq=sorted(largest,reverse=True)[:5], layer_edges_mm=HEIGHTS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="侧墙内凸对照，支持实验目录、trace.jsonl 或报告 ZIP")
    p.add_argument("run", type=Path)
    p.add_argument("--out",type=Path,help="新建逐帧 JSONL 文件")
    p.add_argument("--far-reference", action="store_true",
                   help="静止平墙实验专用，用远处实测面外推近处偏差，需要本机实验目录和原始点云")
    args = p.parse_args()
    if args.far_reference:
        from as2_agent.perception.far_wall71 import inspect_run
        if not (args.run/"local/wall_samples").is_dir():
            p.error("请指定含 local/wall_samples 的实验目录")
        result = inspect_run(args.run,args.out)
    else:
        result = audit(args.run,args.out)
    print(json.dumps(result,ensure_ascii=False,indent=2))
