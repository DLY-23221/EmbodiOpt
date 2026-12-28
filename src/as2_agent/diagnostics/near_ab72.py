"""Paired local reprocessing of side-wall scans, with identical tracking inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from as2_agent.diagnostics.corner_ab63 import Arm
from as2_agent.perception.far_wall71 import reference, region
from path6 import MID, N


def compare(folder, out=None, *, front_only=False):
    report = folder/"report"
    config = json.loads((report/"summary.json").read_text())
    original,current = [Arm(config,True,near72=front_only or flag) for flag in (False,True)]
    original.scanner.front73 = False
    totals = Counter()
    grid = (np.indices((N,N)).reshape(2,-1).T-MID)*50
    with (report/"trace.jsonl").open() as log:
        for line in log:
            row = json.loads(line)
            if "map17" not in row or not row["path"].get("strict32"):
                continue
            seq = row["seq"]
            file = folder/"local/wall_samples"/f"{seq:08d}.npz"
            if not file.is_file():
                totals["missing"] += 1
                continue
            with np.load(file,allow_pickle=False) as data:
                scan = {k:data[k] for k in data.files if k!="cdr"}
            for arm in (original,current):
                arm.step(line,scan)
            totals["scans"] += 1
            totals["split_frames"] += int(current.separated>0)
            totals["front_split_frames"] += int(current.front_separated>0)
            totals["front_split_points"] += current.front_separated
            for arm,key in ((original,"old"),(current,"new")):
                centre = arm.occupied[MID+9:MID+12,MID-2:MID+3]
                totals[key+"_centre_frames"] += int(centre.any())
                totals[key+"_centre_cells"] += int(centre.sum())
                totals[key+"_recorded_mismatches"] += int(not np.array_equal(arm.occupied,scan["occupied"]))
            totals["baseline_mismatches"] = totals["old_recorded_mismatches"]
            if front_only:
                if out:
                    print(json.dumps(dict(seq=seq,separated=current.front_separated,
                        old=(np.argwhere(original.occupied)-MID).tolist(),
                        new=(np.argwhere(current.occupied)-MID).tolist())),file=out)
                continue
            ref = reference(scan["points"],scan["plane"])
            if ref is None:
                continue
            n,offset,_ = ref
            dist,roi = region(grid,n[:2],offset)
            inward = (roi & (dist>=150)).reshape(N,N)
            surface = (roi & (abs(dist)<=55)).reshape(N,N)
            stats = dict(evaluated=1, lost_wall=int((surface & original.occupied & ~current.occupied).sum()))
            record = dict(seq=seq, separated=current.separated)
            for arm,key in ((original,"old"),(current,"new")):
                edges = np.asarray(arm.edges,float).reshape(-1,2)
                d,near = region(edges*1000,n[:2],offset)
                stats[key+"_inward"] = int((arm.occupied & inward).sum())
                stats[key+"_wall"] = int((arm.occupied & surface).sum())
                stats[key+"_boundary"] = int((near & (d>=150)).sum())
                stats[key+"_affected_frames"] = int(stats[key+"_inward"]>0)
                record[key] = dict(cells=(np.argwhere(arm.occupied)-MID).tolist(), edges=arm.edges)
            totals.update(stats)
            if out:
                print(json.dumps(dict(record,**stats),allow_nan=False),file=out)
    if not totals["scans"]:
        raise ValueError("缺少与 trace.jsonl 对应的本地扫描")
    return dict(run=folder.name,counts=totals,old=original.summary(),new=current.summary())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description="同帧对照近场分离前后占用和规划边界，无运动接口")
    parser.add_argument("folder",type=Path)
    parser.add_argument("--front-only",action="store_true",help="固定侧墙算法，对照正前方点串独立聚类")
    parser.add_argument("--out",type=argparse.FileType("x"),help="逐帧对照 JSONL（新建文件）")
    args = parser.parse_args()
    print(json.dumps(compare(args.folder,args.out,front_only=args.front_only),ensure_ascii=False,indent=2))
