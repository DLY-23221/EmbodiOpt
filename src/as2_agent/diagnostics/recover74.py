"""Read legacy SEPARATE fragments and write a review copy outside the live map."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"core"),str(ROOT)]
from as2_agent.mapping.archive74 import boundary76
from map47 import Rolling
from place47 import CELL, atomic, consolidate, render, rot, unpack, valid


def combine(parts):
    """Transform each 5 cm submap once, including rotation about its own origin."""
    base = parts[0][0]
    tables = []
    for pose,rows in parts:
        shift = (pose[:2]-base[:2]) @ rot(base[2]) / CELL
        delta = rows.copy()
        delta[:,:2] = np.rint(rows[:,:2] @ rot(pose[2]-base[2]).T + shift)
        tables.append(delta)
    return consolidate(np.vstack(tables))


def reconstruct(run, folder=None):
    report = run/"report"
    site = json.loads((report/"summary.json").read_text())["site47"]
    if not valid(run.name) or not valid(site["name"]) or site.get("error"):
        raise ValueError("Invalid run or archive")
    folder = folder or ROOT/"maps"/"as2_shared"/site["name"]
    if folder.name != site["name"]:
        raise ValueError("Different named site")
    sessions = site["sessions"]
    if not sessions or any(s["status"]!="SEPARATE" for s in sessions):
        raise ValueError("Only isolated submaps can be reconstructed without duplicate prior votes")
    rolling = Rolling(pose_only=True)
    groups = []
    events = []
    last = epoch = None
    index = 0
    chain = []
    joined = {(a["previous"],a["epoch"]) for a in site.get("archive_joins74",[]) if a["joined"]}
    with (report/"trace.jsonl").open() as trace:
        for r in map(json.loads,trace):
            p = r["path"]
            meta = p.get("map47")
            if not meta:
                rolling.clear(p.get("status","INVALID_INPUT"))
                chain.append(p.get("status","INVALID_INPUT"))
                continue
            g = SimpleNamespace(diag=p,twist=p["twist"])
            pose = np.asarray(p["odom30"],float)
            if rolling.update(g,pose,r["t_s"],r["seq"]) is None:
                raise ValueError("Invalid clock in trace")
            now = p["map47"]
            if epoch == meta["epoch"]:
                if now["reset"]:
                    raise ValueError("Unexpected discontinuity inside an archived segment")
                last = p
                chain.clear()
                continue
            if (epoch,meta["epoch"]) in joined:
                events.append(dict(seq=r["seq"],epoch=meta["epoch"],joined=True,reason="ALREADY_SAVED"))
                epoch,last = meta["epoch"],p
                chain.clear()
                continue
            name = f"{run.name}_{meta['epoch']}.npz"
            if index>=len(sessions) or sessions[index]["version"]!=name:
                raise ValueError("Missing or out-of-order submap")
            rows = unpack(folder/name)
            if last is None:
                groups.append([])
            else:
                event = boundary76(last,p,meta["epoch"]-epoch,chain)
                if meta.get("reset")=="POSE_JUMP" and now.get("reverse_spike74"):
                    event = dict(joined=True,reason="VELOCITY_SPIKE",reset="POSE_JUMP")
                if meta["epoch"]!=epoch+1 and "gap_epochs" not in event:
                    event = dict(joined=False,reason="EPOCH_GAP")
                events.append(dict(event,seq=r["seq"],epoch=meta["epoch"]))
                if not event["joined"]:
                    groups.append([])
            groups[-1].append((pose,rows))
            epoch,last = meta["epoch"],p
            chain.clear()
            index += 1
    if index != len(sessions):
        raise ValueError("Incomplete trace")
    return groups,events


def recover(run):
    groups,events = reconstruct(run)
    out = run/"local"/"recovered74"
    out.mkdir(parents=True,exist_ok=False)
    result = dict(run=run.name,source_segments=sum(map(len,groups)),events=events,review_only=True,maps=[])
    for j,parts in enumerate(groups,1):
        rows = combine(parts)
        stem = out/f"map_{j:02d}"
        atomic(stem.with_suffix(".npz"),rows)
        render(stem.with_suffix(".png"),rows)
        result["maps"].append(dict(name=stem.name,cells=len(rows),segments=len(parts)))
    (out/"audit.json").write_text(json.dumps(result,indent=2))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path,nargs="+")
    for item in parser.parse_args().runs:
        print(json.dumps(recover(item)),flush=True)
