"""Build a self-contained inspection overlay. No DDS and no writes to the atlas."""
import argparse
import base64
import csv
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "core"))

from as2_agent.mapping import cleanup99
from as2_agent.mapping import passage99
from as2_agent.inspection import semantic85
from as2_agent.navigation.grid50 import B, D, L, rot
from path6 import MID, N


def contributors(xy, lo, shape):
    """2 cm cells with positive area inside a 5 cm planning square."""
    start = np.maximum(0, (xy*50-25)//20-lo)
    end = np.minimum(shape, (xy*50+24)//20-lo+1)
    return [int(i*shape[1]+j) for i in range(start[0], end[0]) for j in range(start[1], end[1])]


def mask(values):
    out = np.zeros((N, N), bool)
    if len(values):
        ij = np.asarray(values, int).reshape(-1, 2)+MID
        out[tuple(ij[((ij >= 0) & (ij < N)).all(axis=1)].T)] = True
    return out


def encode(b):
    return base64.b64encode(b).decode("ascii")


def build(atlas, run, frames):
    meta, grid, lo, tags, _ = passage99.inputs(atlas)
    report = run/"report"
    mission = json.loads((report/"summary.json").read_text())["mission78"]
    revision = meta["revision"]
    if mission["revision"] != revision:
        raise ValueError("实验和底图版本不一致")
    snap = semantic85._Snapshot(atlas, revision)
    marked = np.asarray(snap.occupied | snap.walls, bool)
    xy = np.argwhere(marked)+snap.lo
    centres = xy*D
    counts = np.zeros((len(xy), 3), np.int32)
    info, track = {}, []
    registered = 0
    # Match route_review85.conflicts: take one observation per atlas centre
    # per registered scan. An endpoint takes precedence over a floor return.
    with (report/"trace.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            path = row.get("path") or {}
            p = (row.get("mission78") or {}).get("pose85")
            live = row.get("map17") or {}
            if (not p or not path.get("registered") or "floor50" not in live
                    or len(p) != 3 or not np.isfinite(p).all()):
                continue
            registered += 1
            pose = np.asarray(p, float)
            rotation = rot(pose[2])
            local = (centres-pose[:2]) @ rotation
            ij = np.rint(local/D).astype(int)+MID
            near = np.flatnonzero((ij.min(axis=1) >= 0) & (ij.max(axis=1) < N))
            sel = tuple(ij[near].T)
            confirmed = path.get("evidence19", {}).get("confirmed", [])
            hits = mask(confirmed)[sel]
            warning = mask(live["weak"]+live["drops"]+live["occ"]+live.get("distant63", []))[sel]
            floor = mask(live["floor50"])[sel]
            counts[near, 0] += floor & ~hits & ~warning
            counts[near, 1] += hits
            counts[near, 2] += warning & ~hits
            if not track or np.linalg.norm(pose[:2]-track[-1][1:]) > .045:
                track.append([row["seq"], *pose[:2].round(4).tolist()])
            if row["seq"] in frames:
                right = np.where(local[:, 1] < 0, np.hypot(*local.T), np.inf)
                j = int(np.argmin(right))
                group = contributors(xy[j], lo, grid.shape)
                target = dict(xy=xy[j].tolist(), body=local[j].tolist(),
                              ids=[i for i in group if grid.flat[i] == 100])
                info[row["seq"]] = dict(seq=row["seq"], t=round(row["t_s"], 2),
                    pose=p, target=target, floor=live["floor50"], hits=confirmed,
                    phase=(row.get('seek57') or {}).get("phase", ""))
    if set(info) != set(frames):
        raise ValueError("所选帧缺少有效地图位姿或雷达记录")
    with (report/"nav50.jsonl").open() as f:
        for line in f:
            nav = json.loads(line)
            if nav["seq"] in info:
                info[nav["seq"]]["edges"] = nav.get("edges", [])
    hud = run/"media"/"hud"
    if (hud/"frames.csv").is_file():
        with (hud/"frames.csv").open() as f:
            shots = list(csv.DictReader(f))
        for seq, frame in info.items():
            if not shots:
                continue
            shot = min(shots, key=lambda q: abs(int(q["seq"])-seq))
            jpg = hud / f"{int(shot['index']):06d}.jpg"
            if jpg.is_file() and abs(int(shot["seq"])-seq) <= 18:
                frame.update(photo_seq=int(shot["seq"]), photo=encode(jpg.read_bytes()))
    marks = json.loads((atlas/"marks.json").read_text())
    home = json.loads((atlas/"home99.json").read_text()) if (atlas/"home99.json").exists() else {}
    labels = np.where(grid == 0, 8, np.where(grid == 100, tags, 0)).astype("u1")
    return dict(base=cleanup99.identity(grid, lo, tags, revision), atlas=atlas.name, run=run.name,
                labels=encode(labels.tobytes()), stations=snap.data["stations"],
                zones={k:dict(polygon=v["polygon"], door=v.get("door", []))
                       for k,v in snap.data["zones"].items()},
                home=home.get("pose") if home.get("revision") == revision else None,
                frames=[info[k] for k in frames], track=track, half=[L, B], samples=registered,
                axes=marks["axes_deg"], counts=np.column_stack((xy, counts))[counts.any(1)].tolist())


def render(data, output):
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with output.open("x", encoding="utf-8") as page:
        page.write(template.replace("__ATLAS_REVIEW__", payload.replace("<", r"\u003c")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    args = parser.parse_args()
    render(build(args.atlas, args.run, args.frames), args.output)
