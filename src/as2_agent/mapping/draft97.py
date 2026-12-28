"""Build a reviewable inspection layer from labelled, localized photos, offline."""
import re
from pathlib import Path
import tempfile

import numpy as np

from as2_agent.mapping import fusion92
from as2_agent.localization import map86
from as2_agent.localization import place91
from as2_agent.localization import references95 as refs
from as2_agent.inspection import semantic85 as sem
from as2_agent.inspection.assets85 import EXPECTED, ZONE_NAMES
from as2_agent.localization.zone96 import load_ref


def estimate(points, pose):
    """Estimate the visible surface only. A broad or empty region stays unplaced."""
    points = np.asarray(points, float).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points):
        center = np.median(points[:, :2], axis=0)
        near = points[np.linalg.norm(points[:, :2] - center, axis=1) <= .20]
        if len(near) >= max(5, .6 * len(points)):
            xy = np.median(map86.world_points(near, pose)[:, :2], axis=0)
            return dict(xy=xy.round(3).tolist(), support=len(near), total=len(points))
    return dict(xy=None, support=0, total=len(points))


def validate(root, key, layer):
    if layer.get("candidate_only") is not True or layer.get("atlas") != key:
        raise ValueError("需要同一融合图和参考库导出的候选标注")
    snap = sem._Snapshot(root)
    snap.validate(layer)
    for zone in layer["zones"].values():
        for field in ("photo", "station_photo"):
            if field in zone and not re.fullmatch(r"view-?\d+\.jpg|query_[a-z0-9_]+/frame0\.jpg", zone[field]):
                raise ValueError("只能选择本地图集内的参考照片")
        for mark in zone.get("landmarks", []):
            if mark["xy"] is not None:
                snap.index(sem._numbers(mark["xy"], 2))
    return layer


def observation(folder, meta, bank, out, zone, source):
    """Use measured photo poses only, never an unlocated photo or array index."""
    if isinstance(source, str):
        if not source.startswith("query_") or Path(source).name != source:
            raise ValueError("补拍记录名无效")
        row = refs.read(out/source/"review96.json")
        if (row["atlas"] != refs.key(meta) or row["station"] != zone+"-C"
                or row["reason"] not in ("SINGLE_REFERENCE", "MULTI_REFERENCE") or row["pose"] is None):
            raise ValueError("补拍视角未直接匹配当前区域和底图")
        with np.load(out/source/"pair_0.npz", allow_pickle=False) as pair:
            raw = pair["raw"]
        pose, image, kind = row["pose"], source+"/frame0.jpg", row["reason"]
    else:
        idx, = np.flatnonzero(bank.seq == source)
        pose, image = bank.poses[idx].tolist(), f"view{source}.jpg"
        ref = load_ref(folder, meta, source, ())
        if ref is None:
            view = bank.views[idx]
            return pose, image, "TRANSFERRED", view["xyz"], view["uv"], view["uv"]
        raw, kind = ref["points"], "KEYFRAME"
    _, xyz, uv, alternate = map86.project_pair(raw)
    return pose, image, kind, xyz, uv, alternate


def build(folder, meta, bank, out, marks):
    key = refs.key(meta)
    if marks.get("atlas") != key:
        raise ValueError("照片标注属于另一版本参考图")
    layer = sem._blank(meta["fusion92"]["base_revision"])
    layer.update(candidate_only=True, atlas=key)
    for name, note in marks["zones"].items():
        pose, photo, kind, xyz, uv, alt = observation(folder, meta, bank, out, name, note["source"])
        zone = layer["zones"][name]
        zone.update(polygon=note.get("polygon", []), photo=photo, source=kind,
                    note=note["note"], expected=EXPECTED.get(name), landmarks=[])
        for label, box in note.get("boxes", {}).items():
            x, y, u, v = sem._numbers(box, 4)
            def inside(p):
                return (p[:,0]>=x)&(p[:,0]<=u)&(p[:,1]>=y)&(p[:,1]<=v)
            hit = estimate(xyz[inside(uv)&inside(alt)], pose)
            zone["landmarks"].append(dict(label=label, box=box, **hit))
        if name == "MEETING":
            zone["door"] = note.get("door", [])
        station = note.get("station_source", note["source"])
        if station != note["source"]:
            pose, photo, kind, *_ = observation(folder, meta, bank, out, name, station)
        zone.update(station_photo=photo, station_source=kind)
        layer["stations"][name+"-C"] = pose
    return validate(folder.parent, key, layer)


def check_paths(root, layer):
    """Exercise the existing planner with the draft room walls, in isolation."""
    start = layer["stations"].get("CART-C")
    results = {}
    if start is None:
        return results
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        (scratch/"current.npz").symlink_to((root/"current.npz").resolve())
        (scratch/"semantic.json").write_text(refs.encode(layer))
        for site, goal in layer["stations"].items():
            if site == "CART-C":
                continue
            try:
                route = sem.plan(scratch, start, goal, expected_revision=layer["revision"])
                results[site] = dict(points=len(route), length_m=round(float(
                    np.linalg.norm(np.diff(route, axis=0), axis=1).sum()), 2))
            except ValueError as err:
                results[site] = dict(reason=str(err))
    return results


def run(args):
    folder = map86.survey_folder(args).resolve()
    meta = refs.read(folder/"survey.json")
    if "fusion92" not in meta:
        raise ValueError("请用 --folder 指定已建参考库的融合图")
    fusion92.verify_manifest(folder, meta)
    key, out = refs.key(meta), refs.directory(meta)
    marks = out/"marks.json"
    if args.edits:
        layer = validate(folder.parent, key, refs.read(args.edits))
    elif marks.is_file():
        layer = build(folder, meta, place91.load(folder, meta), out, refs.read(marks))
    else:
        layer = sem._blank(meta["fusion92"]["base_revision"])
        layer.update(atlas=key, candidate_only=True)
        print("当前参考库没有照片标注，已准备空白图，可直接在图上选点。")
    out.mkdir(parents=True, exist_ok=True)
    prefix = "revised" if args.edits else "draft"
    if args.edits and args.edits.resolve() == (out/"revised.json").resolve():
        raise ValueError("请另存编辑文件，以免覆盖输入")
    checks = check_paths(folder.parent, layer)
    refs.store(out/(prefix+".json"), refs.encode(layer).encode())
    refs.store(out/(prefix+"-paths.json"), refs.encode(checks).encode())
    sem.render(folder.parent, out/(prefix+".html"), draft=layer)
    for key, name in ZONE_NAMES.items():
        hits = layer["zones"][key].get("landmarks", [])
        site = key+"-C"
        print(name, "候选站位" if site in layer["stations"] else "待标注",
              "有位置的标记", sum(h["xy"] is not None for h in hits), "/", len(hits),
              checks.get(site, ""))
    print("离线草稿，未修改巡检底图", out/(prefix+".html"))
    return 0
