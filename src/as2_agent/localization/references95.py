"""Offline route references and separately labelled inspection views. No pose publication."""
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from as2_agent.localization import map86
from as2_agent.localization import place91
from as2_agent.mapping import fusion92
from as2_agent.inspection.assets85 import ZONE_NAMES
from as2_agent.inspection.semantic85 import STATIONS

HOME = map86.ROOT / "reports" / "inspection" / "references"
SIDES = {"C": "正面", "L": "左侧", "R": "右侧"}


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def store(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(payload)
    Path(f.name).replace(path)


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")


def key(meta):
    # The geometric revision can be identical for two different reference banks.
    return {k: meta[k]["sha256"] for k in ("fusion92", "places91")} | {"revision": meta["revision"]}


def directory(meta):
    uid = hashlib.sha256(encode(key(meta)).encode()).hexdigest()[:20]
    return HOME / uid


def split_station(station):
    if station not in STATIONS:
        raise ValueError("未知巡检站位")
    zone, side = station.rsplit("-", 1)
    return zone, side


def collect(args, folder, meta, refs, out, station, title):
    _, side = split_station(station)
    print("人工换位，程序不发运动指令。", station, title, SIDES[side], flush=True)
    path, frames = map86.capture_query(args, out, title=title+" · "+SIDES[side])
    row = dict(station=station, atlas=key(meta), candidate_only=True, pose=None,
               captured_at=frames[0]["captured_at"], reason="NOT_EVALUATED")
    # Record the operator label before attempting localization. Failed poses are still useful photos.
    store(path/"station.json", encode(row).encode())
    from as2_agent.localization import zone96
    zone, _ = split_station(station)
    if "fusion92" in meta and zone96.semantic_ids(meta,zone):
        pose, report = zone96.localize(folder, frames, meta, zone)
    else:
        print("未标注本区参考，保留全局定位诊断。")
        pose, report = map86.estimate_frames(folder, frames, meta, refs)
    report.update(replay=False, fusion_revision=meta["fusion92"]["sha256"])
    store(path/"relocalize.json", encode(report).encode())
    info = report["fusion92"]
    row.update(pose=report["pose"], reason=info["kind"] if pose is not None else info["reason"])
    store(path/"station.json", encode(row).encode())
    print(station, "已保存三帧原图及点云。", "位置待核对" if pose is None else "仅候选位姿", row["reason"])
    if report.get("localization96"):
        review_one(out, meta, path, report)


def latest_center(out, meta, zone, captured):
    # Replaying old files changes mtimes. Only use the most recent central
    # view taken before this side, within the same short observation series.
    nearby = []
    for path in out.glob("query_*/station.json"):
        src = read(path)
        if src["atlas"]==key(meta) and src["station"]==zone+"-C":
            age = (datetime.fromisoformat(captured)-datetime.fromisoformat(src["captured_at"])).total_seconds()
            if 0<=age<=600:
                nearby.append((age,path.parent))
    if not nearby:
        return None
    _,folder = min(nearby)
    if (folder/"review96.json").is_file():
        src = read(folder/"review96.json")
        if (src["atlas"]==key(meta) and src["station"]==zone+"-C"
                and src["pose"] is not None and src["reason"] in ("SINGLE_REFERENCE","MULTI_REFERENCE")):
            return folder,src["pose"]
    return None


def review_one(out, meta, path, report):
    from as2_agent.localization import zone96
    station = read(path/"station.json")["station"]
    zone,side = split_station(station)
    info = report["localization96"]
    row = dict(atlas=key(meta), station=station, reason=info["reason"], pose=report["pose"],
               diagnostic=info, candidate_only=True)
    if side!="C" and info["reason"]=="NO_CONSENSUS":
        source = latest_center(out,meta,zone,read(path/"station.json")["captured_at"])
        if source is not None:
            center,origin = source
            refs = map86.replay_pairs(center,meta["revision"])
            frames = map86.replay_pairs(path,meta["revision"])
            candidate,checks = zone96.bridge(refs[0],frames,origin)
            row.update(via=center.name,cross_checks=checks)
            if candidate is not None:
                row.update(reason="LINKED_ONLY",pose=candidate.tolist())
    store(path/"review96.json",encode(row).encode())
    print(station,row["reason"],"候选" if row["pose"] is not None else "待复核",row["pose"],flush=True)


def review_zone(out, folder, meta, zone):
    from as2_agent.localization import zone96
    found = []
    for path in out.glob("query_*/station.json"):
        row = read(path)
        if row["atlas"]==key(meta) and split_station(row["station"])[0]==zone:
            found.append((row["station"],row["captured_at"],path.parent))
    if not found:
        raise ValueError("当前地图下没有这个区域的补拍记录。")
    for _,_,path in sorted(found):
        frames = map86.replay_pairs(path,meta["revision"])
        _,report = zone96.localize(folder,frames,meta,zone)
        review_one(out,meta,path,report)



def collected(out, meta):
    for path in sorted(out.glob("query_*/station.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        row = read(path)
        if row["atlas"] != key(meta):
            continue
        zone, side = split_station(row["station"])
        images = []
        for i in range(3):
            name = f"frame{i}.jpg"
            if not (path.parent/name).exists():
                with np.load(path.parent/f"pair_{i}.npz", allow_pickle=False) as pair:
                    store(path.parent/name, pair["jpeg"].tobytes())
            images.append(f"{path.parent.name}/{name}")
        review = path.parent/"review96.json"
        result = read(review) if review.exists() else row
        if result["atlas"]!=row["atlas"] or result["station"]!=row["station"]:
            raise ValueError("站位或参考地图与复核记录不符")
        label = {"SINGLE_REFERENCE":"单个地图视角支持，待独立核验",
                 "MULTI_REFERENCE":"多个地图视角支持，待独立核验",
                 "LINKED_ONLY":"仅通过 C 位照片推算，未直接匹配地图",
                 "NO_CONSENSUS":"未获得一致位置"}.get(result["reason"],result["reason"])
        yield dict(zone=zone, side=side, images=images, role="补拍 · "+("正后方" if row["station"]=="CART-C" else SIDES[side]),
                   note=row["captured_at"]+"　"+label, pose=result["pose"],
                   reason=result["reason"], original_reason=row["reason"])


def route_sources(folder, meta, report):
    """Resolve the two sequence namespaces without mixing poses or tests into the bank."""
    base = {-(r["sample"]+1): (folder/f"sample_{r['sample']:04d}.npz", r["sample_digest"])
            for r in meta["frames"]}
    donor = folder.parent.parent / report["donor"]
    if donor.parent != folder.parent.parent:
        raise ValueError("补充图路径无效")
    manifest = donor/"reference"/"survey.json"
    if manifest.is_file() and hashlib.sha256(manifest.read_bytes()).hexdigest() == report["donor_hash"]:
        extra = read(manifest)
        source = read(donor/"atlas.json")
        raw = donor.parent / source["source"]
        if raw.parent != donor.parent:
            raise ValueError("采样目录无效")
        other = place91.load(manifest.parent, extra)
        fixed = np.flatnonzero(~other.moving)
        if (len(fixed) == len(extra["frames"]) and
                all(np.allclose(other.poses[i], r["pose"]) for i,r in zip(fixed,extra["frames"]))):
            for i, r in zip(fixed, extra["frames"]):
                base[int(other.seq[i])] = (manifest.parent/f"sample_{r['sample']:04d}.npz", r["sample_digest"])
        for n in other.seq[other.moving]:
            paths = list(raw.glob(f"**/motion89/{n:09d}.npz"))
            if len(paths) == 1:
                base[int(n)] = (paths[0], None)
    return base


def export_route_images(folder, meta, report, out, bank):
    base = route_sources(folder, meta, report)
    for n in bank.seq:
        target = out/f"view{n}.jpg"
        if target.exists() or n not in base:
            continue
        path, digest = base[n]
        if not path.exists() or (digest and hashlib.sha256(path.read_bytes()).hexdigest() != digest):
            continue
        with np.load(path, allow_pickle=False) as f:
            if digest or int(f["seq"]) == n:
                store(target, f["jpeg"].tobytes())


def route(folder, meta, out):
    report = fusion92.verify_manifest(folder, meta)
    bank = place91.load(folder, meta)
    export_route_images(folder, meta, report, out, bank)
    atlas = folder.parent
    grid = np.load(atlas/"current.npz", allow_pickle=False)["cells"]
    if map86.digest(grid) != meta["fusion92"]["base_revision"]:
        raise ValueError("沿途图与参考库版本不一致")
    # Use exactly the origin, border and scale of place47.render.
    from place47 import render
    render(out/"route.png", grid)
    h, w = cv2.imread(str(out/"route.png")).shape[:2]
    origin = grid[:, :2].max(0) + 6.5
    rows = []
    for seq, pose, moving in zip(bank.seq, bank.poses, bank.moving, strict=True):
        y, x = (origin - pose[:2] / map86.CELL) * 3
        rows.append(dict(id=int(seq), x=x, y=y, yaw=math.degrees(pose[2]),
                         available=(out/f"view{seq}.jpg").is_file(),
                         pos=pose[:2].round(2).tolist(), moving=bool(moving)))
    return dict(size=[w,h], points=rows, origin=origin.tolist(), cell=map86.CELL)


def publish(out, meta, routes, curated):
    if curated and curated["atlas"] != key(meta):
        raise ValueError("巡检照片属于另一版本参考图")
    zones = {z: dict(name=name, views=[]) for z,name in ZONE_NAMES.items()}
    for z, detail in curated.get("zones", {}).items():
        zones[z].update(detail)
    for item in collected(out, meta):
        zones[item["zone"]]["views"].append(item)
    for item in curated.get("views", []):
        zones[item["zone"]]["views"].append(item)
    data = dict(atlas=key(meta), route=routes, zones=zones, candidate_only=True)
    payload = encode(data)
    store(out/"catalog.json", payload.encode())
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8").replace("/*DATA*/", payload)
    store(out/"index.html", page.encode())
    print("双层参考库", out/"index.html", "仅供核对，不写入导航站位。")


def run(args):
    folder = map86.survey_folder(args).resolve()
    meta = read(folder/"survey.json")
    if "fusion92" not in meta:
        raise ValueError("请通过 --folder 指定融合候选图。")
    refs = map86.load(folder)
    out = directory(meta)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    curated = read(out/"curated.json") if (out/"curated.json").is_file() else {}
    routes = route(folder, meta, out)
    publish(out, meta, routes, curated)
    if getattr(args,"review",None):
        review_zone(out,folder,meta,args.review)
        publish(out,meta,routes,curated)
    for station in args.capture or ():
        zone, _ = split_station(station)
        title = curated.get("zones", {}).get(zone, {}).get("name", ZONE_NAMES[zone])
        try:
            collect(args, folder, meta, refs, out, station, title)
        except KeyboardInterrupt:
            print("已取消，前面保存的站位仍可查看。")
            return 130
        finally:
            publish(out, meta, routes, curated)
    return 0
