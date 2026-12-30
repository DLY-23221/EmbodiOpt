"""Read-only lab pose checks, localization trials and archive diagnostics.

Use 'schema' for the manual JSON format. Only measured trials can pass a gate.
Archive candidates never enter the live registration or planning path.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from as2_agent.inspection.assets85 import ATLAS_STATIONS, EXPECTED, ZONE_NAMES

from as2_agent import ROOT
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "core"))

LAB_MAP = ROOT / "maps/as2_shared/lab/current.npz"
CART = {"START": 5, "CART-C": 5}
LAB = dict.fromkeys(ZONE_NAMES, 4)
ARRIVAL_M = .10
CART_RADIUS_M = .30
CART_FACE_RADIUS_M = CART_RADIUS_M + .10
HOME_RADIUS_M = .30
HOME_FACE_RADIUS_M = HOME_RADIUS_M + .10
HOME_ADJUST_RADIUS_M = HOME_FACE_RADIUS_M + .10  # Local correction only, never an arrival radius.
HOME_HEADING_RAD = math.radians(10)
ARRIVAL_RAD = .06
EQUIPMENT_STATIONS = frozenset(zone+"-C" for zone in EXPECTED)
EQUIPMENT_HEADING_RAD = math.radians(15)


def heading_limit(station):
    """Shared by the motion process and the per-photo report check."""
    if station in EQUIPMENT_STATIONS:
        return EQUIPMENT_HEADING_RAD
    return HOME_HEADING_RAD if station=="HOME" else ARRIVAL_RAD


def blocked_view(station, angle):
    """A blocked pivot can yield a photo only if the taught bearing is in view."""
    if station not in EQUIPMENT_STATIONS or not math.isfinite(angle):
        return False
    # Use the same central projection domain as depth43.project_pair. This
    # tests a bearing only. The actual inventory must be visible in the photos.
    from depth43 import RC,R2MAX
    x,y,z=np.array([math.cos(angle),math.sin(angle),0.])@RC
    return bool(z>0 and x*x+y*y<R2MAX*z*z)


def arrival_radius(station, entry_m=None, *, atlas=False):
    """Only a recorded entry on this visit allows the extra 10 cm of turn drift."""
    if station=="CART-C" or (atlas and station in ATLAS_STATIONS):
        inner,outer=CART_RADIUS_M,CART_FACE_RADIUS_M
    elif station=="HOME":
        inner,outer=HOME_RADIUS_M,HOME_FACE_RADIUS_M
    else:
        return ARRIVAL_M
    return outer if type(entry_m) in (float,int) and 0 <= entry_m <= inner else inner


def cart_photo_radius(entry_m):
    return arrival_radius("CART-C",entry_m)


def station_error(pose,goal):
    """Position and signed heading error in the lab map, in metres and radians."""
    return math.dist(pose[:2],goal[:2]), math.remainder(goal[2]-pose[2],math.tau)


def _number(x):
    return type(x) in (int, float) and -sys.float_info.max <= x <= sys.float_info.max


def _pose(x):
    return isinstance(x, (list, tuple)) and len(x) == 3 and all(_number(v) for v in x)


def _positive(x):
    return type(x) is int and x > 0


def _revision(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def valid_pose(r, site="lab", *, map_revision=None):
    """Return a copy in metres and radians, with freshness in the scan clock."""
    if not isinstance(r, dict) or site != "lab":
        return None
    d, place = r.get("path"), r.get("place57")
    if not isinstance(d, dict) or not isinstance(place, dict):
        return None
    meta, p = d.get("map47"), place.get("pose85")
    proof, match = place.get("registration70", {}), r.get("match60", {})
    if not all(isinstance(x, dict) for x in (meta, p, proof, match)):
        return None
    if (d.get("registered") is not True or meta.get("reset") or d.get("status", "OK") != "OK"
            or place.get("name", site) != site or p.get("site") != site
            or r.get("site47", "ALIGNED") != "ALIGNED"
            or match.get("name", site) != site or match.get("result", "ALIGNED") != "ALIGNED"):
        return None
    if "revision85" in place and not _revision(place["revision85"]):
        return None
    if map_revision is not None and place.get("revision85") != map_revision:
        return None
    epoch, stamp, verified = p.get("epoch"), p.get("scan_ns"), p.get("verified_ns")
    if not all(_positive(x) for x in (epoch, stamp, verified)):
        return None
    if not 0 <= stamp - verified <= 1_500_000_000:
        return None
    for value in (meta.get("epoch"), place.get("epoch", epoch)):
        if not _positive(value) or value != epoch:
            return None
    if "scan_ns" not in d and "scan_ns" not in proof and "scan_ns" not in place:
        return None
    for obj in (d, place, proof):
        val = obj.get("scan_ns", stamp)
        if not _positive(val) or val != stamp:
            return None
    if "registration70" in place and (
            not _positive(proof.get("matches")) or proof["matches"] < 26
            or not _positive(proof.get("verified_ns")) or proof["verified_ns"] != verified
            or "scan_ns" not in proof):
        return None
    return list(p["pose"]) if _pose(p.get("pose")) else None


def manual_schema():
    """One JSON array per independent set of measured starts."""
    return dict(
        format="每组实测使用一个 JSON 数组，每次独立起步一行，失败也保留",
        files=dict(CART="validation-cart.json", LAB="validation-full.json"),
        CART=CART, LAB=LAB,
        fields=dict(station="按分组填写地点编号", run_id="唯一的起步记录编号",
                    map_revision="lab 底图栅格的 SHA-256，与语义地图 revision 相同",
                    measured="现场实测填 true", success="是否完成定位，布尔值",
                    wrong_room="是否匹配到错误房间，布尔值", seconds="起步到结果的秒数",
                    reference_pose="用墙角或门框独立实测的 [x, y, yaw]，单位米和弧度",
                    pose="定位输出的 [x, y, yaw]，失败填 null"),
        template=dict(station=None, run_id=None, map_revision=None, measured=False, success=None,
                      wrong_room=None, seconds=None, reference_pose=None, pose=None))


def evaluate_loc(records, map_revision=None):
    """Validate one full group. Recompute errors from independent references."""
    def fail(reason):
        return dict(passed=False, reason=reason)

    if not isinstance(records, list) or len(records) not in (sum(CART.values()), sum(LAB.values())):
        return fail("INVALID_COUNT")
    expected = CART if len(records) == sum(CART.values()) else LAB
    seen, refs, counts = set(), {}, Counter()
    distances, angles = [], []
    wrong = 0
    for r in records:
        if not isinstance(r, dict) or r.get("measured") is not True or r.get("site", "lab") != "lab":
            return fail("NOT_MEASURED")
        revision = r.get("map_revision")
        if not _revision(revision):
            return fail("INVALID_REVISION")
        if map_revision is None:
            map_revision = revision
        if revision != map_revision:
            return fail("REVISION_MISMATCH")
        station, run = r.get("station"), r.get("run_id")
        if not isinstance(station, str) or station not in expected:
            return fail("INVALID_STATION")
        if not isinstance(run, str) or not run.strip() or run.strip() in seen:
            return fail("INVALID_RUN_ID")
        seen.add(run.strip())
        counts[station] += 1
        ref, pose, seconds = r.get("reference_pose"), r.get("pose"), r.get("seconds")
        if (type(r.get("success")) is not bool or type(r.get("wrong_room")) is not bool
                or not _number(seconds) or seconds <= 0 or not _pose(ref)
                or "pose" not in r or not (_pose(pose) if r["success"] else pose is None)):
            return fail("INVALID_MEASUREMENT")
        xy = tuple(ref[:2])
        if refs.setdefault(xy, station) != station:
            return fail("REUSED_REFERENCE")
        wrong += int(r["wrong_room"])
        if r["success"] and not r["wrong_room"] and seconds <= 30:
            distance = math.dist(ref[:2], pose[:2])
            delta = ref[2] - pose[2]
            if not math.isfinite(distance) or not math.isfinite(delta):
                return fail("INVALID_MEASUREMENT")
            distances.append(distance)
            angles.append(abs(math.degrees(math.remainder(delta, math.tau))))
    if counts != expected:
        return fail("INCOMPLETE_STATIONS")
    n = len(distances)
    # Nearest rank over successful trials. At least 95% must localize.
    k = math.ceil(.95 * n) - 1
    pos = sorted(distances)[k] if n else None
    yaw = sorted(angles)[k] if n else None
    passed = (wrong == 0 and n >= math.ceil(.95 * len(records))
              and pos <= .15 + 1e-12 and yaw <= 5 + 1e-12)
    return dict(passed=passed, scope="CART" if expected is CART else "LAB",
                map_revision=map_revision, counts=dict(counts), successes=n, wrong_rooms=wrong,
                position_p95_m=pos, yaw_p95_deg=yaw,
                reason="WRONG_ROOM" if wrong else ("PASS" if passed else "LIMITS"))


def align_scan(fixed, near):
    """Offline likelihood-field search in 5 cm cells, independent of match60.

    Search a local scan centred on zero. Score the distance to occupied
    structure at every translation, without treating unobserved rays as free.
    """
    import cv2
    from scipy.spatial import cKDTree

    from place47 import rot, similar

    start = time.perf_counter()
    fixed = np.unique(np.asarray(fixed, float).reshape(-1, 2), axis=0)
    near = np.unique(np.asarray(near, float).reshape(-1, 2), axis=0)
    near = near[(abs(near) < 48).all(axis=1)]
    info = dict(features=len(near), fixed_features=len(fixed), diagnostic_only=True)

    def finish(reason):
        return dict(info, reason=reason, elapsed_ms=round(1000 * (time.perf_counter() - start), 3))

    if min(len(near), len(fixed)) < 12:
        return finish("TOO_FEW_FEATURES")
    info["span_cells"] = np.ptp(near, axis=0).tolist()
    info["variance_cells2"] = np.linalg.eigvalsh(np.cov(near.T)).tolist()
    if info["variance_cells2"][0] < 9:
        return finish("LINEAR_GEOMETRY")
    if not np.isfinite(fixed).all() or max(np.ptp(fixed, axis=0)) > 1440:
        return finish("EXTENT")

    # Pad both axes for partial scans near the map edge.
    lo = np.floor(fixed.min(0)).astype(int) - 70
    cells = np.rint(fixed - lo).astype(int)
    grid = np.ones(tuple(cells.max(0) + 71), np.uint8)
    grid[tuple(cells.T)] = 0
    dist = cv2.distanceTransform(grid, cv2.DIST_L2, 5)
    field = np.exp(-.5 * dist**2)
    options = []
    for degrees in range(-180, 180, 5):
        yaw = math.radians(degrees)
        points = np.rint(near @ rot(yaw).T).astype(int)
        corner = points.min(0)
        kernel = np.zeros(tuple(points.max(0) - corner + 1), np.float32)
        kernel[tuple((points - corner).T)] = 1
        scores = cv2.matchTemplate(field, kernel, cv2.TM_CCORR) / kernel.sum()
        for _ in range(2):
            _, score, _, (j, i) = cv2.minMaxLoc(scores)
            tf = np.r_[lo + [i, j] - corner, yaw]
            options.append((score, tf))
            scores[max(0, i-3):i+4, max(0, j-3):j+4] = 0
    options.sort(key=lambda x: -x[0])
    score, tf = options[0]
    other = next((v for v, t in options if not similar(t, tf)), None)
    info.update(score=round(score, 5), runner_up=other,
                candidate_xy_cells_yaw_rad=tf.tolist())
    residual, ids = cKDTree(fixed).query(near @ rot(tf[2]).T + tf[:2])
    good = residual <= 1.7
    info.update(inliers=int(good.sum()), conflicts=int((~good).sum()),
                distinct=len(np.unique(ids[good])))
    if score < .60 or good.mean() < .70 or info["distinct"] < .5 * len(near):
        return finish("LOW_SCORE")
    if other is not None and score - other < .08:
        return finish("AMBIGUOUS_POSE")
    info["transform_xy_cells_yaw_rad"] = tf.tolist()
    return finish("CANDIDATE")


def _fragment(fixed, path):
    """Crop the densest local window of repeated structure from an isolated run."""
    from scipy.spatial import cKDTree

    from as2_agent.navigation.maps57 import match60
    from place47 import features, rot, unpack

    live = features(unpack(path))
    center = np.zeros(2, int)
    if len(live) and (abs(live) >= 48).any():
        counts = cKDTree(live).query_ball_point(live, 47, p=np.inf, return_length=True)
        center = live[counts.argmax()]
    crop = live[(abs(live - center) < 48).all(axis=1)]
    baseline = {}
    start = time.perf_counter()
    tf = match60(fixed, crop, baseline)
    baseline["elapsed_ms"] = round(1000 * (time.perf_counter() - start), 3)
    if tf is not None:
        baseline["transform_xy_cells_yaw_rad"] = tf.tolist()
    info = align_scan(fixed, crop - center)
    info.update(version=path.name, center_cells=center.tolist(), total_features=len(live),
                baseline60=baseline)
    for key in ("candidate_xy_cells_yaw_rad", "transform_xy_cells_yaw_rad"):
        if key in info:
            tf = info[key]
            tf[:2] = (np.asarray(tf[:2]) - center @ rot(tf[2]).T).tolist()
    return info


def replay(summary, map_path=LAB_MAP, fallback=False):
    """Read a summary or run directory. Never open Catalogue or merge archives."""
    from place47 import features, unpack

    summary = Path(summary)
    if summary.is_dir():
        if (summary / "report").is_dir():
            summary = summary / "report"
        summary = summary / "summary.json"
    site = json.loads(summary.read_text(encoding="utf-8")).get("site47")
    if not isinstance(site, dict) or site.get("name") != "lab":
        raise ValueError("缺少 lab 定位记录")
    checks, sessions = site.get("checks60", []), site.get("sessions", [])
    candidates = [c for check in checks for c in check.get("candidates", [])]
    result = dict(summary=str(summary), results=dict(Counter(c.get("result") for c in checks)),
                  reasons=dict(Counter(c.get("reason") for c in candidates)),
                  checks60=checks, sessions=sessions, registration76=site.get("registration76", []),
                  error=site.get("error"), fallback=[])
    if fallback:
        path = Path(map_path)
        rows = unpack(path)
        fixed = features(rows)
        result["comparison_revision"] = hashlib.sha256(rows.tobytes()).hexdigest()
        for session in sessions:
            if session.get("status") != "SEPARATE":
                continue
            name = session.get("version")
            if (not isinstance(name, str) or Path(name).name != name or not name.endswith(".npz")
                    or name == path.name or (path.parent / name).is_symlink()):
                raise ValueError("无效的独立片段文件名")
            try:
                info = _fragment(fixed, path.parent / name)
            except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile) as exc:
                info = dict(version=name, reason="UNAVAILABLE", error=type(exc).__name__)
            result["fallback"].append(info)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="实验室定位离线诊断与实测验收")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schema", help="查看实测记录格式")
    diag = sub.add_parser("replay", help="回放 summary.json 或任务目录")
    diag.add_argument("summary", type=Path)
    diag.add_argument("--fallback", action="store_true", help="对独立片段做离线扫描匹配")
    diag.add_argument("--map", type=Path, default=LAB_MAP)
    validate = sub.add_parser("validate", help="验收实测 JSON 数组")
    validate.add_argument("records", type=Path)
    ref = validate.add_mutually_exclusive_group()
    ref.add_argument("--revision", help="指定预期的底图 SHA-256")
    ref.add_argument("--map", type=Path, default=LAB_MAP)
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            data = manual_schema()
        elif args.command == "replay":
            data = replay(args.summary, args.map, args.fallback)
        else:
            from place47 import unpack

            revision = args.revision
            if revision is None:
                revision = hashlib.sha256(unpack(args.map).tobytes()).hexdigest()
            data = evaluate_loc(json.loads(args.records.read_text(encoding="utf-8")), revision)
        print(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
        return int(data.get("passed") is False)
    except (ValueError, OSError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
