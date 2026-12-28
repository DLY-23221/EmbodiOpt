"""Offline doorway hypotheses only. Never install the experiment as a lab map."""
import base64
import hashlib
import io
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from as2_agent.mapping import draft97
from as2_agent.mapping import fusion92
from as2_agent.navigation import lattice50 as lattice
from as2_agent.localization import map86
from as2_agent.localization import place91
from as2_agent.localization import references95 as refs
from as2_agent.inspection import semantic85 as sem
from depth43 import ROT, TL
from link43 import xyz
from place47 import atomic

HEIGHTS = [-.13, .03, .19, .45]  # body-frame z, metres


def rays(cells, origin, points):
    """Count endpoints and rays actually crossing each candidate at three heights."""
    delta = points - origin
    distance = np.linalg.norm(delta[:, :2], axis=1)
    unit = delta / np.maximum(distance[:, None], 1e-9)
    passes = np.zeros((len(cells), 3), int)
    hits = np.zeros(len(cells), int)
    for i, (x, y) in enumerate(cells - origin[:2]):
        along = unit[:, 0]*x + unit[:, 1]*y
        across = unit[:, 0]*y - unit[:, 1]*x
        through = (along > .20) & (np.abs(across) < .02) & (along < distance - .10)
        z = origin[2] + along[through]*unit[through, 2]
        passes[i] = np.histogram(z, HEIGHTS)[0]
        end = ((np.abs(delta[:, 0]-x) <= sem.CELL/2) &
               (np.abs(delta[:, 1]-y) <= sem.CELL/2))
        hits[i] = np.count_nonzero(end & (points[:, 2] >= HEIGHTS[0]) & (points[:, 2] <= HEIGHTS[-1]))
    return passes, hits


def recheck(ids, passes, hits):
    """Contradiction, not clearance. Require independent evidence from both surveys."""
    clear = (passes >= 5).all(2) & (hits == 0)
    base = np.asarray(ids) < 0
    return (clear[base].any(0) & clear[~base].any(0) &
            (hits.max(0) <= 3) & ((hits > 0).sum(0) <= 1))


def views(folder, meta, report, bank, out, center):
    files = refs.route_sources(folder, meta, report)
    for seq, pose in zip(bank.seq, bank.poses):
        origin = map86.world_points([TL], pose)[0]
        if np.linalg.norm(origin[:2]-center) > 2.5:
            continue
        if seq not in files:
            raise ValueError(f"缺少门区点云 {seq}")
        path, digest = files[seq]
        buf = path.read_bytes()
        if digest and hashlib.sha256(buf).hexdigest() != digest:
            raise ValueError(f"关键帧已变化 {seq}")
        with np.load(io.BytesIO(buf), allow_pickle=False) as sample:
            if digest:
                raw = sample["raw"]
            else:
                if int(sample["seq"]) != seq or (out/f"view{seq}.jpg").read_bytes() != sample["jpeg"].tobytes():
                    raise ValueError(f"行走参考帧不匹配 {seq}")
                raw = xyz(sample["cdr"].tobytes(), int(sample["stamp_ns"]))
        body = raw @ ROT["CAD_Z90"].T + TL
        valid = (body[:, 0] > .54) & np.isfinite(body).all(1)
        yield int(seq), origin, map86.world_points(body[valid], pose)


def basis(jambs):
    axis = jambs[1] - jambs[0]
    width = np.linalg.norm(axis)
    tangent = axis / width
    return jambs.mean(0), tangent, np.array([-tangent[1], tangent[0]]), width


def hypothesis(rows, evidence, jambs, scans):
    """Alter only a scratch copy. Unknown, jambs, structure and drops stay blocked."""
    if (str(evidence["revision"]) != map86.digest(rows) or
            not np.array_equal(rows[:, :2], evidence["xy"])):
        raise ValueError("栅格证据与底图版本或顺序不一致")
    center, tangent, normal, width = basis(jambs)
    q = rows[:, :2]*sem.CELL - center
    side, along = np.abs(q @ tangent), q @ normal
    strip = ((along >= -.7) & (along <= 1.25) & (side < width/2+.20)
             & ((side < width/2-.08) | (np.abs(along) > .09)))
    eligible = (strip & (rows[:, 3] == 0) & (rows[:, 4] > 0) &
                (evidence["structure"] == 0) & (evidence["floor"] >= 10) &
                np.isin(evidence["layer"], ["PROTECTED", "RECHECK"]))
    indices = np.flatnonzero(eligible)
    cells = rows[indices, :2]*sem.CELL
    ids, passes, hits = [], [], []
    for seq, origin, points in scans:
        crossing, count = rays(cells, origin, points)
        ids.append(seq)
        passes.append(crossing)
        hits.append(count)
    if not ids:
        raise ValueError("门区缺少可复核的视角")
    passes, hits = np.array(passes), np.array(hits)
    selected = recheck(ids, passes, hits)
    changed = indices[selected]
    candidate = rows.copy()
    candidate[changed, 4] = 0
    candidate[changed, 2] = np.minimum(evidence["floor"][changed], 255)
    audit = dict(scans=ids, tested=len(indices), disputed=len(changed), heights_m=HEIGHTS,
                 cells=rows[indices, :2].tolist(), historical_hits=evidence["hits"][indices].tolist(),
                 candidate_mask=selected.tolist(), through=passes.tolist(), endpoints=hits.tolist())
    return candidate, audit


def margin(tree, poses):
    """Screen poses with the same footprint and cell padding as lattice50.sweep."""
    neighbors = tree.query_ball_point(poses[:, :2], .65)
    count = [len(q) for q in neighbors]
    result = np.full(len(poses), .10)
    if sum(count):
        idx = np.repeat(np.arange(len(poses)), count)
        x, y = (tree.data[np.concatenate(neighbors).astype(int)] - poses[idx, :2]).T
        c, s = np.cos(poses[idx, 2]), np.sin(poses[idx, 2])
        gap = np.maximum(np.abs(x*c+y*s)-lattice.L, np.abs(y*c-x*s)-lattice.B)
        np.minimum.at(result, idx, gap - lattice.D/2*(abs(c)+abs(s)) - .009)
    return result


def crossing(floor, lo, jambs, seats, *, door):
    """Align outside, clear the jambs, arc toward the table, then check both turns."""
    if door != "OPEN":
        return None
    center, tangent, normal, width = basis(jambs)
    if width <= 2*lattice.B or ((seats-center) @ normal <= 0).any():
        return None
    blocked = (np.argwhere(np.pad(floor, 1) == 0) + lo - 1)*sem.CELL
    tree = cKDTree(blocked)
    scene = SimpleNamespace(hits=blocked)
    heading = math.atan2(normal[1], normal[0])
    sign = 1 if (seats.mean(0)-center) @ tangent >= 0 else -1
    # Cheap straight prefix filter. Full resampling and collision checks follow.
    offsets = np.arange(-16,17)*.005
    yaw = heading+np.deg2rad(np.arange(-15,16))
    h, off = (a.ravel() for a in np.meshgrid(yaw, offsets))
    u = np.column_stack([np.cos(h),np.sin(h)])
    centers = center+off[:,None]*tangent
    mask = np.arange(len(h))
    for d in (0.,-.30,.15,-.55,-.86):
        test = np.column_stack([centers[mask]+u[mask]*d, h[mask]])
        mask = mask[margin(tree,test)>0]
        if not len(mask):
            return None
    options = []
    for i in mask:
        line = np.array([np.r_[centers[i]+u[i]*d, h[i]] for d in (-.86,.15)])
        gap = margin(tree,lattice.dense(line)).min()
        if gap>0:
            options.append((gap, -abs(off[i]), i))
    best = None
    for limit, _, i in sorted(options, reverse=True):
        if best and limit < best["margin_m"]:
            break
        n = sign*np.array([u[i,1],-u[i,0]])
        for lead in (.15,.25,.35,.45):
            for radius in (1.4,1.25,1.1,.95):
                for turn in (60,45,30):
                    angles = np.linspace(0, sign*(h[i]-heading)+math.radians(turn), 65)
                    arc = (centers[i] + np.outer(lead+radius*np.sin(angles),u[i])
                           + np.outer(radius*(1-np.cos(angles)),n))
                    end = arc[-1]
                    if np.dot(end-center,normal)<.65:
                        continue
                    aims = [math.atan2(y,x) for x,y in seats-end]
                    start = np.r_[centers[i]-.86*u[i],h[i]]
                    approach = np.vstack([start,np.column_stack([arc,h[i]-sign*angles])])
                    if margin(tree,approach[::5]).min()<=0:
                        continue
                    poses = lattice.dense(np.vstack([approach, np.r_[end,aims[0]],np.r_[end,aims[1]]]))
                    slack = float(margin(tree,poses).min())
                    if slack<=0 or best and slack<=best["margin_m"]:
                        continue
                    if lattice.sweep(scene,poses)!="CLEAR":
                        continue
                    best = dict(poses=poses.tolist(), margin_m=slack,
                                length_m=float(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum()),
                                stations={"MEETING-C":start.tolist(),"MEETING-L":[*end,aims[0]],
                                          "MEETING-R":[*end,aims[1]]})
                    if slack>=limit-1e-9:
                        return best
    return best


def throat(snap, jambs):
    """Longest run of open cells on each cross section within 20 cm of the sill."""
    center, tangent, normal, width = basis(jambs)
    floor = snap.navigation_floor()
    lateral = np.arange(math.ceil(width/sem.CELL)) * sem.CELL
    lateral -= lateral.mean()
    sections = []
    for k in range(-4,5):
        pts = center + k*sem.CELL*normal + np.outer(lateral, tangent)
        run = best = 0
        for p in pts:
            run = run+1 if floor[snap.index(p)] else 0
            best = max(best,run)
        sections.append(best)
    return sections


def raster(snap):
    rgb = np.zeros((*snap.floor.shape,3),np.uint8)
    rgb[:] = (23,40,55)
    rgb[snap.floor != 0] = (215,230,226)
    rgb[snap.occupied != 0] = (202,121,74)
    rgb[snap.walls != 0] = (109,133,154)
    rgb[(snap.floor != 0) & (snap.navigation_floor() == 0)] = (109,133,154)
    image = cv2.imencode(".png",rgb[::-1,::-1,::-1])[1]
    return base64.b64encode(image).decode()


def check(folder, out, config):
    meta = refs.read(folder/"survey.json")
    if "fusion92" not in meta or config.get("atlas") != refs.key(meta):
        raise ValueError("会议室标注与融合图版本不一致")
    report = fusion92.verify_manifest(folder, meta)
    bank = place91.load(folder, meta)
    doc = draft97.build(folder,meta,bank,out,refs.read(out/"marks.json"))
    root = folder.parent
    snap = sem._Snapshot(root, report["base_revision"])
    room = doc["zones"]["MEETING"]
    old = doc["stations"].pop("MEETING-C")
    room["polygon"] = config["polygon"]
    room["note"] = config["note"]
    old_photo = room.pop("station_photo",None)
    room["station_source"] = "UNVERIFIED_PROPOSAL"
    snap.data = snap.validate(doc)
    if not room["door"] or len(config["seats"]) != 2:
        raise ValueError("需要两个门框端点和两处座位瞄准点")
    jambs = np.asarray(room["door"])
    center, _, normal, width = basis(jambs)
    if not sem.in_room(doc,center + normal*.10):
        jambs = jambs[::-1]
    seats = np.asarray([sem._numbers(p,2) for p in config["seats"]])
    if not all(sem.in_room(doc,p) for p in seats) or np.linalg.norm(seats[1]-seats[0])<.5:
        raise ValueError("请选择会议室内两个不同的座位区")
    scans = views(folder,meta,report,bank,out,center)
    rows = sem.unpack(root/"current.npz")
    with np.load(root/"evidence.npz",allow_pickle=False) as f:
        candidate,audit = hypothesis(rows,dict(f),jambs,scans)
    original = crossing(snap.navigation_floor(),snap.lo,jambs,seats,door="OPEN")
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        atomic(scratch/"current.npz",candidate)
        reviewed = sem._Snapshot(scratch)
        doc = dict(doc,revision=reviewed.revision,candidate_only=True)
        reviewed.data = reviewed.validate(doc)
        plan = crossing(reviewed.navigation_floor(),reviewed.lo,jambs,seats,door="OPEN")
        external = []
        outdoor_error = None
        if plan:
            stations = plan["stations"]
            if sem.in_room(doc,stations["MEETING-C"]) or not all(
                    sem.in_room(doc,stations[k]) for k in ("MEETING-L","MEETING-R")):
                raise ValueError("站位跨越了会议室边界")
            doc["stations"].update(stations)
            reviewed.validate(doc)
            (scratch/"semantic.json").write_text(refs.encode(doc),encoding="utf-8")
            try:
                external = sem.plan(scratch,doc["stations"]["CART-C"],stations["MEETING-C"],
                                    expected_revision=doc["revision"])
            except ValueError as exc:
                outdoor_error = str(exc)
            disputed = rows[rows[:,4] != candidate[:,4],:2]*sem.CELL
            poses = np.array(plan["poses"])
            # Audit exactly which cells would veto this trajectory on the base.
            plan["dependent_cells"] = [p.tolist() for p in disputed if
                    lattice.sweep(SimpleNamespace(hits=p[None]),poses)!="CLEAR"]
            plan["original_sweep"] = lattice.sweep(SimpleNamespace(hits=disputed),poses)
        details = dict(candidate_only=True, source_revision=snap.revision, layer=doc, seats=seats.tolist(),
                       reference_station=old, door_m=float(width), cell_m=sem.CELL, half=[lattice.L,lattice.B],
                       before=throat(snap,jambs), after=throat(reviewed,jambs),
                       original_found=original is not None, open_only=plan, approach=external,
                       approach_error=outdoor_error, tested=audit["tested"], disputed=audit["disputed"],
                       scan_count=len(audit["scans"]), hi=snap.hi.tolist(), lo=snap.lo.tolist())
        data = dict(details, old_photo=old_photo, original=raster(snap), reviewed=raster(reviewed),
                    changes=(rows[rows[:,4] != candidate[:,4],:2]*sem.CELL).tolist())
        html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
        page = html.replace("@DATA@",refs.encode(data)).encode()
        # No schema-47 current.npz or semantic.json in the output, even on success.
        buf = io.BytesIO()
        np.savez_compressed(buf, base=rows, open_hypothesis=candidate, cell_m=sem.CELL,
                            source_revision=snap.revision, proposal_revision=reviewed.revision, candidate_only=True)
        refs.store(out/"doorway.npz",buf.getvalue())
        refs.store(out/"doorway-evidence.json",refs.encode(dict(audit,atlas=doc["atlas"])).encode())
        refs.store(out/"doorway.json",refs.encode(details).encode())
        refs.store(out/"doorway.html",page)
    return details


def run(args):
    folder = map86.survey_folder(args).resolve()
    meta = refs.read(folder/"survey.json")
    if "fusion92" not in meta:
        raise ValueError("请用 --folder 指定已建参考库的融合图")
    out = refs.directory(meta)
    config = args.room or out/"meeting98.json"
    if not config.is_file() or not (out/"marks.json").is_file():
        raise ValueError("请先在参考库准备 marks.json 和会议室标注 meeting98.json")
    info = check(folder,out,refs.read(config))
    print("只读复核，门区参考视角",info["scan_count"],"有争议的历史格",info["disputed"])
    print("门槛前后最窄截面连续地面格数",min(info["before"]),"→",min(info["after"]))
    plan = info["open_only"]
    if plan:
        print("小车区到门外",info["approach_error"] or "全局规划通过")
        print("假设门已打开，门外到座位观察点",round(plan["length_m"],2),"米，依赖",
              len(plan["dependent_cells"]),"个争议格。最小模型余量",round(1000*plan["margin_m"],1),"毫米")
    else:
        print("本次搜索没有找到可穿门的候选路线。")
    print("仅供离线核对，未发布为实机底图",out/"doorway.html")
    return 0
