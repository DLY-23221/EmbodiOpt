"""Offline, synchronized lidar boundary replay. Report sensitivity, never authorize motion."""
from collections import Counter
from dataclasses import replace
import json
import math
import re
from types import SimpleNamespace

import numpy as np

from follow17 import LIMIT
from sweep16 import trajectory
from as2_agent.agent.memory import BLOCKED, _pose
from as2_agent.mapping.navigation99 import CELL
from as2_agent.navigation.footprint50 import Footprint, separation
from as2_agent.navigation.grid50 import D, L, PASSAGE, rot
from as2_agent.navigation.recovery57 import yaw_path
from as2_agent.navigation.tune63 import NARROW_WIDTH

# Ordered by the least protection already sufficient to reproduce a contact.
LEVELS = ("BODY_CENTER", "BODY_CELL", "BUFFER", "SAMPLING", "CLEAR")
SOURCES = ("HISTORY", "FRESH", "CURRENT", "ATLAS")
STAGES = ("WAIT_BRAKE", "TURN", "REVERSE_BRAKING", "MEASURED", "MOTION", "NO_ARC")


def contact(poses, points, size, width, checks=None):
    """Same poses for all four checks. A cell centre is not a measured surface."""
    half = width / 2
    body = Footprint(poses, cell_size=size)
    points = body.near(points, half, body.margins(half))
    if not len(points) or not body.blocked(points, half):
        return "CLEAR"
    # Densify only the diagnostic reference, never remove padding in the planner.
    delta = np.diff(poses, axis=0)
    reach = np.linalg.norm(delta[:, :2], axis=1) + math.hypot(L, half)*abs(delta[:, 2])
    knots = np.r_[0, np.cumsum(np.maximum(1, np.ceil(reach/.001).astype(int)))]
    samples = np.arange(knots[-1]+1)
    x,y,a = [np.interp(samples, knots, v)[:,None] for v in poses.T]
    c,s = np.cos(a), np.sin(a)
    level = 3
    for i in range(0, len(points), 64):
        dx,dy = points[i:i+64].T
        u = c*(dx-x)+s*(dy-y)
        v = c*(dy-y)-s*(dx-x)
        # Diagnostic only. Keep all occupied squares and the same dense sample
        # knots. Only fractions of the additive body buffers change.
        if checks is not None:
            for key,front,side in (("END",1.,0.), ("SIDE",0.,1.), ("STILL_70",.7,.7)):
                length = LIMIT.half_length + front*(L-LIMIT.half_length)
                b = LIMIT.half_width + side*(half-LIMIT.half_width)
                if (separation(u,v,a,length=length,half=b,cell=size) <= 0).any():
                    checks.add(key)
        for index,(length,b,cell) in enumerate(((LIMIT.half_length,LIMIT.half_width,0.),
                                                 (LIMIT.half_length,LIMIT.half_width,size),
                                                 (L,half,size))):
            if index >= level:
                break
            if (separation(u,v,a,length=length,half=b,cell=cell) <= 0).any():
                level = index
                break
        if not level:
            break
    return LEVELS[level]


def _points(value, limit):
    if not isinstance(value, list) or len(value) > 30000:
        raise ValueError
    if not value:
        return np.empty((0,2))
    points = np.asarray(value)
    if (points.shape != (len(value),2) or points.dtype.kind not in "fiu"
            or not np.isfinite(points).all() or np.max(abs(points)) > limit):
        raise ValueError
    return points.astype(float)


def _orientation(edges):
    """Recover old rolling-grid axes modulo 90° from adjacent 5 cm cells rounded to mm."""
    if not len(edges):
        return 0.
    diff = np.diff(edges,axis=0)
    steps = diff[abs(np.linalg.norm(diff,axis=1)-D)<.0016]
    if not len(steps):
        raise ValueError
    z = np.mean(np.exp(4j*np.arctan2(steps[:,1],steps[:,0])))
    if abs(z)<.98:
        raise ValueError
    angle = -np.angle(z)/4
    # Refine across the entire grid and reject a bad fit instead of silently
    # assuming that the occupied squares align with the current body.
    delta = edges - edges[0]
    cells = np.rint(delta @ rot(angle).T / D)*D
    angle = math.atan2(np.sum(delta[:,0]*cells[:,1]-delta[:,1]*cells[:,0]),
                       np.sum(delta*cells))
    if np.max(abs(delta @ rot(angle).T-cells)) > .002:
        raise ValueError
    return angle


def observations(frame):
    """Each layer contains body-relative centres, grid-from-body yaw and cell size."""
    nav = frame["nav50"]
    edges = _points(nav["edges"], 7)
    old = _points(nav["history_edges70"], 7)
    history = set(map(tuple, old))
    if not history.issubset(map(tuple,edges)):
        raise ValueError
    fresh = edges[np.array([tuple(x) not in history for x in edges], bool)]
    angle = _orientation(edges)
    m = frame["map17"]
    current = np.vstack([_points(m[key], 100) for key in ("occ","drops")])*D
    return {"HISTORY": (old,angle,D), "FRESH": (fresh,angle,D), "CURRENT": (current,0.,D)}


def world_points(layers, pose):
    return np.vstack([layer[0] for layer in layers.values()]) @ rot(pose[2]).T + pose[:2]


def route_clear(path, start, end_yaw, layers):
    """Compare the identical pivot/chord motion against original local squares."""
    from as2_agent.navigation.lattice50 import dense
    xy = (np.asarray(path)-start[:2]) @ rot(start[2])
    xy = xy[np.r_[True,np.linalg.norm(np.diff(xy,axis=0),axis=1)>0]]
    segments = np.diff(xy,axis=0)
    yaw = np.arctan2(segments[:,1],segments[:,0])
    legs = np.repeat(xy,2,axis=0)[1:-1]
    motion = np.vstack((np.r_[xy[0],0.],np.c_[legs,np.repeat(yaw,2)],np.r_[xy[-1],end_yaw-start[2]]))
    motion[:,2] = np.unwrap(motion[:,2])
    poses = dense(motion)
    for points,angle,size in layers.values():
        if len(points):
            matrix = rot(angle).T
            body = Footprint(np.c_[poses[:,:2]@matrix,poses[:,2]+angle], cell_size=size)
            if body.blocked(points@matrix):
                return False
    return True


def arcs(frame, why):
    """Replay the logged station turn or tested twists, including the measured stop."""
    sw = frame.get("sweep17") or {}
    if why == "TURN_BLOCKED":
        diag = frame["seek57"]
        delta = diag["heading85"]
        choice = diag.get("turn_choice85") or {}
        if choice.get("chosen") in ("LEFT","RIGHT"):
            delta = choice[choice["chosen"]]["angle_rad"]
        if type(delta) not in (float,int) or not 0 < abs(delta) <= math.tau:
            raise ValueError
        waiting = (diag.get("turn_recovery85") or {}).get("waiting")
        return [yaw_path(SimpleNamespace(yaw=0.),delta)], PASSAGE, "WAIT_BRAKE" if waiting=="BRAKE" else "TURN"
    width = sw.get("envelope68")
    if width not in (PASSAGE,NARROW_WIDTH):
        raise ValueError
    limits = replace(LIMIT,side_clearance=width/2-LIMIT.half_width)
    stage = sw.get("blocked_stage")
    if stage == "reverse_braking":
        tests = [dict(cmd=sw["measured_twist"], probe_m=0.)]
    else:
        tests = sw["tests"]
        if stage:
            tests = [t for t in tests if t["label"] == stage]
    if not 1 <= len(tests) <= 12:
        raise ValueError
    paths = []
    for t in tests:
        tw = t["cmd"]
        if not _pose(tw) or max(map(abs,tw))>5 or not 0 <= t["probe_m"] <= 3:
            raise ValueError
        paths.append(trajectory(tw,limits,t["probe_m"])[0])
    return paths,width,{"reverse_braking":"REVERSE_BRAKING","measured":"MEASURED"}.get(stage,"MOTION")


def _analyse(frame, why, layers, pose, atlas):
    paths,width,stage = arcs(frame,why)
    sources = dict(layers)
    if atlas is not None:
        grid,lo = atlas
        # Only occupied cells. Unknown ground is a separate planning veto.
        reach = max(np.linalg.norm(p[:,:2],axis=1).max() for p in paths)+.55
        start = np.maximum(0, np.floor((np.array(pose[:2])-reach)/CELL).astype(int)-lo)
        end = np.minimum(grid.shape,np.ceil((np.array(pose[:2])+reach)/CELL).astype(int)-lo)
        if (end <= start).any():
            raise ValueError
        ij = np.argwhere(grid[start[0]:end[0],start[1]:end[1]]==100)
        points = (ij+start+lo+.5)*CELL-pose[:2]
        sources["ATLAS"] = (points@rot(pose[2]),pose[2],CELL)
    result,checks = {},set()
    for key,(points,yaw,size) in sources.items():
        matrix = rot(yaw).T
        levels = [contact(np.c_[p[:,:2]@matrix,p[:,2]+yaw],points@matrix,size,width,checks) for p in paths]
        result[key] = min(levels,key=LEVELS.index)
    event = dict(stage=stage, width_m=width, layers=result, level=min(result.values(),key=LEVELS.index))
    if event["level"]=="BUFFER":
        event["buffer_axes"] = "_".join(k for k in ("END","SIDE") if k in checks) or "CORNER"
        event["clear_at_70"] = "STILL_70" not in checks
    return event


def _leg_source(folder):
    path=folder/"summary.json"
    if not path.exists():
        return folder,None
    summary=json.loads(path.read_text(encoding="utf-8"))
    span=summary.get("seq_range85")
    source=summary.get("capture_run85")
    if span is None and source is None:
        return folder,None
    if (not isinstance(span,list) or len(span)!=2 or not all(type(v) is int for v in span)
            or not 1<=span[0]<=span[1]):
        raise OSError("巡检回放帧区间无效")
    if source is not None:
        if not isinstance(source,str) or not re.fullmatch("[0-9a-f]{32}",source):
            raise OSError("巡检采集编号无效")
        folder=folder.parents[1]/("AS2_R6_63_mission_"+source)/"report"
    return folder,span


def _stops(path,span=None):
    try:
        with path.open(encoding="utf-8") as stream:
            events = (json.loads(line) for line in stream)
            return dict(Counter(e["why"] for e in events if e.get("event")=="STOP" and e.get("why") in BLOCKED
                                and (span is None or type(e.get("seq")) is int and span[0]<=e["seq"]<=span[1])))
    except (OSError,ValueError,AttributeError,TypeError):
        return None


def _sync(frame, station):
    job = frame["mission78"]
    nav,path = frame["nav50"],frame["path"]
    pose = job["pose85"]
    if (job["target"] != station or not _pose(pose) or max(map(abs,pose))>10000
            or not path["registered"] or path["status"]!="OK"
            or not frame["seq"] == nav["seq"] == frame["follow6"]["seq"]
            or not frame["stamp_ns"] == path["scan_ns"] > 0
            or not abs(nav["t"]-frame["t_s"]) <= .001):
        raise ValueError
    return pose


def read_trace(folder, station, goal, atlas, *, observer=None):
    """Scan the timeline once. Select spaced approach frames without using trial outcomes."""
    folder,span=_leg_source(folder)
    blocked,episodes,quality,stages = (Counter() for _ in range(4))
    events, samples = [], []
    audit = dict(blocked=blocked, episodes=episodes, quality=quality, stages=stages, events=events,
                 stops=_stops(folder/"drive_events.jsonl",span))
    previous, last, clock = None, -1, -1.
    with (folder/"trace.jsonl").open("rb") as stream:
        for line in stream:
            try:
                frame = json.loads(line)
                n, seconds = frame["seq"],frame["t_s"]
                if span is not None and type(n) is int and not span[0]<=n<=span[1]:
                    continue
                if (type(n) is not int or n<=last or type(seconds) not in (float,int)
                        or not math.isfinite(seconds) or seconds<=clock):
                    raise ValueError
                why = (frame.get("follow6") or {}).get("why")
                if why in BLOCKED:
                    blocked[why] += 1
                    if why!=previous or n!=last+1 or seconds-clock>.35:
                        episodes[why] += 1
                previous,last,clock = why,n,seconds
                if not (frame.get("mission78") or {}).get("pose85"):
                    quality["NO_POSE"] += 1
                    continue
                pose = _sync(frame,station)
                layers = observations(frame)
                quality["SYNCED"] += 1
                event = None
                if why in ("TURN_BLOCKED","TRAJECTORY_BLOCKED"):
                    try:
                        event = _analyse(frame,why,layers,pose,atlas)
                    except (ValueError,KeyError,IndexError,TypeError,AttributeError,OverflowError):
                        event = dict(stage="NO_ARC",level="UNVERIFIED",layers={})
                    stages[event["stage"]] += 1
                    events.append(dict(event,seq=n,t_s=seconds,reason=why))
                if observer is not None:
                    observer(n, seconds, why, pose, event, frame["mission78"].get("stage"))
                # Do not send indoor waypoints back towards the exterior door.
                nav = frame["nav50"]
                if (not nav.get("station_route85") or (frame.get("seek57") or {}).get("room85")
                        or math.dist(pose[:2],goal[:2])<.45 or not len(nav["edges"])):
                    continue
                if samples and math.dist(samples[-1]["start"][:2],pose[:2]) < .55:
                    continue
                samples.append(dict(seq=n,t_s=seconds,start=pose,layers=layers))
            except (ValueError,KeyError,IndexError,TypeError,AttributeError,OverflowError,RecursionError):
                quality["INVALID_FRAME"] += 1
    if len(samples)>4:
        samples = [samples[i] for i in np.linspace(0,len(samples)-1,4,dtype=int)]
    return audit,samples


def summarize(audits):
    """Counts per recorded frame, not an inference of actual collisions or stops."""
    totals = {}
    for key in ("stages","quality","blocked","episodes","stops"):
        counts = Counter()
        for item in audits:
            counts.update(item[key] or {})
        totals[key] = dict(counts)
    events = [e for item in audits for e in item["events"]]
    levels = Counter(e["level"] for e in events)
    missing = sum(totals["blocked"].get(k,0) for k in ("TURN_BLOCKED","TRAJECTORY_BLOCKED")) - len(events)
    if missing:
        levels["UNVERIFIED"] += missing
    sources = Counter()
    for event in events:
        hits = {k for k,v in event["layers"].items() if v!="CLEAR"}
        sources.update(hits)
        if hits=={"HISTORY"}:
            sources["HISTORY_ONLY"] += 1
    sensitive = [e for e in events if e.get("clear_at_70")]
    totals.update(levels=dict(levels),sources=dict(sources),
                  buffer_axes=dict(Counter(e["buffer_axes"] for e in events if "buffer_axes" in e)),
                  sensitive70=len(sensitive),sensitive_wait=sum(e["stage"]=="WAIT_BRAKE" for e in sensitive),
                  missing_stop_logs=sum(item["stops"] is None for item in audits))
    return totals
