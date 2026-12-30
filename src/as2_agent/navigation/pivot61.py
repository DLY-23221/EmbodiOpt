"""Short, zero-translation reorientation. Never creates reverse clearance."""

import math
import numpy as np
from dataclasses import replace
from as2_agent.navigation.grid50 import wrap, rot, B, D, L
from as2_agent.navigation.footprint50 import Footprint
from sweep16 import trajectory


def near(s):
    hits = s.hits
    bulk = getattr(s, "bulk", None)
    if len(hits) and bulk is not None and bulk.any():
        idx = s.cells(hits)
        ok = np.ones(len(hits), bool)
        valid = ((idx >= 0) & (idx < bulk.shape[0])).all(axis=1)
        ok[valid] = ~bulk[tuple(idx[valid].T)]
        hits = hits[ok]
    return hits[(np.abs(hits) < 0.57).all(axis=1)]


def free(points, poses, pad=0., *, half_width=B, cell_size=D):
    """Keep any independently computed braking bound as a lower limit."""
    if (not len(poses) or not np.isfinite(poses).all() or not np.isfinite(points).all()
            or not math.isfinite(pad) or pad < 0):
        return False
    if not len(points):
        return True
    return not Footprint(poses, pad, cell_size=cell_size).blocked(points, half_width)


def braking(scene, tw, limits):
    # Zero commanded translation; measured drift and intermediate twists
    # are checked with their actual velocities and full braking horizon.
    poses, pad, _ = trajectory(tw, replace(limits, max_step=0.002))
    poses[:, :2] = poses[:, :2] @ rot(scene.yaw).T
    poses[:, 2] += scene.yaw
    return free(near(scene), poses, pad)


def check(s, delta, g):
    n = max(2, math.ceil(abs(delta) / 0.004))
    a = np.linspace(s.yaw, s.yaw + delta, n + 1)
    path = np.column_stack([a * 0, a * 0, a])
    pad = math.hypot(L, B) * abs(delta) / (2 * n)
    if not free(near(s), path, pad):
        return "OCCUPIED"
    # Second coordinate system: exact original sensor cells, including
    # warnings that did not enter the planning costmap.
    for key in ("occ", "weak", "drops"):
        v = np.asarray(g.get(key, []), float).reshape(-1, 2) * D
        v = v[(abs(v) < 0.55).all(axis=1)]
        if not free(v, path - [0.,0.,s.yaw], pad):
            return "LIVE_" + key.upper()
    return "CLEAR"


class OverlapRescan:
    """A single stationary look towards the route after a rounded start veto."""
    extent = .24

    def __init__(self):
        self.anchor = self.used = None

    def consider(self, r, live, scene, pose, binding, target, plan, enabled):
        from as2_agent.navigation.recovery57 import assess, yaw_path

        active = self.anchor is not None
        audit = plan["overlap85"] = {}

        def stop(reason):
            audit["reason"] = reason
            if active:
                self.anchor = None
                plan.update(mode="REPLAN_AFTER_RESCAN", cmd=[0.,0.,0.])

        scan = r["path"]
        stamp = scan.get("scan_ns")
        gap = r.get("gap_ms")
        if (not enabled or not scan.get("registered") or scan["map47"].get("reset")
                or not stamp or stamp != r["stamp_ns"] or gap is None or not 0 <= gap <= 50
                or not np.isfinite(pose).all() or not np.isfinite(target).all()
                or getattr(scene,"protected_door85",False) or getattr(scene,"marked_entry85",None) is not None
                or getattr(scene,"departure85",None)):
            return stop("NOT_READY")
        twist = np.asarray(scan.get("twist"),float)
        if (twist.shape != (3,) or not np.isfinite(twist).all()
                or np.linalg.norm(twist[:2]) > .04 or abs(twist[2]) > .30):
            return stop("SETTLE")
        bearing = math.atan2(*scene.relative(target)[::-1])
        now = r["t_s"]
        if active:
            key, origin, sign, started, previous = self.anchor
            if (key != binding or stamp <= previous or not 0 < now-started <= 3.
                    or np.linalg.norm(pose[:2]-origin[:2]) > .04):
                return stop("STALE_OR_DRIFT")
            progress = sign*wrap(pose[2]-origin[2])
            audit["turned_rad"] = round(progress,4)
            if progress >= self.extent-.02:
                return stop("REPLAN")
            if progress < -.03 or sign*bearing <= 0 or sign*twist[2] < -.04:
                return stop("DIRECTION_CHANGED")
        else:
            if self.used and self.used[0]==binding and np.linalg.norm(pose[:2]-self.used[1])<=.20:
                return stop("ALREADY_TRIED")
            if np.linalg.norm(twist) > .04 or abs(bearing) < self.extent:
                return stop("NO_USEFUL_TURN")
            origin,sign,started,progress = pose.copy(),math.copysign(1.,bearing),now,0.
        rear = (r.get("strips57") or {}).get("rear") or {}
        grid = getattr(live,"live_grid62",{})
        if (rear.get("raw_ok58") is not True or rear.get("stamp58") != stamp
                or any(name not in grid for name in ("occ","weak","drops"))):
            return stop("REAR_SCAN")
        # The search mask snaps both centre and yaw. Check the actual pivot
        # against the original atlas layers and independently against live cells.
        delta = sign*max(.18*.55, self.extent-progress)
        reason = assess(scene,yaw_path(scene,delta))
        if reason == "CLEAR":
            reason = check(live,delta,grid)
        if reason != "CLEAR":
            return stop(reason)
        self.anchor = binding,origin,sign,started,stamp
        self.used = binding,origin[:2].copy()
        audit.update(reason="RESCAN",direction="LEFT" if sign>0 else "RIGHT",limit_rad=self.extent)
        plan.update(mode="PIVOT",cmd=[0.,0.,sign*.18],route=[[0.,0.],[0.,0.]])


class Reorient:
    def __init__(self):
        self.anchor = None
        self.sign = None
        self.started = None

    def consider(self, r, s, o, p, binding, goal):
        if self.anchor and (
            self.anchor[0] != binding
            or np.linalg.norm(p[:2] - self.anchor[1][:2]) > 0.22
        ):
            self.anchor = self.sign = self.started = None
        trigger = o["mode"]
        if trigger not in {
            "PREPARE_BACKUP",
            "START_OVERLAP",
            "REJECT_SWEEP",
            "PIVOT_CLEARANCE",
            "REPLAN_REQUIRED",
            "EXIT_SWEEP_BLOCKED",
            "NO_EXIT",
            "NO_VERIFIED_EXIT",
            "NO_REAR_COVERAGE",
        } and not trigger.endswith("_NO_REAR"):
            return
        if not (
            r.get("state") == "TRACK"
            and r.get("status") == "OK"
            and r.get("identity_check") in ("DISTINCT", "SINGLE")
            and o.get("person")
            and r.get("path", {}).get("registered")
            and not r["path"]["map47"].get("reset")
            and r.get("gap_ms") is not None
            and 0 <= r["gap_ms"] <= 50
        ):
            return
        xy = o["person"]
        if math.hypot(*xy) <= goal + 0.1:
            return
        log = o["turn61"] = dict(
            trigger=trigger, reason="CHECK", rear=(r.get("rear58") or {}).get("reason")
        )

        def reject(why):
            log["reason"] = why

        v = np.asarray(r["path"]["twist"], float)
        if not np.isfinite(v).all() or np.linalg.norm(v[:2]) > 0.04 or abs(v[2]) > 0.30:
            return reject("SETTLE")
        raw = (r.get("strips57") or {}).get("rear") or {}
        if (
            raw.get("raw_ok58") is not True
            or raw.get("stamp58") != r["path"]["scan_ns"]
        ):
            return reject("REAR_SCAN")
        # Recheck rear evidence even if no straight path was available.
        for c in r["path"]["evidence19"]["clusters"]:
            if any(-10 <= x <= -7 and abs(y) <= 7 for x, y in c["cells"]):
                return reject("REAR_CLUSTER")
        if self.anchor:
            if self.started is None and self.sign * r.get("applied_turn61", 0) > 0:
                self.started = r["t_s"]
            if self.started is not None and r["t_s"] - self.started >= 4.0:
                self.anchor = self.sign = self.started = None
                return reject("REPLAN")
            if abs(wrap(p[2] - self.anchor[1][2])) >= 0.24:
                return reject("REPLAN")
        bearing = math.atan2(xy[1], xy[0])
        extent = min(0.24, max(0.10, abs(bearing)))
        if self.anchor:
            extent = min(extent, 0.28 - abs(wrap(p[2] - self.anchor[1][2])))
        # Compare both sides and demand a useful outcome. No oscillation at
        # the same location. Do not turn away from the person just to move.
        options = []
        for sign, label in ((1, "left"), (-1, "right")):
            delta = sign * extent
            reason = check(s, delta, getattr(s, "live_grid62", r["map17"]))
            log[label] = reason
            if reason != "CLEAR" or (self.sign and self.sign != sign):
                continue
            if abs(wrap(bearing - delta)) >= abs(bearing):
                continue
            if abs(v[2]) > 0.04 and v[2] * sign < 0:
                continue
            options.append((abs(wrap(bearing - delta)), sign))
        if not options:
            return reject("NO_USEFUL_ARC")
        sign = min(options)[1]
        if not self.anchor:
            self.anchor = (binding, p.copy(), r["t_s"])
            self.sign = sign
        log.update(reason="PIVOT", delta_rad=round(sign * extent, 4))
        o.update(
            mode="PIVOT",
            cmd=[0.0, 0.0, sign * 0.12],
            width56_m=2 * B,
            route=[[0.0, 0.0], [0.0, 0.0]],
            recovery57="REORIENT61",
        )
        o.pop("attempt60", None)
        o["alternative"] = []
