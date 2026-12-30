"""One measured lateral step away from a blocked flank, with no yaw command."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from as2_agent.navigation.grid50 import D, PASSAGE, rot, wrap
from as2_agent.navigation.tune63 import SIDE_DISTANCE, SIDE_GOAL_TOLERANCE, SIDE_PROBE, SIDE_SPEED


def flank_step(scene, target):
    """A stationary point visit can move away from a wall before overlap."""
    from as2_agent.navigation.grid50 import L
    from as2_agent.navigation.lattice50 import sweep, dense
    forward, left = scene.relative(target)
    if forward < .65 or abs(left) > .65*forward:
        return 0
    x,y = scene.relative(scene.hits).T
    band = y[(abs(x) <= L+D) & (abs(y) <= .55)]
    if not len(band):
        return 0
    edge = band[np.argmin(abs(band))]
    sign = -1 if edge > 0 else 1
    if abs(edge) > .32 or sign*left < -.12:
        return 0
    # Both the body and its trailing corner must gain space. Do not shuffle
    # across a doorway, into an opposite jamb, or towards unknown floor.
    if min(abs(band-sign*SIDE_DISTANCE)) < abs(edge)+.04:
        return 0
    y0 = scene.yaw
    end = rot(y0)[:,1]*sign*SIDE_PROBE
    path = dense(np.array([[0.,0.,y0],[*end,y0]]))
    return sign if sweep(scene,path,True) == "CLEAR" else 0


def side_strip(row, scene, sign, command):
    from follow17 import LIMIT
    from as2_agent.navigation.recovery57 import measured_clear

    scan = row["path"]
    strip = row.get("strips57", {}).get("left" if sign > 0 else "right", {})
    if (not strip.get("raw_ok58") or strip.get("stamp58") != scan["scan_ns"]
            or strip.get("sign") != sign or not strip.get("points")):
        return None, "SIDE_SCAN"
    plane = getattr(scene, "recovery_plane85", None)
    if plane is not None:
        normal, margin = plane
        if sign * SIDE_PROBE * (normal @ rot(scene.yaw)[:, 1]) >= margin:
            return None, "DOOR_PLANE"
    grid = scene.live_grid62
    def blocks(cells):
        return any(abs(axis) <= 9 and -4 <= side * sign <= 8 for axis, side in cells)

    if any(name not in grid or blocks(grid[name]) for name in ("occ", "weak", "drops")):
        return None, "SIDE_OCCUPIED"
    for group in scan["evidence19"]["clusters"]:
        if blocks(group["cells"]):
            return None, "SIDE_CLUSTER"
    if not measured_clear(scene, command, LIMIT, travel=SIDE_PROBE):
        return None, "SIDE_SWEEP"
    from path6 import MID
    cells = np.argwhere(scene.floor63) - MID
    if not len(cells) or not np.isfinite(cells).all():
        return None, "SIDE_GROUND"
    band = [(axis, sign * side) for axis in range(-8, 9) for side in range(5, 8)]
    gap = float(cKDTree(cells).query(band)[0].max() * D)
    if gap > 0.075:
        return None, "SIDE_GROUND"
    return dict(strip, clear=True, covered=len(band), max_gap=gap,
                epoch=scan["map47"]["epoch"]), "CLEAR"


def escape_exits(scene, offset):
    """Probe the same first moves before and after a proposed translation."""
    from as2_agent.navigation.grid50 import A
    from as2_agent.navigation.recovery57 import assess, straight, yaw_path

    probes = (straight(scene, D), yaw_path(scene, A), yaw_path(scene, -A))
    return {name for name, path in zip(("forward", "left", "right"), probes)
            if assess(scene, path + [*offset, 0.]) == "CLEAR"}


def escape_side(row, scene, detail):
    """Try one lateral leg only if it opens a previously blocked first move."""
    from as2_agent.navigation.lattice50 import dense
    from as2_agent.navigation.recovery57 import assess

    checks = detail["checks"] = {}
    axis = rot(scene.yaw)[:, 1]

    before = None
    best = None
    for name, sign in (("left", 1), ("right", -1)):
        strip, reason = side_strip(row, scene, sign, [0., sign*SIDE_SPEED, 0.])
        checks[name] = reason
        if strip is None:
            continue
        end = sign*SIDE_PROBE*axis
        path = dense(np.array([[0., 0., scene.yaw], [*end, scene.yaw]]))
        if assess(scene, path) != "CLEAR":
            checks[name] = "SIDE_SWEEP"
            continue
        if before is None:
            before = escape_exits(scene, np.zeros(2))
        after = escape_exits(scene, sign*SIDE_DISTANCE*axis)
        opened = after - before
        if not opened:
            checks[name] = "NO_NEW_EXIT"
            continue
        # Prefer opening more directions and retaining existing exits. A
        # temporary waypoint behind the robot cannot veto a useful step.
        score = (len(opened), len(after), -strip["max_gap"])
        if best is None or score > best[0]:
            best = score, sign, strip
            detail["opened"] = sorted(opened)
    return best[1:] if best else (0, None)


@dataclass
class _EntryStep:
    distance: float
    stamp: int
    interruptions: int = 0
    paused: bool = False
    clear_scans: int = 0

    def ready(self, row, strip, detail):
        stamp = row["path"]["scan_ns"]
        if stamp <= self.stamp:
            detail["reason"] = "STALE_SCAN"
            strip = None
        else:
            self.stamp = stamp
        if strip is None:
            if not self.paused:
                self.interruptions += 1
            self.paused = True
            self.clear_scans = 0
        elif self.paused:
            still = np.linalg.norm(row["path"]["twist"]) <= .04
            self.clear_scans = self.clear_scans + 1 if still else 0
            self.paused = self.clear_scans < 2
        detail.update(interruptions=self.interruptions, clear_scans=self.clear_scans)
        return not self.paused


class SideStep:
    def __init__(self):
        self.anchor = None
        self.used = None
        self.used_for_entry = False
        self.entry = None
        self.escape_stamp = None

    @property
    def escaping(self):
        return self.anchor is not None and self.escape_stamp is not None

    def consider(self, row, scene, plan, pose, binding, gap, *, approach=False, point_goal=False):
        if self.anchor and self.anchor[0] != binding:
            self.anchor = None
            if self.entry:
                return
        if self.used and (self.used[0] != binding or
                          np.linalg.norm(pose[:2] - self.used[1]) > 0.20):
            self.used = None
            self.used_for_entry = False
        ordinary = point_goal and approach and plan["mode"] == "CLEARANCE_SIDE"
        escape = point_goal and approach and plan["mode"] == "ESCAPE_SIDE"
        if (not row.get("side63") or (plan["mode"] != "START_OVERLAP" and not ordinary and not escape)
                or (self.anchor and self.escaping != escape)):
            self.anchor = None
            return
        target_ok = (row.get("state")=="TRACK" and row.get("status")=="OK"
                     and row.get("identity_check") in ("SINGLE","DISTINCT"))
        if approach:
            task = row.get("mission78",{})
            target_ok = (row.get("state")==row.get("identity_check")=="LOST"
                         and task.get("kind")==("station" if point_goal else "approach")
                         and task.get("confirmed")
                         and task.get("obstacle_source")=="LIDAR"
                         and (task.get("lidar85") or {}).get("stamp")==row["stamp_ns"])
        if (not target_ok
                or not row["path"].get("registered") or row["path"]["map47"].get("reset")
                or row.get("gap_ms") is None or not 0 <= row["gap_ms"] <= 50
                or np.linalg.norm(plan["person"]) <= gap + 0.10):
            self.anchor = None
            return
        now = row["t_s"]
        departure = getattr(scene,"departure85",None) if point_goal else None
        entry_m = getattr(scene,"entry_side_m85",None) if point_goal and approach else None
        if point_goal and not departure and getattr(scene,"protected_door85",False):
            self.anchor = None
            return
        if escape and (departure or entry_m is not None or getattr(scene,"marked_entry85",None) is not None):
            self.anchor = None
            return
        if entry_m is not None and (departure not in ("LEFT","RIGHT") or not .03 <= entry_m <= SIDE_DISTANCE):
            self.anchor = None
            return
        if self.anchor is None:
            # A measured door alignment may follow an ordinary pivot step.
            # Once issued, it also consumes the ordinary 20 cm repeat guard.
            if self.used and (entry_m is None or self.used_for_entry):
                if entry_m is not None or escape:
                    plan["side63"] = dict(reason="ALREADY_TRIED")
                return
            if np.linalg.norm(row["path"]["twist"]) > 0.04:
                return
            local = scene.relative(scene.hits)
            flank = local[(abs(local[:, 0]) <= 0.45) & (abs(local[:, 1]) <= 0.32), 1]
            if escape:
                plan["side63"] = {}
                sign, strip = escape_side(row, scene, plan["side63"])
                if not sign:
                    return
            elif ordinary:
                sign = flank_step(scene,np.asarray(plan["person"]) @ rot(scene.yaw).T)
                if not sign:
                    return
            elif departure in ("LEFT","RIGHT"):
                # The atlas selected the side. Live evidence can still veto it.
                sign = 1 if departure=="LEFT" else -1
                if (flank * sign >= -.18).any():
                    return
            else:
                if not len(flank) or not ((flank > 0.18).all() or (flank < -0.18).all()):
                    return
                sign = -1 if flank[0] > 0 else 1
        else:
            _, origin, sign, started, seq = self.anchor
            if (entry_m != (self.entry.distance if self.entry else None)
                    or self.entry and departure != ("LEFT" if sign > 0 else "RIGHT")):
                self.anchor = None
                return
        command = [0.0, sign * SIDE_SPEED, 0.0]
        if escape and self.anchor is None:
            reason = "CLEAR"
        else:
            strip, reason = side_strip(row, scene, sign, command)
        if escape:
            stamp = row["path"]["scan_ns"]
            if self.anchor and stamp <= self.escape_stamp:
                strip, reason = None, "STALE_SCAN"
            self.escape_stamp = stamp
        else:
            self.escape_stamp = None
        plan.setdefault("side63", {}).update(sign=sign, reason=reason)
        if self.anchor is None:
            if strip is not None:
                self.anchor = (binding, pose.copy(), sign, now, row["seq"])
                self.entry = _EntryStep(entry_m, strip["stamp58"]) if entry_m is not None else None
                plan.update(mode="PREPARE_SIDE", cmd=[0., 0., 0.])
            return
        along, across = (pose[:2] - origin[:2]) @ rot(origin[2])
        progress = float(sign * across)
        plan["side63"]["travel_m"] = progress
        distance = entry_m if self.entry else SIDE_DISTANCE
        timeout = now - started > 2.7
        deviation = (progress < -0.015 or abs(along) > 0.035
                     or abs(wrap(pose[2] - origin[2])) > 0.10)
        reached = progress >= distance - SIDE_GOAL_TOLERANCE
        if self.entry:
            detail = plan["side63"]
            detail.update(origin_seq=seq, target_m=distance, remaining_m=max(0.,distance-progress))
            ready = self.entry.ready(row, strip, detail)
            if deviation or timeout or reached:
                detail["result"] = "DEVIATION" if deviation else "TIMEOUT" if timeout else "REACHED"
            elif not ready:
                # A veto always brakes. Preserve the same origin, deadline and leg ID.
                detail["result"] = "PAUSED"
                plan.update(mode="PREPARE_SIDE", cmd=[0., 0., 0.])
                return
            else:
                detail["result"] = "MOVING"
        if strip is None or timeout or reached or deviation:
            self.anchor = None
            plan.update(mode="SIDE_REPLAN", cmd=[0., 0., 0.])
            return
        self.used = (binding, origin[:2].copy())
        self.used_for_entry = entry_m is not None
        plan.update(mode="SIDESTEP", cmd=command, leg_seq=seq, side_strip63=strip,
                    width56_m=PASSAGE, route=[[0., 0.], [0., sign * (distance - progress)]])
