"""One measured lateral step away from a blocked flank, with no yaw command."""

import numpy as np
from scipy.spatial import cKDTree
from as2_agent.navigation.grid50 import D, PASSAGE, rot, wrap
from as2_agent.navigation.tune63 import SIDE_DISTANCE, SIDE_PROBE, SIDE_SPEED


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


class SideStep:
    def __init__(self):
        self.anchor = None
        self.used = None

    def consider(self, row, scene, plan, pose, binding, gap, *, approach=False, point_goal=False):
        if self.anchor and self.anchor[0] != binding:
            self.anchor = None
        if self.used and (self.used[0] != binding or
                          np.linalg.norm(pose[:2] - self.used[1]) > 0.20):
            self.used = None
        ordinary = point_goal and approach and plan["mode"] == "CLEARANCE_SIDE"
        if not row.get("side63") or (plan["mode"] != "START_OVERLAP" and not ordinary):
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
        if self.anchor is None:
            if self.used or np.linalg.norm(row["path"]["twist"]) > 0.04:
                return
            local = scene.relative(scene.hits)
            flank = local[(abs(local[:, 0]) <= 0.45) & (abs(local[:, 1]) <= 0.32), 1]
            departure = getattr(scene,"departure85",None) if point_goal else None
            if ordinary:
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
        command = [0.0, sign * SIDE_SPEED, 0.0]
        strip, reason = side_strip(row, scene, sign, command)
        plan["side63"] = dict(sign=sign, reason=reason)
        if self.anchor is None:
            if strip is not None:
                self.anchor = (binding, pose.copy(), sign, now, row["seq"])
                plan.update(mode="PREPARE_SIDE", cmd=[0., 0., 0.])
            return
        along, across = (pose[:2] - origin[:2]) @ rot(origin[2])
        progress = float(sign * across)
        plan["side63"]["travel_m"] = progress
        if (strip is None or now - started > 2.7 or progress >= SIDE_DISTANCE - 0.005
                or progress < -0.015 or abs(along) > 0.035
                or abs(wrap(pose[2] - origin[2])) > 0.10):
            self.anchor = None
            plan.update(mode="SIDE_REPLAN", cmd=[0., 0., 0.])
            return
        self.used = (binding, origin[:2].copy())
        plan.update(mode="SIDESTEP", cmd=command, leg_seq=seq, side_strip63=strip,
                    width56_m=PASSAGE, route=[[0., 0.], [0., sign * (SIDE_DISTANCE - progress)]])
