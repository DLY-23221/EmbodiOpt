"""One measured lateral step away from a blocked flank, with no yaw command."""

from collections import Counter
from dataclasses import dataclass, field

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


def side_strip(row, scene, sign, command, *, evidence=None):
    from follow17 import LIMIT
    from as2_agent.navigation.pivot61 import free
    from as2_agent.navigation.recovery57 import braking_path, source_clear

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
    # Live cells are in body axes. Sweep their full squares along the
    # commanded step, with the very same braking path used for the maps.
    poses, pad = braking_path(command, LIMIT, SIDE_PROBE)
    grid = scene.live_grid62
    def blocks(cells):
        return len(cells) and not free(np.asarray(cells, float)*D, poses, pad,
                                       half_width=LIMIT.sweep_half_width, cell_size=D)

    if any(name not in grid or blocks(grid[name]) for name in ("occ", "weak", "drops")):
        return None, "SIDE_OCCUPIED"
    if any(blocks(group["cells"]) for group in scan["evidence19"]["clusters"]):
        return None, "SIDE_CLUSTER"
    if not source_clear(scene, poses, pad, LIMIT):
        return None, "SIDE_SWEEP"
    from path6 import MID
    cells = np.argwhere(scene.floor63) - MID
    band = np.array([(axis, sign * side) for axis in range(-8, 9) for side in range(5, 8)])
    gaps = cKDTree(cells).query(band)[0] * D
    gap = float(gaps.max())
    if evidence is not None:
        evidence.update(required=len(band), recent_support=int((gaps <= .075).sum()), source="LOCAL")
        if np.isfinite(gap):
            evidence["max_gap_m"] = round(gap, 4)
    epoch = scan["map47"]["epoch"]
    source = {}
    if gap > .075:
        previous = getattr(scene, "side_floor85", None)
        if (not previous or (row.get("mission78") or {}).get("kind") != "station"
                or getattr(scene, "protected_door85", False)
                or getattr(scene, "entry_side_m85", None) is not None):
            return None, "SIDE_GROUND"
        info = previous(band, scene.floor63)
        measured = info.pop("measured", None)
        if evidence is not None:
            evidence.clear()
            evidence.update(info, source="ATLAS_RECENT")
        if (not info["supported"] or info["known"] != len(band) or info["epoch"] != epoch
                or info["stamp"] != row["stamp_ns"] or info["stamp"] != scan["scan_ns"]
                or np.shape(measured) != band.shape or not np.isfinite(measured).all()):
            return None, "SIDE_GROUND"
        source.update(floor_source85="ATLAS_RECENT", atlas85=info)
        gap = info["max_gap_m"]
        # Only this sign and this frame may use these measured cells for
        # the independent final command sweep. Never edit the rolling map.
        scene.side_samples85 = (sign, info["stamp"], np.rint(measured).astype(int)+MID)
    return dict(strip, clear=True, covered=len(band), max_gap=gap, epoch=epoch, **source), "CLEAR"


def escape_exits(scene, offset):
    """Probe the same first moves before and after a proposed translation."""
    from as2_agent.navigation.grid50 import A
    from as2_agent.navigation.recovery57 import assess, straight, yaw_path

    probes = (straight(scene, D), yaw_path(scene, A), yaw_path(scene, -A))
    return {name for name, path in zip(("forward", "left", "right"), probes)
            if assess(scene, path + [*offset, 0.]) == "CLEAR"}


def rescan_gain(scene, offset):
    """Preview the existing shorter rescan, without authorizing any pivot."""
    from as2_agent.navigation.pivot61 import OverlapRescan
    from as2_agent.navigation.recovery57 import assess, yaw_path

    opened = set()
    for name, sign in (("rescan_left", 1), ("rescan_right", -1)):
        path = yaw_path(scene, sign*OverlapRescan.extent)
        if assess(scene, path) != "CLEAR" and assess(scene, path + [*offset, 0.]) == "CLEAR":
            opened.add(name)
    return opened


def escape_side(row, scene, detail, *, remaining=SIDE_DISTANCE, resume_sign=None, trial=None):
    """Try one lateral leg only if it opens a previously blocked first move."""
    from as2_agent.navigation.lattice50 import dense
    from as2_agent.navigation.recovery57 import assess

    checks = detail["checks"] = {}
    axis = rot(scene.yaw)[:, 1]

    before = None
    best = None
    for name, sign in (("left", 1), ("right", -1)):
        if resume_sign is not None and sign != resume_sign:
            continue
        if trial:
            limit = trial.limit(sign)
            if limit:
                checks[name] = limit
                continue
        evidence = {} if getattr(scene, "advised_side85", False) else None
        strip, reason = side_strip(row, scene, sign, [0., sign*SIDE_SPEED, 0.], evidence=evidence)
        if evidence:
            detail.setdefault("ground85", {})[name] = evidence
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
        after = escape_exits(scene, sign*remaining*axis)
        opened = after - before
        if not opened and not before and getattr(scene,"advised_side85",False):
            opened = rescan_gain(scene, sign*remaining*axis)
        if not opened:
            checks[name] = "NO_NEW_EXIT"
            continue
        # Prefer opening more directions and retaining existing exits. A
        # temporary waypoint behind the robot cannot veto a useful step.
        # With equally useful exits, prefer the side not just interrupted.
        tries = trial.started[sign] + trial.unstarted[sign] if trial else 0
        score = (len(opened), len(after), -tries, -strip["max_gap"])
        if best is None or score > best[0]:
            best = score, sign, strip
            detail["opened"] = sorted(opened)
    return best[1:] if best else (0, None)


@dataclass
class _EntryStep:
    distance: float
    stamp: int
    continuation: bool = False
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


@dataclass
class _Escape:
    binding: tuple
    origin: np.ndarray
    sign: int = 0
    seq: int = 0
    started: Counter = field(default_factory=Counter)
    unstarted: Counter = field(default_factory=Counter)
    acknowledged: bool = False

    @property
    def attempts(self):
        return self.started[self.sign]

    def issue(self, sign, seq):
        if seq != self.seq:
            self.sign, self.seq = sign, seq
            self.acknowledged = False
            self.unstarted[sign] += 1

    def acknowledge(self, leg):
        # The same acknowledgement may arrive on many consecutive frames.
        if not self.acknowledged and leg == [self.binding[0], self.seq]:
            self.acknowledged = True
            self.started[self.sign] += 1
            self.unstarted[self.sign] = 0

    def limit(self, sign):
        if self.started[sign] >= SideStep.MAX_ESCAPE_ATTEMPTS:
            return "RETRY_LIMIT"
        # Bound repeated failed starts separately, without claiming motion.
        if self.unstarted[sign] >= SideStep.MAX_ESCAPE_ATTEMPTS:
            return "NO_START_LIMIT"


class SideStep:
    MAX_ESCAPE_ATTEMPTS = 3

    def __init__(self):
        self.anchor = None
        self.used = None
        self.used_for_entry = False
        self.entry = None
        self.escape_stamp = None
        self.trial = None
        self.interrupted_entry = None

    def entry_remainder(self, binding, pose):
        """A new heading and brake drift cannot replenish sideways travel."""
        if not self.interrupted_entry or not self.used_for_entry or not self.used:
            return None
        task, origin, sign, seq, distance = self.interrupted_entry
        if task != binding or self.used[0] != binding:
            return None
        delta = pose[:2] - origin[:2]
        progress = sign * (delta @ rot(origin[2])[:, 1])
        remaining = distance - progress
        if (not np.linalg.norm(delta) <= .20 or not abs(wrap(pose[2]-origin[2])) <= .10
                or not progress > SIDE_GOAL_TOLERANCE or not remaining >= .03):
            return None
        return dict(mode="LEFT" if sign > 0 else "RIGHT", seq=seq, remaining_m=float(remaining))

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
        if self.trial and (self.trial.binding != binding or
                           np.linalg.norm(pose[:2]-self.trial.origin[:2]) > .20):
            self.trial = self.escape_stamp = None
        if self.trial:
            self.trial.acknowledge(row.get("side_ack63"))
        ordinary = point_goal and approach and plan["mode"] == "CLEARANCE_SIDE"
        advised = (point_goal and approach and plan["mode"]=="START_OVERLAP"
                   and getattr(scene,"advised_side85",False))
        escape = advised or (point_goal and approach and plan["mode"]=="ESCAPE_SIDE")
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
        if escape and ((departure and not advised) or entry_m is not None
                       or getattr(scene,"protected_door85",False)
                       or getattr(scene,"marked_entry85",None) is not None):
            self.anchor = None
            return
        requested = {"LEFT":1, "RIGHT":-1}.get(departure) if advised else None
        if advised and (requested is None or (self.anchor and requested != self.anchor[2])):
            self.anchor = None
            return
        if entry_m is not None and (departure not in ("LEFT","RIGHT") or not .03 <= entry_m <= SIDE_DISTANCE):
            self.anchor = None
            return
        if self.anchor is None:
            # A measured door alignment may follow an ordinary pivot step.
            # Once issued, it also consumes the ordinary 20 cm repeat guard.
            resume = getattr(scene,"resume_entry85",None)
            if resume is not None:
                rest = self.entry_remainder(binding,pose)
                if (not rest or entry_m is None or resume != rest["seq"]
                        or departure != rest["mode"] or entry_m > rest["remaining_m"] + 1.e-9):
                    plan["side63"] = dict(reason="ENTRY_BUDGET")
                    return
            elif self.used and (entry_m is None or self.used_for_entry):
                if entry_m is not None or escape:
                    plan["side63"] = dict(reason="ALREADY_TRIED")
                return
            # A reset between probes does not cancel the odometry budget.
            # An ordinary flank step cannot replace an interrupted escape.
            if self.trial and not escape and entry_m is None:
                return
            if np.linalg.norm(row["path"]["twist"]) > 0.04:
                return
            if escape:
                detail = plan["side63"] = {}
                resume_sign = requested
                # The request only fixes the sign. Both kinds of escape
                # use side_strip and the footprint sweep below. A cell at
                # the opposite front corner is not a lateral collision.
                remaining = SIDE_DISTANCE
                if self.trial:
                    trial = self.trial
                    drift, across = (pose[:2]-trial.origin[:2]) @ rot(trial.origin[2])
                    progress = float(trial.sign*across)
                    detail.update(attempts=trial.attempts,travel_m=progress)
                    if progress >= SIDE_DISTANCE-SIDE_GOAL_TOLERANCE:
                        self.used = (binding,trial.origin[:2].copy())
                        self.trial = None
                        detail["reason"] = "REACHED"
                        return
                    if (progress < -SIDE_GOAL_TOLERANCE or abs(drift) > .035
                            or abs(wrap(pose[2]-trial.origin[2])) > .10):
                        detail["reason"] = "DEVIATION"
                        return
                    if progress > SIDE_GOAL_TOLERANCE:
                        if advised and requested != trial.sign:
                            detail["reason"] = "WRONG_DIRECTION"
                            return
                        resume_sign, remaining = trial.sign, SIDE_DISTANCE-progress
                sign, strip = escape_side(row, scene, detail, remaining=remaining,
                                          resume_sign=resume_sign, trial=self.trial)
                if not sign:
                    for limit in ("RETRY_LIMIT", "NO_START_LIMIT"):
                        if limit in detail["checks"].values():
                            detail["reason"] = limit
                            break
                    return
                if self.trial:
                    detail["attempts"] = self.trial.started[sign]
                detail["remaining_m"] = remaining
            elif ordinary:
                sign = flank_step(scene,np.asarray(plan["person"]) @ rot(scene.yaw).T)
                if not sign:
                    return
            elif departure in ("LEFT","RIGHT"):
                # The atlas selected the side. Live evidence can still veto it.
                sign = 1 if departure=="LEFT" else -1
            else:
                # Only infer direction from flanks if none was selected.
                local = scene.relative(scene.hits)
                flank = local[(abs(local[:, 0]) <= 0.45) & (abs(local[:, 1]) <= 0.32), 1]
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
            if self.escape_stamp is not None and stamp <= self.escape_stamp:
                strip, reason = None, "STALE_SCAN"
            else:
                self.escape_stamp = stamp
        else:
            self.escape_stamp = None
        plan.setdefault("side63", {}).update(sign=sign, reason=reason)
        if self.anchor is None:
            if strip is not None:
                origin = self.trial.origin if escape and self.trial else pose.copy()
                self.anchor = (binding, origin, sign, now, row["seq"])
                self.entry = (_EntryStep(entry_m, strip["stamp58"], continuation=resume is not None)
                              if entry_m is not None else None)
                self.interrupted_entry = None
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
                # Only a longitudinal drift on the first leg can be reconsidered.
                # A new three-scan check must approve a shorter, same-side leg.
                if (not self.entry.continuation and not timeout and not reached
                        and abs(along) > .035 and abs(wrap(pose[2]-origin[2])) <= .10
                        and progress > SIDE_GOAL_TOLERANCE and strip is not None):
                    self.interrupted_entry = (binding, origin.copy(), sign, seq, distance)
                detail["along_m"] = float(along)
                detail["result"] = "DEVIATION" if deviation else "TIMEOUT" if timeout else "REACHED"
            elif not ready:
                # A veto always brakes. Preserve the same origin, deadline and leg ID.
                detail["result"] = "PAUSED"
                plan.update(mode="PREPARE_SIDE", cmd=[0., 0., 0.])
                return
            else:
                detail["result"] = "MOVING"
        if strip is None or timeout or reached or deviation:
            if escape:
                if reached or deviation:
                    self.used = (binding, origin[:2].copy())
                    self.trial = None
                if timeout or reached or deviation:
                    plan["side63"]["result"]="DEVIATION" if deviation else "REACHED" if reached else "TIMEOUT"
            self.anchor = None
            plan.update(mode="SIDE_REPLAN", cmd=[0., 0., 0.])
            return
        if escape:
            if self.trial is None:
                self.trial = _Escape(binding,origin)
            self.trial.issue(sign,seq)
            plan["side63"].update(attempts=self.trial.attempts,remaining_m=distance-progress,
                                  acknowledged=self.trial.acknowledged)
        else:
            self.used = (binding, origin[:2].copy())
        self.used_for_entry = entry_m is not None
        if strip.get("floor_source85") == "ATLAS_RECENT":
            checked_sign, stamp, samples = scene.side_samples85
            if checked_sign != sign or stamp != row["stamp_ns"]:
                self.anchor = None
                plan.update(mode="SIDE_REPLAN", cmd=[0., 0., 0.])
                return
            scene.floor63 = scene.floor63.copy()
            scene.floor63[tuple(samples.T)] = True
            scene.floor63.flags.writeable = False
        plan.update(mode="SIDESTEP", cmd=command, leg_seq=seq, side_strip63=strip,
                    width56_m=PASSAGE, route=[[0., 0.], [0., sign * (distance - progress)]])
