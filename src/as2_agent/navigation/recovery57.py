"""Action proposals only. All actions go through Follow.step and the independent guard."""

import math
from typing import NamedTuple
import numpy as np
from scipy.spatial import cKDTree
from as2_agent.navigation.grid50 import rot, wrap, D, L, PASSAGE
from as2_agent.navigation.tune63 import NARROW_WIDTH, SIDE_PROBE, narrow_proof
from as2_agent.navigation.lattice50 import sweep, corridor56, dense, fixed_layers
from as2_agent.navigation.footprint50 import separation
from identity43 import overlap
from limits6 import number
from as2_agent.navigation.tune63 import BYPASS_LIMIT, BYPASS_SPEED, BYPASS_PROBE, TARGET_CONF, LOST_SCAN_W, RECOVER_COS


def plausible(r, ref, cfg):
    items = r["identity"]["candidates"]
    if not items or r.get("detector_count") != len(items):
        return
    if any(not number(c.get("recent_cos")) or not -1.001 <= c["recent_cos"] <= 1.001
           for c in items):
        return
    top = sorted(items, key=lambda c: c["recent_cos"], reverse=True)
    c = top[0]
    if (
        c["gate"] != "ELIGIBLE"
        or c["confidence"] < TARGET_CONF
        or c["recent_cos"] < cfg["recover_min_cos"]
        or (
            len(top) > 1
            and c["recent_cos"] - top[1]["recent_cos"] < cfg["recover_margin"]
        )
    ):
        return
    b = c["box"]
    if b[0] < 3 or b[2] > 1917 or b[3] - b[1] < 105:
        return
    ratio = (b[3] - b[1]) / max(1, ref[3] - ref[1])
    if 0.65 <= ratio <= 1 / 0.65 and overlap(b, ref) >= 0.35:
        return c


def strip_ground(world, strip, sign, *, scene=None):
    from path6 import MID

    if not strip["points"] or not strip["raw_ok58"]:
        return
    if scene is None:
        blocked = world.weak | world.down | world.occupied
        floor = world.floor
    else:
        blocked = scene.warning63 | scene.occupied63
        # A direct-only rear test must never inherit historical evidence.
        floor = scene.observed63 if sign < 0 else scene.floor63
    direct = np.argwhere(floor & ~blocked) - MID
    if not len(direct):
        return
    cells = np.array(np.meshgrid(sign * np.arange(8, 15), np.arange(-5, 6))).reshape(2, -1).T
    if blocked[tuple((cells + MID).T)].any():
        return
    outside = (abs(cells[:, 0]) > 8) | (abs(cells[:, 1]) > 4)
    gap = float(cKDTree(direct * D).query(cells[outside] * D)[0].max())
    strip.update(clear=gap <= 0.075, max_gap=round(gap, 4))


SIDE_TOP_M = .95  # Relative to fitted ground, as in the lab atlas.
SIDE_FLOOR_BAND_M = .075  # Raw candidates only. side_strip verifies measured ground.


def _side_scan(x, y, z, plane, sign, stamp):
    from core16 import DROP_BELOW, POSITIVE_MIN

    a, b, c = plane
    roi = (abs(x) <= .45) & (y * sign >= .21) & (y * sign <= .40)
    u, v = x[roi], y[roi]
    h = z[roi] - (a*u + b*v + c)
    valid = np.isfinite(h)
    finite = abs(h[valid])
    # A pure lateral move sweeps a rectangle. Include braking travel and
    # the full source cell even if only its edge can touch the envelope.
    swept = separation(u, sign*v - SIDE_PROBE/2, 0.,
                       half=(PASSAGE + SIDE_PROBE)/2) <= 0
    floor = int(np.count_nonzero(swept & (abs(h) <= SIDE_FLOOR_BAND_M)))
    drops = int(np.count_nonzero(valid & (h < DROP_BELOW)))
    raised = valid & (h >= POSITIVE_MIN) & (h <= SIDE_TOP_M)
    hits = int(np.count_nonzero(swept & raised))
    return dict(sign=sign, stamp58=stamp, points=len(h),
                floor_candidates=floor, drop_points=drops,
                raised_points=int(raised.sum()), sweep_hits=hits,
                overhead_points=int(np.count_nonzero(valid & (h > SIDE_TOP_M))),
                # Keep this field comparable with earlier trace files.
                height_outliers=int(np.count_nonzero(finite > SIDE_FLOOR_BAND_M)),
                invalid_points=len(h)-len(finite),
                max_abs_height_m=round(float(finite.max()),5) if len(finite) else None,
                raw_ok58=bool(floor and len(finite)==len(h) and not drops and not hits))


def observe(g, raw, *, defer_rear=False, defer_front=False, sides=False):
    """Coverage of two short strips outside the body. Deskewed floor plus a raw veto."""
    if raw is None or not g or "plane" not in g.diag:
        return {}
    result = {}
    a, b, c = g.diag["plane"]
    for side, sign in (("rear", -1), ("front", 1)):
        x, y, z = raw.T
        roi = (x * sign >= 0.365) & (x * sign <= 0.75) & (abs(y) <= 0.29)
        h = z[roi] - a * x[roi] - b * y[roi] - c
        result[side] = dict(
            clear=False,
            points=int(len(h)),
            stamp58=g.diag.get("scan_ns"),
            raw_ok58=bool(
                len(raw) > 0
                and np.isfinite([a, b, c]).all()
                and np.isfinite(h).all()
                and not (abs(h) > 0.075).any()
            ),
            max_gap=None,
        )
        if (side == "rear" and defer_rear) or (side == "front" and defer_front):
            result[side]["deferred"] = True
        else:
            strip_ground(g, result[side], sign)
    if sides:
        for name, sign in (("left", 1), ("right", -1)):
            result[name] = _side_scan(x, y, z, (a,b,c), sign, g.diag.get("scan_ns"))
    return result


def yaw_path(s, delta):
    ang = s.yaw + np.linspace(0, delta, max(3, math.ceil(abs(delta) / 0.02) + 1))
    return np.c_[ang * 0, ang * 0, ang]


def straight(s, d):
    return dense(np.array([[0.0, 0.0, s.yaw], [*(rot(s.yaw)[:, 0] * d), s.yaw]]))


def assess(s, path, envelope=PASSAGE):
    why = sweep(s, path, True, half_width=envelope/2)
    return why if why != "CLEAR" or corridor56(s, path) >= envelope else "NARROW"


def precise_scan(s, delta):
    """Prove a pure yaw using the unrounded source squares plus this scan."""
    from as2_agent.navigation.pivot61 import free
    from follow17 import LIMIT

    grid = getattr(s, "live_grid62", {})
    if (not getattr(s, "scan_sources63", None) or not 0 < abs(delta) <= .22
            or not all(k in grid for k in ("occ", "weak", "drops"))):
        return False
    n = math.ceil(abs(delta)/.004)
    path = np.zeros((n+1, 3))
    path[:, 2] = np.linspace(0., delta, n+1)
    pad = math.hypot(LIMIT.half_length + LIMIT.clearance, LIMIT.sweep_half_width) * abs(delta)/(2*n)
    for name in ("occ", "weak", "drops"):
        points = np.asarray(grid[name], float).reshape(-1,2)*D
        if not np.isfinite(points).all() or not free(points[(abs(points)<.55).all(1)], path, pad):
            return False
    return source_clear(s, path, pad, LIMIT, scan=True)


def escape(s, person):
    # Only turn if the rotated chassis and a subsequent forward leg both fit.
    options = []
    for angle in (0.24, -0.24, 0.48, -0.48, 0.72, -0.72):
        arc = yaw_path(s, angle)
        if assess(s, arc) != "CLEAR":
            continue
        a = s.yaw + angle
        end = rot(a)[:, 0] * 0.30
        onward = dense(np.array([[0.0, 0.0, a], [*end, a]]))
        if assess(s, onward) != "CLEAR":
            continue
        if np.linalg.norm(person - end) < 0.86:
            continue
        options.append(
            (float(np.linalg.norm(person - end) + abs(angle) * 0.15), angle, arc)
        )
    return min(options, key=lambda v: v[0]) if options else None


def bypass_route(scene, bias):
    """Find a single visible diagonal past a frontal obstruction with room to spin."""
    local = scene.relative(scene.hits)
    ahead = local[(local[:, 0] > 0) & (local[:, 0] <= 1.05) & (abs(local[:, 1]) <= 0.25)]
    if not len(ahead):
        return None
    target_x = float(ahead[:, 0].max()) + 0.42
    for angle in (0.42, 0.56, 0.70, 0.84, 0.98):
        length = target_x / math.cos(angle)
        if length > BYPASS_LIMIT:
            break
        for sign in (bias, -bias):
            delta = angle * sign
            heading = scene.yaw + delta
            dest = rot(heading)[:, 0] * length
            if np.any(np.linalg.norm(scene.hits - dest, axis=1) < 0.53):
                continue
            path = dense(np.array([[0., 0., heading], [*dest, heading]]))
            if (corridor56(scene, path) >= 0.58 and assess(scene, yaw_path(scene, delta)) == "CLEAR"
                    and sweep(scene, path, True) == "CLEAR"):
                return delta, length
    return None


class DoorMemory(NamedTuple):
    epoch: int
    seq: int
    start: float
    origin: np.ndarray
    point: np.ndarray
    normal: float
    depth: float
    heading: float
    narrow: float | None


class Search:
    def __init__(self, cfg, step=False):
        self.step = step
        self.cfg = dict(cfg["target"], recover_min_cos=RECOVER_COS)
        self.reset()

    def reset(self):
        self.task = self.ref = self.last = self.start = self.phase_t = self.first = None
        self.direction = 1
        self.total = self.progress = self.sector = 0.0
        self.used = False
        self.shift = None
        self.views = []
        self.face = None
        self.blocked = False
        self.done = False
        self.reversed = False
        self.turn_blocked_since = None
        self.turn_frontiers = {}
        self.epoch = None
        self.bias = 1
        self.requery = False
        self.last_lock = None
        self.center_origin = None
        self.center_relock_used = False
        self.extent = [0.0, 0.0]
        self.bypass = None
        self.pass_checked = self.pass_moving = False
        self.door68 = None

    def remember_door(self, r, p):
        """Anchor only a checked passage toward a person beyond the exit."""
        self.door68 = None
        door = (r.get("nav50") or {}).get("passage65") or {}
        if (r.get("nav50") or {}).get("result") == "NARROW_ARC":
            # The tangent from a tracking arc cannot authorize a blind straight leg.
            return
        if (not self.step or door.get("state") not in ("PASSAGE_ALIGN","PASSAGE_CROSSING")
                or not p.get("valid") or p.get("why") not in ("NAV_PIVOT","NAV_DRIVE")
                or not all(number(r.get(k)) for k in ("x_m","y_m","xy_disagreement_m"))
                or not 0 <= r["xy_disagreement_m"] <= .15):
            return
        path = r["path"]
        pose = np.asarray(path["odom30"],float)
        _, center, end = np.asarray(door["waypoints_m"],float)
        normal = door["normal_rad"]
        person = np.array([r["x_m"],r["y_m"]])
        if ((person-center) @ rot(normal)[:,0] <= door["depth_m"]
                or np.linalg.norm(person-end) < p["goal"]):
            return
        self.door68 = DoorMemory(path["map47"]["epoch"], r["seq"], r["t_s"], pose[:2].copy(),
                       pose[:2]+rot(pose[2]) @ center, pose[2]+normal, door["depth_m"],
                       pose[2]+door["heading_rad"],
                       door["width_m"] if narrow_proof(r["nav50"],p.get("cmd")) else None)

    def clear_door_front(self, r, s, g):
        """Distinguish jambs from a frontal obstruction before requesting reverse."""
        from follow17 import LIMIT, plan
        from as2_agent.following.follow56 import NARROW_LIMIT
        door = self.door68
        if (not door or r["state"] != "LOST" or r.get("detector_count") != 0
                or not g or g.diag["map47"]["epoch"] != door.epoch
                or not 0 < r["t_s"]-door.start <= 18.):
            return False
        envelope = NARROW_WIDTH if door.narrow else PASSAGE
        check = plan(s.occupied63 | s.warning63,s.floor63,[BYPASS_SPEED,0.,0.],
                     NARROW_LIMIT if door.narrow else LIMIT,BYPASS_PROBE,rear_ground=False)
        return (check["status"] == "CLEAR" and
                assess(s,straight(s,BYPASS_PROBE),envelope) == "CLEAR")

    def finish_door(self, r, g, s, diag):
        from as2_agent.navigation.passage_control65 import lost_line, tail_radius
        epoch, seq, start, origin, point, normal, depth, heading, narrow = self.door68
        pose = np.asarray(g.diag["odom30"],float)
        now = r["t_s"]
        center = (point-pose[:2]) @ s.R
        angle = wrap(normal-pose[2]+s.yaw)
        tail = -float(center @ rot(angle)[:,0])-depth-tail_radius(pose[2]-normal)
        diag["tail_clear_m68"] = round(tail,3)
        if (epoch != self.epoch or g.diag["map47"].get("reset") or not self.ref
                or not 0 < now-start <= 18. or seq >= r["seq"]
                or np.linalg.norm(pose[:2]-origin) >= BYPASS_LIMIT):
            diag["door68"] = "EXPIRED"
        elif tail >= 0:
            diag["door68"] = "EXIT"
        else:
            if narrow is not None:
                delta = wrap(pose[2]-normal)
                length = (-tail+.035)/math.cos(delta) if abs(delta) <= .08 else math.inf
                offset = abs(float(s.relative(center)[1]))
                line = ((0.,length) if 0 < length <= BYPASS_LIMIT
                        and 2*offset+NARROW_WIDTH <= narrow*math.cos(delta)
                        and abs(g.twist[2]) < .05 and abs(g.twist[1]) < .03
                        and -.03 <= g.twist[0] <= BYPASS_SPEED+.04 else None)
            else:
                line = lost_line(s, center, angle, depth, wrap(heading-pose[2]+s.yaw))
            if line is not None:
                turn,length = line
                if abs(turn) > .035 and self.bypass is None:
                    diag.update(door68="ALIGN",phase="PASSAGE_ALIGN")
                    return "SCAN",[0.,0.,math.copysign(.18,turn)],yaw_path(s,turn)
                if r.get("detector_count") == 0 and not (r.get("identity") or {}).get("candidates"):
                    if self.bypass is None:
                        self.bypass = (pose[:2].copy(),pose[2]+turn,length,start,seq)
                        self.pass_moving = False
                    diag["door68"] = "CROSSING"
                    if narrow is not None:
                        diag.update(envelope68=NARROW_WIDTH,opening68=narrow)
                    action = self.pass_obstacle(r,g,s,diag)
                    if self.bypass is None:
                        self.door68 = None
                    return action
                diag["door68"] = "VISIBLE"
            else:
                diag["door68"] = "ROUTE_CHANGED"
        self.door68 = self.bypass = None
        self.used = self.pass_checked = self.pass_moving
        if diag["door68"] == "EXIT":
            self.restart_sweep()
            self.used = self.pass_checked = True
        return None

    def pass_obstacle(self, r, g, scene, diag, *, station=False):
        from follow17 import LIMIT, plan
        from as2_agent.navigation.proof57 import mission_clear

        pose = np.asarray(g.diag["odom30"], float)
        origin, heading, length, start, seq = self.bypass
        # A station leg starts at translation. The body centre can move
        # appreciably around the feet while yawing into alignment.
        aligning = station and not self.pass_moving
        along, across = (0., 0.) if aligning else (pose[:2] - origin) @ rot(heading)
        remaining = min(BYPASS_LIMIT, float(length - along))
        error = wrap(heading - pose[2])
        if aligning:
            diag.update(turn_error_rad=round(error,4),pivot_shift_m=round(math.dist(origin,pose[:2]),4))
        diag.update(bypass_m=round(length, 3), remaining_m=round(remaining, 4), leg_seq=seq)
        turning = abs(error) > .035 and not self.pass_moving
        turn_cmd = [0.,0.,math.copysign(.20 if abs(error)>.13 else .18,error)]
        probe = turn_cmd if station and turning else [BYPASS_SPEED,0.,0.]
        if station and not self.obstacles.clearance(r,diag,probe,"station",reach=0. if turning else BYPASS_PROBE):
            return None
        if r.get("mission78"):
            route_clear = mission_clear(dict(seq=r["seq"],task=r["task"],stamp=r["stamp_ns"],
                obstacle_source=r["mission78"].get("obstacle_source"),
                kind="SCAN" if station and turning else "BYPASS",reach=0. if station and turning else BYPASS_PROBE,
                detectors=r.get("detector_count"),mission80=diag.get("mission80")),probe)
        else:
            # During ordinary follow recovery an unidentified track can be
            # the lost target. Never apply this identity rule to missions.
            route_clear = r.get("detector_count") == 0
        if (r["state"] != "LOST" or not route_clear
                or r.get("identity", {}).get("candidates") or g.diag["map47"].get("reset")
                or r["t_s"] - start > 22 or abs(across) > 0.075 or along < -0.04):
            diag["phase"] = "BYPASS_INTERRUPTED"
        elif remaining <= 0.015:
            diag["phase"] = "BYPASS_COMPLETE"
        elif turning:
            arc = yaw_path(scene, error)
            if aligning and (self.turn_progress is None or abs(error)<self.turn_progress[0]-.02):
                self.turn_progress=(abs(error),r["t_s"])
            if assess(scene, arc) != "CLEAR":
                diag["phase"] = "BYPASS_TURN_BLOCKED"
            elif aligning and r["t_s"]-self.turn_progress[1]>3.:
                diag["phase"] = "STATION_TURN_STALLED"
            else:
                diag["phase"] = "BYPASS_TURN"
                return "SCAN", turn_cmd, arc
        elif abs(error) <= 0.075:
            # Settle once after turning. A walking gyro transient is not
            # another turn. The measured, transition and command sweeps
            # in Follow.step still run on every translation.
            if not self.pass_moving and abs(g.twist[2]) > 0.045:
                diag["phase"] = "BYPASS_SETTLE"
                return None
            if aligning and self.turn_progress is not None:
                # The old vector and its length were measured before the turn.
                self.bypass = None
                diag["phase"] = "STATION_REPLAN"
                return None
            if aligning:
                self.bypass=(pose[:2].copy(),heading,length,r["t_s"],r["seq"])
            cmd = [BYPASS_SPEED, 0., 0.]
            path = straight(scene, max(BYPASS_PROBE, remaining))
            if not hasattr(scene, "occupied63"):
                scene.bind_scan(g)
            from as2_agent.following.follow56 import NARROW_LIMIT
            narrow = narrow_proof(diag,cmd)
            check = plan(scene.occupied63 | scene.warning63, scene.floor63, cmd,
                         NARROW_LIMIT if narrow else LIMIT,
                         max(BYPASS_PROBE,remaining) if narrow else BYPASS_PROBE, rear_ground=False)
            route = assess(scene,path,NARROW_WIDTH if narrow else PASSAGE)
            if check["status"] == "CLEAR" and route == "CLEAR":
                self.pass_moving = True
                diag["phase"] = "BYPASS"
                return "BYPASS", cmd, path
            diag.update(phase="BYPASS_BLOCKED", live=check["status"], route=route)
        else:
            diag["phase"] = "BYPASS_DEVIATION"
        self.bypass = None
        self.first = None
        self.progress = self.sector = 0.
        self.extent = [0., 0.]
        self.last = None
        # Only spend the one translation when it may already have started.
        # A turn blocked or interrupted before takeoff can be planned again.
        retry = (not self.pass_moving and abs(along) < .04 and abs(across) < .04
                 and diag["phase"] in ("BYPASS_TURN_BLOCKED", "BYPASS_INTERRUPTED"))
        self.used = self.pass_checked = not retry
        return None

    def remember(self, r, p):
        if (
            r["state"] == "TRACK"
            and r["identity_check"] in ("SINGLE", "DISTINCT")
            and r.get("status") == "OK"
            and p.get("action57") != "CENTER" and p.get("why") != "RANGE_UNCERTAIN"
            and r.get("box")
        ):
            # Direction only. Do not reuse a previous task's person or depth.
            sign = 1 if sum(r["box"][::2]) < 1920 else -1
            if (
                self.start is not None
                or self.last_lock is None
                or r["t_s"] - self.last_lock > 0.35
            ):
                self.reset()
            self.center_origin = None
            self.center_relock_used = False
            self.last_lock = r["t_s"]
            self.task = r["task"]
            self.bias = sign
            self.direction = sign
            self.start = self.first = None
            self.ref = (r["target_id"], r["t_s"])
            self.remember_door(r,p)
            self.last = None

    def retreat_context64(self, r):
        return bool(self.step and self.ref and self.task == r["task"] and not self.done
                and r.get("back57") and r.get("trail58") and not r.get("api_error")
                and not r.get("full57", {}).get("hits")
                and r["path"].get("registered") and not r["path"]["map47"].get("reset")
                and (self.start is None or r["t_s"] - self.start <= 120)
                and self.total <= math.tau * 2 + .6)

    def can_retreat(self, r):
        if not self.retreat_context64(r):
            return False
        identity = r.get("identity") or {}
        candidates = identity.get("candidates", [])
        if r.get("state") == r.get("identity_check") == "LOST":
            if r.get("status") != "NO_TARGET" or r.get("target_id") is not None:
                return False
            count = r.get("detector_count")
            if count == 0:
                return not candidates
            from as2_agent.navigation.proof57 import weak_search_boxes
            raw = (r.get("overlap_review") or {}).get("raw", [])
            if count == 1 and not raw and len(candidates) == 1:
                raw = candidates
            if (count == 1 and not raw and not candidates and not r.get("track_ids")
                    and identity.get("reason") == "NO_TRACK" and r.get("single_raw64")):
                raw = [r["single_raw64"]]
            if (identity.get("prior_id") != self.ref[0]
                    or identity.get("reason") not in ("LOW_CONF", "NO_TRACK")
                    or any(q.get("gate") != "LOW_CONF" or q.get("id") == self.ref[0]
                           or not number(q.get("recent_cos")) or q["recent_cos"] >= RECOVER_COS
                           for q in candidates) or not weak_search_boxes(raw, count)):
                return False
            r["weak_boxes63"] = [dict(box=q["box"], confidence=q["confidence"]) for q in raw]
            return True
        # A visible, unconfirmed track may only authorize moving away from a
        # blocked turn. Never reuse its previous depth or steer toward it.
        v = r.get("visual53") or {}
        tid = self.ref[0]
        from as2_agent.navigation.proof57 import peripheral_boxes63
        count = r.get("detector_count")
        raw = (r.get("overlap_review") or {}).get("raw", [])
        return (r.get("state") == r.get("identity_check") == "REVIEW"
                and r.get("status") == "NO_CURRENT_FIX"
                and (count == 1 or peripheral_boxes63(raw, tid, count))
                and r.get("track_ids") == [tid] and len(candidates) == 1
                and candidates[0].get("gate") == "ELIGIBLE"
                and candidates[0].get("id") == identity.get("prior_id") == r.get("target_id") == tid
                and v.get("id") == tid and v.get("result") == "FULL_REVIEW"
                and v.get("source") == "MASK_NOW" and v.get("depth_status") == "OK"
                and number(v.get("measured_m")) and v["measured_m"] > r["follow6"]["goal"] + .10)

    def restart_sweep(self):
        # A changed observation point invalidates old arcs, not the task.
        # Keep the task-wide timeout and accumulated rotation budget.
        self.first = self.last = self.phase_t = self.face = self.shift = self.bypass = None
        self.views.clear()
        self.turn_frontiers.clear()
        self.turn_blocked_since = None
        self.reversed = False
        self.progress = self.sector = 0.
        self.extent = [0., 0.]

    def center_visible(self, r, g, s, diag):
        """Recover depth at the camera edge by yaw alone, never by extrapolating range."""
        from as2_agent.navigation.proof57 import CENTER_CAUSES, center_command, center_identity
        aim = r.get("aim44") or {}
        packet = r["follow6"]
        cause = packet.get("why")
        angle = aim.get("ray_deg")
        box = r.get("box")
        usable_crop = (aim.get("clipped") is True and isinstance(box, (list, tuple))
                       and len(box) == 4 and all(map(number, box)) and 0 <= box[1] < box[3] < 1078
                       and box[3] - box[1] >= 105 and (cause == "TARGET_EDGE" or box[1] < 3))
        sparse_pivot = cause == "RANGE_UNCERTAIN"
        if (cause not in CENTER_CAUSES
                or packet.get("valid") or not g or s is None
                or not g.diag.get("registered") or not g.diag.get("map47")
                or g.diag["map47"].get("reset") or not 0 <= r["gap_ms"] <= 50
                or not center_identity(r.get("identity_check"), r.get("detector_count"))
                or r.get("target_id") not in (r.get("track_ids") or ())
                or (not sparse_pivot and r.get("status") not in ("SPARSE", "LOW_COVERAGE", "EDGE_CROP"))
                or not number(r.get("conf")) or not TARGET_CONF <= r["conf"] <= 1
                or r.get("identity", {}).get("prior_id") != r.get("target_id")
                or r.get("identity", {}).get("reason") != "ACCEPTED"
                or aim.get("source") != "TORSO"
                or (aim.get("clipped") is not False and not usable_crop)
                or not number(angle) or not 35 <= abs(angle) <= 65 or not number(aim.get("u"))
                or angle * (960 - aim["u"]) <= 0):
            return None
        if sparse_pivot:
            from person6 import consistent_range, MIN_RANGE_SUPPORT
            from bearing44 import compare, MAX_ERROR
            nav = r.get("nav50") or {}
            if (r.get("status") != "OK" or nav.get("mode") != "PIVOT"
                    or nav["cmd"][2] * angle <= 0 or not consistent_range(r)
                    or not number(r.get("support")) or not 0 < r["support"] < MIN_RANGE_SUPPORT
                    or r["x_m"] <= packet["goal"] + .10):
                return None
            angles = compare(r)
            if not angles or abs(angles["delta_deg"]) > MAX_ERROR:
                return None
        for name in ("CAD_Z90", "X_TEST"):
            layer = r.get(name) or {}
            front = layer.get("front44")
            if sparse_pivot and (layer.get("status") != "OK" or not number(front)):
                return None
            # At the image edge the alternative projection often includes
            # distant background. Require the nearest return itself to be far.
            conflict = layer.get("status") in ("TWO_LAYERS", "MIXED_DEPTH")
            if (not conflict and (layer.get("nearer37")
                    or layer.get("status") not in (None, "OK", "SPARSE", "LOW_COVERAGE"))):
                return None
            if conflict or front is not None:
                if not number(front) or front <= packet["goal"] + .10:
                    return None
                # At the side of the image forward x understates planar range.
                # Only an in-place re-centering turn may use this evidence.
                if front <= 1.23:
                    nearest = layer.get("nearest_m")
                    if (cause != "LOW_COVERAGE" or not number(nearest)
                            or nearest <= 1.23 or layer.get("nearer37")):
                        return None
        heading = g.diag["odom30"][2]
        if not math.isfinite(heading):
            return None
        key = (r["task"], r["target_id"], g.diag["map47"]["epoch"])
        # A real reacquisition creates a new bearing reference. Repeated
        # crops or TRACK/REBOUND flicker cannot renew it indefinitely.
        if (self.start is not None and not self.center_relock_used
                and r["identity"].get("previous_state") == "REBOUND"):
            self.center_origin = None
            self.center_relock_used = True
            diag["recenter67"] = True
        if self.center_origin is None or self.center_origin[0] != key:
            self.center_origin = (key, heading, angle)
        _, start, original = self.center_origin
        # Limit a continuous search to the initially observed side, even on a frozen image.
        delta = wrap(heading - start)
        cmd = center_command(original, angle, delta)
        if cmd is None:
            return None
        diag.update(phase="CENTER", cause=cause, initial_deg=original,
                    bearing_deg=angle, turned_rad=delta)
        return "CENTER", cmd, yaw_path(s, math.copysign(.14, angle))

    @staticmethod
    def check_center(s, proposal, diag):
        """Resolve a coarse-grid conflict using the same source cells as search."""
        _, cmd, arc = proposal
        coarse = assess(s, arc)
        if coarse == "CLEAR":
            return True
        diag.update(center_coarse=coarse, source_scan63=precise_scan(s, math.copysign(.14, cmd[2])))
        if diag["source_scan63"]:
            s.scan_arc63 = arc
        return diag["source_scan63"]

    def prepare_center(self, r, g, s, back):
        """Resolve bearing-only recovery before the planner discards a missing fix."""
        if self.task != r["task"]:
            self.reset()
            self.task = r["task"]
        if self.bypass or r.get("api_error"):
            return False
        diag = dict(phase="WAIT", state="TRACK")
        proposal = self.center_visible(r, g, s, diag)
        if proposal is None:
            return False
        # Only this scene may consume this decision. Never reuse an old arc.
        s.center_plan = (proposal, diag)
        enabled = self.step and r.get("back57") and r.get("trail58")
        if enabled and back is not None and back.trigger == "CENTER_BLOCKED":
            # Re-evaluate the turn only when the odometry leg finishes.
            return True
        if self.check_center(s, proposal, diag) or not enabled or back is not None:
            return False
        # A lateral/rear conflict alone is not a reason to back up.
        live = np.asarray(s.live_grid62.get("occ", []),float).reshape(-1,2)*D
        xy = np.vstack((s.relative(s.hits),live))
        return bool(((xy[:,0] > 0) & (xy[:,0] <= L+.10)
                     & (abs(xy[:,1]) <= PASSAGE/2+D)).any())

    def inspect57(self, r, g, s):
        t = r["t_s"]
        if self.task != r["task"]:
            self.reset()
            self.task = r["task"]
        state = r["state"]
        diag = r["seek57"] = dict(phase="WAIT", state=state)

        def hold(why):
            diag["phase"] = why
            if self.bypass is not None:
                self.door68 = None
                self.used = self.pass_checked = self.pass_moving
                self.bypass = None
                self.first = self.last = None
                self.progress = self.sector = 0.
                self.extent = [0., 0.]

        if state == "TRACK" and getattr(s, "center_plan", None) is not None:
            proposal, detail = s.center_plan
            diag.update(detail)
            nav = r["nav50"]
            if nav.get("center_retreat"):
                diag.update(phase=nav["mode"], rear=(r.get("rear58") or {}).get("reason"))
                return None
            if nav.get("completed_leg67") is not None:
                self.check_center(s, proposal, diag)
            return proposal
        if state == "TRACK" and not r.get("api_error") and not self.bypass:
            proposal = self.center_visible(r, g, s, diag)
            if proposal is not None:
                self.check_center(s, proposal, diag)
                return proposal
        if state in ("PAUSED", "LOCKED", "TRACK", "REBOUND") or r.get("api_error"):
            if state != "TRACK" or r.get("api_error"):
                self.door68 = None
            return hold(state)
        if (
            not g
            or s is None
            or not g.diag.get("registered")
            or not 0 <= r["gap_ms"] <= 50
        ):
            self.door68 = None
            return hold("NO_MAP")
        ep = g.diag["map47"]["epoch"]
        yaw = g.diag["odom30"][2]
        if self.epoch is not None and self.epoch != ep:
            self.restart_sweep()
            self.pass_checked = False
            diag["map_reset63"] = True
        self.epoch = ep
        if self.last is not None:
            delta = wrap(yaw - self.last)
            if abs(delta) > 0.35:
                self.done = True
            self.progress += delta
            self.total += abs(delta) if abs(delta) > 0.001 else 0
            self.extent = [
                min(self.extent[0], self.progress),
                max(self.extent[1], self.progress),
            ]
        self.last = yaw
        if self.start is None:
            self.start = t
        diag.update(
            degrees=round(math.degrees(self.progress), 1),
            covered=round(math.degrees(self.extent[1] - self.extent[0]), 1),
        )
        if self.done:
            return hold("SCAN_DONE")
        nav = r.get("nav50", {})
        if nav.get("lost_retreat63"):
            self.door68 = None
            if self.bypass is not None and self.pass_moving:
                self.used = True
            self.bypass = self.shift = None
            self.pass_checked = self.used
            if nav.get("leg62"):
                self.restart_sweep()
            diag.update(front_m63=nav.get("front_m63"), rear=(r.get("rear58") or {}).get("reason"))
            phase = nav["mode"]
            if phase in ("LOST_FRONT_BLOCKED", "BACKUP_BLOCKED"):
                phase = (nav.get("attempt60") or {}).get("phase", phase)
                if phase == "REAR_VETO":
                    phase = diag["rear"] or phase
            # A rejected proposal is not an active leg. Keep trying both
            # directions from this pose when no mapped exit can be started.
            if (state != "LOST" or nav["mode"] != "LOST_FRONT_BLOCKED"
                    or (nav.get("attempt60") or {}).get("phase") not in ("REAR_VETO", "SWEEP_VETO")):
                return hold(phase)
            diag["retreat_denied63"] = phase
            self.pass_checked = False
        if (self.door68 is not None and state == "LOST" and self.step
                and not r.get("full57", {}).get("hits") and not self.done
                and t-self.start <= 120 and self.total <= math.tau*2+.6):
            proposal = self.finish_door(r,g,s,diag)
            if proposal is not None or self.bypass is not None:
                return proposal
        if self.first is None:
            self.first = t
        if t - self.first < 0.6:
            return hold("SETTLE")
        if t - self.start > 120 or self.total > math.tau * 2 + 0.6:
            self.done = True
            return hold("SCAN_LIMIT")
        if state in (
            "ASKING",
            "RETRY_WAIT",
            "AMBIGUOUS",
            "API_ERROR",
            "CONFIRM",
        ) or r.get("full57", {}).get("hits"):
            return hold("IDENTITY_CHECK")
        if state not in (
            "WAIT",
            "LOST",
            "REVIEW",
            "PARTIAL",
            "NO_MATCH",
            "RESELECT",
            "UNCERTAIN",
        ):
            return hold(state)
        if not self.pass_checked and self.bypass is None and not self.used:
            if (state == "LOST" and self.step and self.ref and r.get("detector_count") == 0
                    and not r.get("identity", {}).get("candidates") and not g.diag["map47"].get("reset")):
                route = bypass_route(s, self.bias)
                if route is not None:
                    self.pass_checked = True
                    delta, length = route
                    origin = np.asarray(g.diag["odom30"][:2], float)
                    self.bypass = (origin, yaw + delta, length, t, r["seq"])
                    self.pass_moving = False
        if self.bypass is not None:
            return self.pass_obstacle(r, g, s, diag)
        if self.phase_t is not None and t < self.phase_t:
            return hold("SECTOR_PAUSE")
        if abs(self.progress - self.sector) >= math.pi / 4:
            self.sector = self.progress
            self.requery = True
            if state != "LOST":
                self.phase_t = t + 0.4
                return hold("SECTOR_PAUSE")
        if (
            state != "LOST" and self.step
            and not self.used
            and not self.shift
            and self.face is None
            and r.get("detector_count") == 0
            and r.get("strips57", {}).get("front", {}).get("clear")
        ):
            if not self.views or abs(wrap(yaw - self.views[-1][1])) > 0.18:
                path = straight(s, 0.24)
                if assess(s, path) == "CLEAR":
                    # Score reachable observation points by visible fan and clearance.
                    rays = np.linspace(-0.7, 0.7, 17) + s.yaw
                    pts = (
                        path[-1, :2]
                        + np.c_[np.cos(rays), np.sin(rays)][:, None, :]
                        * np.linspace(0.25, 1.6, 15)[None, :, None]
                    )
                    cells = s.cells(pts.reshape(-1, 2))
                    visible = np.logical_and.accumulate(
                        ~s.occ[tuple(cells.T)].reshape(17, 15), axis=1
                    )
                    score = float(visible.mean() + corridor56(s, path))
                    self.views.append((score, yaw))
        if self.extent[1] - self.extent[0] >= math.tau - 0.02:
            if state == "LOST" or not self.step or self.used or r.get("detector_count") != 0:
                self.done = True
                return hold("SCAN_DONE")
            if self.face is None and self.views:
                self.face = max(
                    self.views,
                    key=lambda item: item[0] - 0.08 * abs(wrap(item[1] - yaw)),
                )[1]
            if self.face is not None and abs(wrap(self.face - yaw)) > 0.06:
                delta = math.copysign(0.105, wrap(self.face - yaw))
                arc = yaw_path(s, delta)
                if assess(s, arc) != "CLEAR":
                    self.done = True
                    return hold("NO_VIEWPOINT")
                diag["phase"] = "FACE_VIEWPOINT"
                return "SCAN", [0.0, 0.0, math.copysign(0.22, delta)], arc
            if (
                not r.get("strips57", {}).get("front", {}).get("clear")
                or assess(s, straight(s, 0.24)) != "CLEAR"
            ):
                self.done = True
                return hold("NO_VIEWPOINT")
            self.shift = (np.array(g.diag["odom30"][:2]), yaw, t)
            self.used = True
            self.extent = [0.0, 0.0]
            return hold("PREPARE_VIEWPOINT")
        if self.shift:
            q, a, b = self.shift
            dist = np.linalg.norm(np.asarray(g.diag["odom30"][:2]) - q)
            if (
                r.get("detector_count") != 0
                or abs(wrap(yaw - a)) > 0.08
                or t - b > 5
                or dist >= 0.13
                or not r.get("strips57", {}).get("front", {}).get("clear")
            ):
                self.shift = None
                self.first = None
                self.start = t
                self.progress = self.sector = 0.0
                self.total = 0.0
                self.extent = [0.0, 0.0]
                self.reversed = False
                return hold("VIEWPOINT_STOP")
            diag["phase"] = "VIEWPOINT"
            return "VIEWPOINT", [0.05, 0.0, 0.0], straight(s, 0.24)
        sign = self.direction
        speed = LOST_SCAN_W if state == "LOST" else 0.22
        # A plausible candidate at the edge is a bearing hint, never an identity.
        items = r.get("identity", {}).get("candidates", [])
        cand = [
            c
            for c in items
            if c["gate"] == "ELIGIBLE"
            and (
                c["id"] == r.get("identity", {}).get("prior_id")
                or (c.get("recent_cos") or 0) >= self.cfg["recover_min_cos"]
            )
        ]
        if len(cand) > 1:
            return hold("AMBIGUOUS")
        if cand:
            px = 960 - sum(cand[0]["box"][::2]) / 2
            if abs(px) < 100 and t - self.start < 3:
                return hold("CENTER_REVIEW")
            if abs(px) >= 100 and t - self.start < 6:
                sign = 1 if px > 0 else -1
                speed = 0.20
        if (
            self.ref
            and r.get("identity", {}).get("prior_id") == self.ref[0]
            and r.get("status") == "PERSON_CLOSE"
        ):
            return hold("PERSON_CLOSE")
        probe = 0.22 if speed > 0.22 else 0.105
        arc = yaw_path(s, sign * probe)
        why = assess(s, arc)
        if state == "LOST" and why != "CLEAR":
            # Exhaust smaller safe arcs on the departure side before
            # considering a faster turn away from the last sighting.
            if self.turn_blocked_since is None:
                self.turn_blocked_since = t
            retry = not self.reversed or t - self.turn_blocked_since >= .6
            hinted = bool(cand and t - self.start < 6)
            rates = ((LOST_SCAN_W, .22), (min(.22, speed), .105), (.18, .084), (.14, .065))
            directions = (sign, -sign) if retry and not hinted else (sign,)
            probes = ((way, rate, span) for way in directions for rate, span in rates if rate <= speed)
            for way, rate, span in probes:
                frontier = way * self.extent[int(way > 0)]
                if way != sign and way in self.turn_frontiers:
                    # A direction already retried must now reach new ground.
                    if way * self.progress + span <= self.turn_frontiers[way] + .015:
                        continue
                candidate = yaw_path(s, way * span)
                exact = assess(s, candidate) != "CLEAR"
                if exact and not precise_scan(s, way * span):
                    continue
                self.turn_blocked_since = None
                if way != sign:
                    diag.update(blocked_sign63=sign, next_sign63=way)
                    self.turn_frontiers[way] = max(frontier, way * self.progress + span)
                    self.reversed = True
                    self.direction = way
                    self.phase_t = t + .5
                    return hold("REVERSE_SCAN")
                diag.update(phase="TURN", sign=way, source_scan63=exact,
                            probe_rad63=span, rate63=rate)
                if exact:
                    s.scan_arc63 = candidate
                return "SCAN", [0., 0., way*rate], candidate
            if self.step and not self.used:
                self.pass_checked = False
            diag["blocked63"] = dict(turn=why, rear=diag.get("retreat_denied63"),
                                     detections=r.get("detector_count"))
            return hold("SWEEP_" + why)
        self.turn_blocked_since = None
        if why != "CLEAR":
            if not self.reversed and assess(s, yaw_path(s, -sign * probe)) == "CLEAR":
                self.reversed = True
                self.direction = -sign
                self.start = min(self.start, t - 6.0)
                self.phase_t = t + 0.5
                return hold("REVERSE_SCAN")
            return hold("SWEEP_" + why)
        diag.update(phase="TURN", sign=sign)
        return "SCAN", [0.0, 0.0, sign * speed], arc


def overlap_review(s, person):
    # Counterfactual exit poses are diagnostics only, never authorization.
    out = dict(
        cause="OCCUPIED_START", recheck=True, rear_current=bool(s.rear), exits=[]
    )
    for side in (-1, 1):
        for x in (0.0, -0.1, -0.2):
            p = np.array([x, 0.28 * side]) @ rot(s.yaw).T
            end = np.array([p, p + rot(s.yaw)[:, 0] * 0.4])
            path = dense(np.c_[end, [s.yaw, s.yaw]])
            if assess(s, path) == "CLEAR":
                out["exits"].append([x, 0.28 * side])
                break
    return out


def braking_exit(scene, twist, limits, *, receding=False, audit=None):
    """Recheck measured braking against original cells before map rounding."""
    if not scene.rear or not getattr(scene, "exit57", False):
        if audit is not None:
            audit.update(source="REAR_UNVERIFIED")
        return False
    return measured_clear(scene, twist, limits, receding=receding, audit=audit)


def braking_path(twist, limits, travel=0.0):
    """Body-frame poses and sampling allowance through the longer of travel and braking."""
    from dataclasses import replace
    from sweep16 import trajectory

    poses, pad, _ = trajectory(twist, replace(limits, max_step=0.002), travel)
    return poses, pad


def measured_clear(scene, twist, limits, *, receding=False, travel=0.0, scan=False, audit=None):
    poses, pad = braking_path(twist, limits, travel)
    return source_clear(scene, poses, pad, limits, receding=receding, scan=scan, audit=audit)


def source_clear(scene, poses, pad, limits, *, receding=False, scan=False, audit=None):
    from as2_agent.navigation.pivot61 import free

    mapped = poses.copy()
    mapped[:, :2] = poses[:, :2] @ rot(scene.yaw).T
    mapped[:, 2] += scene.yaw
    reach = np.max(abs(mapped[:, :2]), axis=0) + 0.52
    rolling = scene.hits
    if getattr(scene, "atlas85", None) is not None:
        rolling, _, angle = scene.atlas85
        atlas = np.column_stack((mapped[:,:2] @ rot(angle).T, mapped[:,2]+angle))
        for hits,size in fixed_layers(scene):
            if not free(hits,atlas,pad,half_width=limits.sweep_half_width,cell_size=size):
                if audit is not None:
                    audit.update(source="ATLAS",cell_m=float(size))
                return False
    points = rolling[(abs(rolling) <= reach).all(axis=1)]
    sources = getattr(scene, "scan_sources63" if scan else "sources62", {})
    retreat = receding and getattr(scene, "verified_tail58", False)
    if retreat and len(points):
        # The live grid already swept the physical body. Historical front
        # cells must not reintroduce a clearance buffer at a rounded pose.
        # Keep cells that could straddle the centre line or enter the rear.
        margin = D / math.sqrt(2) + pad
        fwd = ((points[None, :, 0] - mapped[:, None, 0]) * np.cos(mapped[:, 2, None])
               + (points[None, :, 1] - mapped[:, None, 1]) * np.sin(mapped[:, 2, None]))
        points = points[(fwd <= margin).any(axis=0)]
    coarse, original = [], []
    for point, key in zip(points, scene.cells(points)):
        entry = sources.get(tuple(key))
        if entry and entry[0]:
            original.extend(entry[0])
        else:
            coarse.append(point)
    if coarse and not free(np.asarray(coarse), mapped, pad):
        if audit is not None:
            audit.update(source="LOCAL_GRID",cell_m=float(D))
        return False
    if not original:
        return True
    boxes = np.asarray(original)
    if not np.isfinite(boxes).all():
        if audit is not None:
            audit.update(source="INVALID_SOURCE")
        return False
    origin = scene.pose62
    local = (boxes[:, :2] - origin[:2]) @ rot(origin[2])
    delta = local[None, :, :] - poses[:, None, :2]
    angle = poses[:, 2, None]
    cosine, sine = np.cos(angle), np.sin(angle)
    forward = cosine * delta[:, :, 0] + sine * delta[:, :, 1]
    lateral = cosine * delta[:, :, 1] - sine * delta[:, :, 0]
    relative = angle + origin[2] - boxes[:, 2]
    front = limits.half_length + limits.clearance
    side = limits.sweep_half_width
    if receding and not retreat:
        flank = (forward > 0.15) & (local[:, 0] > 0.15)
        side = np.where(flank, limits.half_width + limits.side_clearance / 2, side)
        front = np.where(flank, limits.half_length, front)
    blocked=(separation(forward,lateral,relative,front,side) <= .0034+pad).any()
    if blocked and audit is not None:
        audit.update(source="SOURCE_BOX")
    return not blocked



def linear_exit(s, poses, receding=False, *, padding=0.0):
    """Exact continuous swept rectangle for pure retreat. Includes full 5 cm cells.
    The 9 mm interpolation allowance is unnecessary on the receding front
    plane for a fixed-heading union. Side and tail margins remain in place.

    A straight exit may shed front reserve on an already occupied approach.
    Original front flank cells keep at least half the lateral reserve plus sway.
    The tail always sweeps the entire retreat, including its braking margin.
    """
    if (
        not s.rear
        or not getattr(s, "exit57", False)
        or not len(poses)
        or not np.isfinite(poses).all()
    ):
        return False
    if np.max(abs(poses[:, 2] - s.yaw)) > 1e-8:
        return False
    local = s.relative(poses[:, :2])
    if (
        (abs(local[:, 1]) > 1e-7).any()
        or local[:, 0].max() > 1e-7
        or local[:, 0].min() < -getattr(s, "probe58", .22) - .001
    ):
        return False
    rolling = s.hits
    if getattr(s, "atlas85", None) is not None:
        rolling, _, angle = s.atlas85
    xy = s.relative(rolling)
    radius = 0.5 * D * (abs(math.cos(s.yaw)) + abs(math.sin(s.yaw))) + padding
    # The union of all translated footprints is one rectangle. Project full
    # occupied squares onto both body axes. No sampled-turn allowance applies.
    lo = local[:, 0].min()
    verified = getattr(s, "verified_tail58", False)
    receding = (verified or receding) and lo < 0
    nose = 0.36 if receding else 0.40
    retreat = verified and receding and not padding
    # Preserve the independent tail extent used by proof57.tail_extent58.
    front = 0.0 if retreat else nose
    rear = lo - 0.40 - 0.009
    def overlaps(points,yaw,cell=D):
        return separation(points[:,0]-(front+rear)*.5, points[:,1],
                          yaw, (front-rear)*.5,cell=cell) <= padding
    if getattr(s, "atlas85", None) is not None:
        heading = s.yaw+angle
        if any(overlaps(hits @ rot(heading),heading,size).any() for hits,size in fixed_layers(s)):
            s.linear62 = "OCCUPIED"
            return False
    hit = overlaps(xy,s.yaw)
    if retreat:
        from sweep16 import DEFAULT

        for bounds, _, age in getattr(s, "sources62", {}).values():
            if age != 0 or not bounds:
                continue
            current = (np.asarray(bounds)[:, :2] - s.pose62[:2]) @ rot(s.pose62[2])
            if ((abs(current[:, 0]) <= DEFAULT.half_length + D / 2)
                & (abs(current[:, 1]) <= DEFAULT.half_width + D / 2)).all():
                s.linear62 = "CURRENT_BODY_CONTACT"
                return False
    if hit.any():
        from as2_agent.navigation.boundary62 import separated

        if not separated(s, rolling[hit], padding, receding=receding):
            s.linear62 = "OCCUPIED"
            return False
        s.linear62 = (
            "RECEDING_HISTORY"
            if getattr(s, "receding62", False)
            else "SOURCE_CELLS_CLEAR"
        )
    if hasattr(s, "live_grid62"):
        if not all(k in s.live_grid62 for k in ("occ", "weak", "drops")):
            return False
        for name in ("occ", "weak", "drops"):
            q = np.asarray(s.live_grid62.get(name, []), float).reshape(-1, 2) * D
            limit = nose + D / 2 if name == "occ" else 0.425
            if (
                (abs(q[:, 1]) <= 0.235 + padding)
                & (q[:, 0] <= limit + padding + 1e-9)
                & (q[:, 0] >= lo - 0.434 - padding)
            ).any():
                s.linear62 = "CURRENT_" + name.upper()
                return False
    if verified:
        return True
    q = s.relative(s.unknown)
    tail = q[
        (q[:, 0] < -0.41)
        & (q[:, 0] >= lo - 0.41 - radius)
        & (abs(q[:, 1]) <= 0.21 + radius)
    ]
    if len(tail):
        s.linear62 = "TAIL_UNVERIFIED"
        return False
    return True


def margin_recovery(s, person):
    if not s.rear:
        return None
    s.exit57 = True
    if linear_exit(s, straight(s, -0.22)):
        for dist in (0.10, 0.15, 0.20):
            if dist > getattr(s, "trail_limit58", 0.20):
                continue
            point = -dist * rot(s.yaw)[:, 0]
            for delta in (0.45, -0.45, 0.70, -0.70):
                turn = yaw_path(s, delta)
                turn[:, :2] += point
                leg = straight_at(point, s.yaw + delta, 0.25)
                tail = np.vstack([turn, leg])
                if (
                    assess(s, tail) == "CLEAR"
                    and np.linalg.norm(leg[-1, :2] - person) > 0.86
                ):
                    return dist, tail
    s.exit57 = False
    return None


def straight_at(start, angle, dist):
    end = start + rot(angle)[:, 0] * dist
    return dense(np.array([[*start, angle], [*end, angle]]))
