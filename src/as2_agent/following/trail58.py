"""Select a supported retreat before motion and keep its endpoint bound to the leg."""

from copy import copy
import time
import numpy as np
from scipy.spatial import cKDTree
from as2_agent.navigation.grid50 import D, M, rot, wrap, rounded
from terrain37 import MAX_AGE_S
from as2_agent.navigation.proof57 import tail_coverage58, tail_extent58, tail_span58, tiny_other64
from as2_agent.navigation.tune63 import REVERSE_DISTANCE, REVERSE_PROBE, REVERSE_SHORT_PROBE, TARGET_CONF, reverse_reach, reverse_vx
from scene55 import box_ok, finite

REAR = np.array([(x, y) for x in range(-13, -7) for y in range(-5, 6)])
OUTSIDE = (REAR[:, 0] < -8) | (abs(REAR[:, 1]) > 4)
BRAKE_ROWS = np.array([(x, y) for x in range(-tail_extent58(REVERSE_PROBE), -13)
                       for y in range(-5, 6)])


PROBE85 = np.vstack((REAR[OUTSIDE], BRAKE_ROWS))
SHORT_PROBES = (REVERSE_SHORT_PROBE, .17, .12, .07)


def stopped_floor(live, pose, odom, t, stamp, revision):
    """Export nearby ground only. Preserve the age of the older of two returns."""
    from path6 import MID
    times = getattr(live, "floor_times85", None)
    if times is None or not revision or not stamp or not np.isfinite(t):
        return None
    frames = np.asarray([pose, odom], float)
    if frames.shape != (2, 3) or not np.isfinite(frames).all():
        return None
    ij = np.argwhere((times >= t-MAX_AGE_S) & (times <= t) & ~live.occ & ~live.revoked70)
    xy = live.relative((ij-M)*D + live.offset)
    near = (xy**2).sum(axis=1) <= 1.2**2
    xy, ij = xy[near], ij[near]
    keep = live.history63[tuple((rounded(xy)+MID).T)]
    if not keep.any():
        return None
    ages = t - times[tuple(ij[keep].T)]
    return dict(revision=revision, stamp=int(stamp), host=time.monotonic(),
                pose=frames[0].tolist(), odom=frames[1].tolist(),
                samples=np.column_stack((xy[keep], ages)).tolist())


def _carry(prev, pose, odom, stamp, revision, audit, world, strip):
    if not prev or prev.get("revision") != revision:
        return None
    try:
        old = np.asarray([prev["pose"], prev["odom"]], float)
        new = np.asarray([pose, odom], float)
        start = np.asarray(prev.get("start_odom", odom), float)
        samples = np.asarray(prev["samples"], float)
        dt = np.asarray([(stamp-prev["stamp"])*1e-9, time.monotonic()-prev["host"]])
    except (KeyError, ValueError, TypeError, OverflowError):
        return None
    if (old.shape != (2, 3) or new.shape != old.shape or start.shape != (3,)
            or not np.isfinite(start).all() or samples.ndim != 2 or samples.shape[1] != 3
            or not all(np.isfinite(a).all() for a in (old, new, samples, dt))
            or dt[0] <= 0 or dt[1] < 0):
        return None
    elapsed = float(dt.max())
    audit["elapsed_s"] = round(elapsed, 3)
    # Check continuity at the handoff, not after the robot has begun turning.
    # Unbound callers still need the original two-frame stop agreement.
    if (np.linalg.norm(start[:2]-old[1,:2]) > .12 or abs(wrap(start[2]-old[1,2])) > np.deg2rad(5)
            or ("start_odom" not in prev and np.linalg.norm(new[0,:2]-old[0,:2]) > .12)):
        audit["previous"] = "STOP_MOVED"
        return None
    valid = (samples[:, 2] >= 0) & (samples[:, 2]+elapsed <= MAX_AGE_S)
    audit["previous"] = "RECENT" if valid.any() else "EXPIRED"
    audit["recent_cells"] = int(valid.sum())
    if not valid.any():
        return None
    # Predict the current strip in the old map registration via relative
    # odometry. This transform is only for ground, never a pose correction.
    yaw = old[0,2] + wrap(new[1,2]-old[1,2])
    origin = old[0,:2] + (new[1,:2]-old[1,:2]) @ rot(old[1,2]) @ rot(old[0,2]).T
    via = strip*D @ rot(yaw).T + origin
    delta = np.linalg.norm(via-world, axis=1).max()
    audit["alignment_m"] = round(float(delta), 4)
    if delta > REVERSE_PROBE or abs(wrap(yaw-new[0,2])) > np.deg2rad(5):
        audit["previous"] = "FRAME_DISAGREEMENT"
        return None
    recent = (samples[valid,:2] @ rot(old[1,2]).T + old[1,:2]-new[1,:2]) @ rot(new[1,2])
    return recent, via, origin, yaw, delta


def _known(route, world):
    from as2_agent.mapping.navigation99 import CELL as native
    fine, origin = route.fine_grid
    coarse = np.floor(world/D+.5).astype(int)-route.lo
    detail = np.floor(world/native).astype(int)-origin
    for grid, ij in ((route.distance, coarse), (fine, detail)):
        if (ij < 0).any() or (ij >= grid.shape).any():
            return np.zeros(len(world), bool)
    return (route.distance[tuple(coarse.T)] > 0) & (fine[tuple(detail.T)] == 0)


def atlas_rear(live, route, pose, odom, stamp, revision, prev, *, epoch=None, adaptive=False):
    return _atlas_strip(live, route, pose, odom, stamp, revision, prev, PROBE85,
                        live.history63, epoch=epoch, adaptive=adaptive)


def atlas_side(live, route, pose, odom, stamp, revision, prev, strip, floor, *, epoch):
    return _atlas_strip(live, route, pose, odom, stamp, revision, prev, strip, floor, epoch=epoch)


def _atlas_strip(live, route, pose, odom, stamp, revision, prev, strip, floor, *, epoch, adaptive=False):
    """Require measured support on both registrations and the band between them."""
    from as2_agent.mapping.navigation99 import CELL as native
    from path6 import MID
    audit = dict(supported=False, known=0, required=len(strip), reason="ATLAS_UNKNOWN",
                 stamp=stamp, epoch=epoch)
    if getattr(route, "fine_grid", None) is None or not np.isfinite(pose).all():
        return audit
    world = strip*D @ rot(pose[2]).T + pose[:2]
    known = _known(route, world)
    audit["known"] = int(known.sum())
    if not known.all() and not adaptive:
        return audit
    veto = live.body_mask(live.revoked70 | live.occ)
    for key in ("occupied63", "warning63"):
        if hasattr(live, key):
            veto |= getattr(live, key)
    if veto[tuple((strip+MID).T)].any():
        return dict(audit, reason="LIVE_VETO")
    # No returns is not affirmative evidence of ground. Do not turn the static
    # atlas into simulated hits or copy its cells into the online grid.
    carried = _carry(prev, pose, odom, stamp, revision, audit, world, strip)
    pts = (np.argwhere(floor & ~veto)-MID)*D
    gap = np.full(len(world), np.inf)
    measured = np.empty_like(world)
    if len(pts):
        gap, idx = cKDTree(pts).query(strip*D)
        measured[:] = pts[idx]
    if carried is not None:
        recent, via, origin, yaw, delta = carried
        # Require support between registrations too, including the brake rows.
        band = np.linspace(via, world, 1+int(np.ceil(delta/(native*.5))))
        ij = rounded(recent)+MID
        inside = ((ij >= 0) & (ij < veto.shape)).all(axis=1)
        recent = recent[inside][~veto[tuple(ij[inside].T)]]
        corridor = _known(route, band.reshape(-1,2)).reshape(len(band), -1).all(axis=0)
        if not corridor.all():
            audit["previous"] = "ATLAS_GAP"
        if len(recent) and (adaptive or corridor.all()):
            probes = (band-origin) @ rot(yaw)
            distance, index = cKDTree(recent).query(probes)
            worst = distance.max(axis=0)
            use = (worst < gap) & corridor
            measured[use] = recent[index[0,use]]
            gap[use] = worst[use]
            audit["carried_support"] = int((use & (gap <= .075)).sum())
    if adaptive and not (known & (gap <= .075)).all():
        # A longer probe may lack evidence beyond the braking edge of a
        # shorter leg. Never infer more reach from a subset of measurements.
        for need in SHORT_PROBES:
            take = strip[:, 0] >= -tail_extent58(need)
            if (known[take] & (gap[take] <= .075)).all():
                gap, measured = gap[take], measured[take]
                audit.update(probe_m=need, known=len(gap), required=len(gap))
                if "carried_support" in audit:
                    audit.update(carried_support=int(use[take].sum()))
                break
        else:
            if not known.all():
                return audit
    if not np.isfinite(gap).all():
        return dict(audit, reason="NO_RECENT_GROUND")
    audit.update(recent_support=int((gap <= .075).sum()), max_gap_m=float(gap.max()))
    if gap.max() > .075:
        return dict(audit, reason="RECENT_GAP")
    return dict(audit, supported=True, reason="SUPPORTED", measured=measured/D)


class Trail:
    def __init__(self):
        self.segment = None
        self.approved = None

    def approve(self, r, leg):
        """Remember a checked proposal. Only the SDK guard knows if it started."""
        if self.segment and self.segment[0][3] == leg:
            binding = self.segment[0]
            target = binding[1] if binding[1] is not None else r["identity"].get("prior_id")
            self.approved = binding, target

    def continuation(self, r, back, lost_escape):
        """Identity transitions cannot create a leg or change its segment owner."""
        if not (back and self.approved and self.segment and r.get("trail58")
                and r.get("back57") and not r.get("api_error")):
            return None
        binding, target = self.approved
        task, owner, epoch, seq = binding
        if (binding != self.segment[0] or type(target) is not int or target <= 0
                or (task, epoch, seq) != (r["task"], r["path"]["map47"]["epoch"], back.seq)
                or r["seq"] <= seq or not r["path"].get("registered")
                or r["identity"].get("prior_id") != target
                or r.get("target_id") not in (None, target)):
            return None
        state, why = r.get("state"), r["follow6"].get("why")
        if state == "TRACK":
            weak = (why == "WEAK_TARGET" and box_ok(r.get("box"))
                    and finite(r.get("conf")) and 0 <= r["conf"] < TARGET_CONF)
            if (r.get("target_id") != target or r.get("status") != "OK"
                    or r.get("identity_check") not in ("SINGLE", "DISTINCT")
                    or not (r["follow6"].get("valid") or weak)):
                return None
        elif state in ("LOST", "CONFIRM", "REBOUND"):
            if why != state or r.get("identity_check") != state:
                return None
        else:
            return None
        # Do not reinterpret another person, a crowd or an unresolved detection
        # as a brief loss of the original track.
        count = r.get("detector_count")
        candidates = r["identity"].get("candidates", [])
        if (not lost_escape and owner is None and state == "LOST" and r.get("target_id") is None
                and back.trigger == "LOST_FRONT_BLOCKED" and count == len(candidates) == 1
                and r["identity"].get("reason") in ("LOW_RECENT", "SHORT_BOX")
                and tiny_other64(candidates[0], target)
                and r.get("track_ids") == [candidates[0]["id"]]):
            return dict(owner=None, target=target, other64=candidates[0])
        if count not in (0, 1) or (count == 1 and r.get("track_ids") != [target]):
            return None
        if any(c.get("id") != target for c in r["identity"].get("candidates", [])):
            return None
        # A stopped guard cannot accept continuation-only packets. Require a
        # normal tracking or search start, retaining the same mapped endpoint.
        if (r.get("inactive_leg63") == seq and owner != r.get("target_id")
                and (lost_escape or (state == "TRACK" and r["follow6"].get("valid")))):
            owner = r.get("target_id")
            binding = task, owner, epoch, seq
            self.segment = binding, self.segment[1]
            self.approved = binding, target
        return dict(owner=owner, target=target)

    @staticmethod
    def coverage(m, audit, *, short_probe=False, maximum=REVERSE_PROBE):
        if isinstance(m, np.ndarray):
            from path6 import MID
            pts = np.argwhere(m[MID-13:MID+1, MID-10:MID+11]) - [13, 10]
            extra = np.argwhere(m[MID-15:MID-13, MID-6:MID+7]) - [15, 6]
        else:
            pts = np.asarray(m.get("rear", []), float).reshape(-1, 2)
            extra = m.get("rear_brake63", [])
        if not len(pts) or not np.isfinite(pts).all():
            audit["reason"] = "NO_MAP_SUPPORT"
            return False
        strip = REAR[OUTSIDE]
        options = SHORT_PROBES
        if len(extra):
            pts = np.vstack((pts, np.asarray(extra, float).reshape(-1, 2)))
            strip = np.vstack((strip, BRAKE_ROWS))
            if not short_probe:
                options = (REVERSE_PROBE, *options)
        dist = cKDTree(pts).query(strip)[0] * D
        stance = int((~OUTSIDE).sum())
        audit.update(stance_cells=stance, queried_cells=len(strip)+stance, options58=[])
        for need in options:
            if need > maximum:
                continue
            selected = strip[:, 0] >= -tail_extent58(need)
            holes = strip[selected & (dist > .075)].tolist()
            count = int(selected.sum()) + stance
            audit.update(required_m=need, covered=count-len(holes), checked_cells=count,
                         gap_m=float(dist[selected].max()), isolated58=holes)
            covered = tail_coverage58(audit)
            audit["options58"].append(dict(need=need, map=covered))
            if covered:
                return True
        audit["reason"] = "MAP_GAP"
        return False

    def _strips(self, r, s, station, audit):
        """Offer progressively shorter, independently supported strips from one frame."""
        short = getattr(s, "short_probe85", False)
        maximum = REVERSE_SHORT_PROBE if short else REVERSE_PROBE
        extra = getattr(s, "rear_floor85", None) if station else None
        combined = None
        if extra:
            info = dict(extra() if callable(extra) else extra)
            pts = info.pop("measured", None)
            audit["atlas85"] = info
            bound = info.get("probe_m", REVERSE_PROBE)
            if bound not in (*SHORT_PROBES, REVERSE_PROBE):
                audit["reason"] = "INVALID_PROBE"
                return
            size = int((PROBE85[:, 0] >= -tail_extent58(bound)).sum())
            if (info.get("supported") is True and info.get("known") == size
                    and info.get("epoch") == r["path"]["map47"]["epoch"] and info.get("stamp")
                    and info["stamp"] == r.get("stamp_ns") == r["path"]["scan_ns"]
                    and np.shape(pts) == (size, 2)):
                combined = dict(rear=pts[:OUTSIDE.sum()], rear_brake63=pts[OUTSIDE.sum():])

        while maximum is not None:
            floor = {}
            covered = self.coverage(s.history63, floor, short_probe=short, maximum=maximum)
            # Prefer online evidence on ties. A carried strip may never extend
            # past its own stamped probe, even when another length is tried.
            if combined is not None and (not covered or floor["required_m"] < min(maximum, bound)):
                trial = {}
                if self.coverage(combined, trial, short_probe=short, maximum=min(maximum, bound)) and (
                        not covered or trial["required_m"] > floor["required_m"]):
                    floor = dict(trial, floor_source85="ATLAS_RECENT")
                    covered = True
            if not covered:
                if not audit.get("retreat_checks85"):
                    audit.update(floor)
                return
            yield floor
            # An isolated hole can become an unsupported edge when shortened.
            maximum = next((v for v in SHORT_PROBES if v < floor["required_m"]), None)

    @staticmethod
    def _station_sweep(s, need, length, check):
        from as2_agent.navigation.recovery57 import linear_exit, straight
        from follow17 import LIMIT
        from sweep16 import trajectory

        # The proposed straight command must stop inside the swept strip.
        # Measured motion is still checked independently at dispatch.
        vx = reverse_vx(length, need)
        _, _, stop = trajectory((vx, 0., 0.), LIMIT)
        check["stop_m"] = round(stop, 6)
        if not 0 < stop <= need:
            return "BRAKE_VETO"
        trial = copy(s)
        trial.rear = trial.exit57 = trial.trail58 = trial.verified_tail58 = True
        trial.probe58 = need
        if not linear_exit(trial, straight(trial, -need), receding=True):
            return "SWEEP_VETO"
        return "CLEAR"

    @staticmethod
    def _occupied(layers, station, required, progress, horizon, check):
        for source, xy in layers:
            hit = (xy[:, 0] <= -0.35) & (abs(xy[:, 1]) <= 0.29)
            if source == "ATLAS" and station:
                # Keep the original *rounded* floor edge fixed. Braking from
                # the current pose may extend it, but does not re-snap the
                # original grid to a moving origin. Include both cell edges.
                tail = max(tail_extent58(required) * D - progress,
                           tail_span58(horizon)) + D / 2
                beyond = -xy[:, 0] > tail + D / np.sqrt(2) + 1.e-9
                check.update(atlas_tail_m85=round(tail, 4),
                             atlas_outside85=int((hit & beyond & (xy[:, 0] >= -.75)).sum()))
                hit &= ~beyond
            else:
                hit &= xy[:, 0] >= -.75
            if hit.any():
                check.update(blocked_by=source, hit_xy=xy[hit][0].round(4).tolist())
                return True
        return False

    def check(self, r, s, back):
        m = r["path"]["map47"]
        direct = r.get("strips57", {}).get("rear", {})
        audit = r["rear58"] = dict(
            source="NONE", reason="DISABLED", direct=bool(direct.get("clear"))
        )

        def reject(reason):
            audit["reason"] = reason
            return False

        if not r.get("back57"):
            return False
        if not r.get("trail58") and direct.get("clear") is True:
            audit.update(source="DIRECT", reason="DIRECT")
            s.verified_tail58 = True
            return True
        if not r.get("trail58"):
            return reject("NO_DIRECT_REAR")
        pose = np.asarray(r["path"].get("odom30"), float)
        if (m.get("reset") or not r["path"].get("registered")
                or pose.shape != (3,) or not np.isfinite(pose).all()):
            return reject("POSE_RESET")
        if r.get("gap_ms") is None or not 0 <= r["gap_ms"] <= 50:
            return reject("STALE_PAIR")
        station = (r.get("mission78") or {}).get("kind") == "station"
        selecting = station and back is None
        progress = 0.
        measured_stop = 0.
        if back is None:
            self.segment = self.approved = None
            audit["coverage_query63"] = True
            strips = self._strips(r, s, station, audit)
            floor = next(strips, None)
            if floor is None:
                return False
            audit.update(floor, coverage_seq63=r["seq"], locked63=False)
            need = floor["required_m"]
        else:
            segment = getattr(self, "segment", None)
            owner = getattr(s, "retreat_owner63", r.get("target_id"))
            binding = (r["task"], owner, m["epoch"], getattr(back, "seq", None))
            if not segment or binding != segment[0]:
                return reject("SEGMENT_CHANGED")
            audit.update(segment[1], locked63=True, queried_cells=0)
            if audit.get("floor_source85") == "ATLAS_RECENT" and not getattr(s, "rear_floor85", None):
                return reject("POSE_RESET")
            dist = float((pose[:2] - back[0]) @ back[1])
            progress = max(0., dist)
            required = audit["required_m"]
            need = reverse_reach(back[2] - progress, required)
            if station:
                measured_stop = getattr(s, "reverse_stop85", None)
                if measured_stop is None or not np.isfinite(measured_stop):
                    # No measured braking horizon means no credit for progress.
                    progress = 0.
                    measured_stop = required

        # A map cell may not clear a current warning, confirmed wall or unconfirmed object in the strip.
        for k in ("weak", "drops", "occ"):
            for cell in s.live_grid62.get(k, []):
                if -15 <= cell[0] <= -7 and abs(cell[1]) <= 6:
                    return reject("REAR_" + k.upper())
        for group in r["path"]["evidence19"]["clusters"]:
            if any(-15 <= x <= -7 and abs(y) <= 6 for x, y in group["cells"]):
                return reject("REAR_CLUSTER")
        # The overlay raster is for search only. Two different atlas cells
        # can round to the same live cell just inside the rear strip.
        atlas = getattr(s, "atlas85", None)
        layers = [("ROLLING", s.relative(s.hits if atlas is None else atlas[0]))]
        if atlas is not None:
            _, fixed, angle = atlas
            layers.append(("ATLAS", fixed @ rot(s.yaw + angle)))
        if (direct.get("raw_ok58") is not True
                or direct.get("stamp58") != r["path"]["scan_ns"]):
            return reject("SCAN_UNVERIFIED" if "raw_ok58" not in direct else "REAR_RETURN")

        while True:
            required = audit["required_m"]
            length = min(REVERSE_DISTANCE, round(required - .02, 6),
                         getattr(s, "reverse_limit85", REVERSE_DISTANCE))
            check = {}
            status = "CLEAR"
            if self._occupied(layers, station, required, progress, max(need, measured_stop), check):
                status = "MAP_OCCUPIED"
            elif selecting:
                status = self._station_sweep(s, need, length, check)
            if selecting:
                audit.setdefault("retreat_checks85", []).append(
                    dict(check, probe_m=need, limit_m=length, status=status))
                # Shortening cannot clear a live/rolling hazard. A moving
                # leg never enters this loop a second time or changes anchors.
                if check.get("blocked_by") == "ATLAS" or status in ("SWEEP_VETO", "BRAKE_VETO"):
                    shorter = next(strips, None)
                    if shorter is not None:
                        audit.pop("floor_source85", None)
                        audit.update(shorter)
                        need = shorter["required_m"]
                        continue
            audit.update(check)
            if status != "CLEAR":
                return reject(status)
            break
        audit.update(
            source="ONLINE_MAP",
            reason="SUPPORTED",
            epoch=m["epoch"],
            seq=r["seq"],
            task=r["task"],
            stamp=r["path"]["scan_ns"],
            raw_ok=True,
        )
        # Restricted to this cycle's reverse checks. Never rewrite the main costmap.
        s.trail58 = True
        s.probe58 = need
        s.verified_tail58 = True
        s.trail_limit58 = length
        audit["limit_m"] = s.trail_limit58
        if back is None:
            owner = getattr(s, "retreat_owner63", r.get("target_id"))
            binding = (r["task"], owner, m["epoch"], r["seq"])
            self.segment = (binding, {k: audit[k] for k in (
                "coverage_seq63", "required_m", "isolated58", "gap_m",
                "covered", "checked_cells", "stance_cells", "floor_source85", "atlas85") if k in audit})
        return True
