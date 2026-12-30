"""Select one rear strip per retreat. Only live hazards and localization can invalidate it."""

import time
import numpy as np
from scipy.spatial import cKDTree
from as2_agent.navigation.grid50 import D, M, rot, wrap, rounded
from terrain37 import MAX_AGE_S
from as2_agent.navigation.proof57 import tail_coverage58, tail_extent58, tiny_other64
from as2_agent.navigation.tune63 import REVERSE_DISTANCE, REVERSE_PROBE, REVERSE_SHORT_PROBE, TARGET_CONF, reverse_reach
from scene55 import box_ok, finite

REAR = np.array([(x, y) for x in range(-13, -7) for y in range(-5, 6)])
OUTSIDE = (REAR[:, 0] < -8) | (abs(REAR[:, 1]) > 4)
BRAKE_ROWS = np.array([(x, y) for x in range(-tail_extent58(REVERSE_PROBE), -13)
                       for y in range(-5, 6)])


PROBE85 = np.vstack((REAR[OUTSIDE], BRAKE_ROWS))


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


def _carry(prev, pose, odom, stamp, revision, audit, world):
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
    via = PROBE85*D @ rot(yaw).T + origin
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


def atlas_rear(live, route, pose, odom, stamp, revision, prev, *, epoch=None):
    """Check the whole strip on both atlas grids and against recent measurements."""
    from as2_agent.mapping.navigation99 import CELL as native
    from path6 import MID
    audit = dict(supported=False, known=0, required=len(PROBE85), reason="ATLAS_UNKNOWN",
                 stamp=stamp, epoch=epoch)
    if getattr(route, "fine_grid", None) is None or not np.isfinite(pose).all():
        return audit
    world = PROBE85*D @ rot(pose[2]).T + pose[:2]
    known = _known(route, world)
    audit["known"] = int(known.sum())
    if not known.all():
        return audit
    veto = live.body_mask(live.revoked70 | live.occ)
    for key in ("occupied63", "warning63"):
        if hasattr(live, key):
            veto |= getattr(live, key)
    if veto[tuple((PROBE85+MID).T)].any():
        return dict(audit, reason="LIVE_VETO")
    # No returns is not affirmative evidence of ground. Do not turn the static
    # atlas into simulated hits or copy its cells into the online grid.
    carried = _carry(prev, pose, odom, stamp, revision, audit, world)
    pts = (np.argwhere(live.history63 & ~veto)-MID)*D
    gap = np.full(len(world), np.inf)
    measured = np.empty_like(world)
    if len(pts):
        gap, idx = cKDTree(pts).query(PROBE85*D)
        measured[:] = pts[idx]
    if carried is not None:
        recent, via, origin, yaw, delta = carried
        # Require support between registrations too, including the brake rows.
        band = np.linspace(via, world, 1+int(np.ceil(delta/(native*.5))))
        ij = rounded(recent)+MID
        inside = ((ij >= 0) & (ij < veto.shape)).all(axis=1)
        recent = recent[inside][~veto[tuple(ij[inside].T)]]
        if not _known(route, band.reshape(-1,2)).all():
            audit["previous"] = "ATLAS_GAP"
        elif len(recent):
            probes = (band-origin) @ rot(yaw)
            distance, index = cKDTree(recent).query(probes)
            worst = distance.max(axis=0)
            use = worst < gap
            measured[use] = recent[index[0,use]]
            gap[use] = worst[use]
            audit["carried_support"] = int((use & (gap <= .075)).sum())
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
    def coverage(m, audit, *, short_probe=False):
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
        options = (REVERSE_SHORT_PROBE, .17, .12, .07)
        if len(extra):
            pts = np.vstack((pts, np.asarray(extra, float).reshape(-1, 2)))
            strip = np.vstack((strip, BRAKE_ROWS))
            if not short_probe:
                options = (REVERSE_PROBE, *options)
        dist = cKDTree(pts).query(strip)[0] * D
        stance = int((~OUTSIDE).sum())
        audit.update(stance_cells=stance, queried_cells=len(strip)+stance, options58=[])
        for need in options:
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
        if back is None:
            self.segment = self.approved = None
            audit["coverage_query63"] = True
            extra = getattr(s, "rear_floor85", None) if (r.get("mission78") or {}).get("kind") == "station" else None
            # HOME permits only a bounded correction. Use the same short
            # braking profile for both live and reprojected ground.
            short_probe = getattr(s, "short_probe85", False)
            covered = self.coverage(s.history63, audit, short_probe=short_probe)
            if extra:
                info = extra() if callable(extra) else dict(extra)
                pts = info.pop("measured", None)
                audit["atlas85"] = info
                # A shorter online option must not hide a fully measured
                # strip. A failed handoff cannot grant any extra distance.
                probe_limit = REVERSE_SHORT_PROBE if short_probe else REVERSE_PROBE
                if ((not covered or audit["required_m"] < probe_limit)
                        and info.get("supported") is True and info.get("known") == len(PROBE85)
                        and info.get("epoch") == m["epoch"] and info.get("stamp")
                        and info["stamp"] == r.get("stamp_ns") == r["path"]["scan_ns"]
                        and np.shape(pts) == (len(PROBE85), 2)):
                    combined = dict(rear=pts[:OUTSIDE.sum()], rear_brake63=pts[OUTSIDE.sum():])
                    trial = {}
                    if self.coverage(combined, trial, short_probe=short_probe) and (
                            not covered or trial["required_m"] > audit["required_m"]):
                        audit.update(trial, floor_source85="ATLAS_RECENT")
                        covered = True
            if not covered:
                return reject(audit["reason"])
            audit.update(coverage_seq63=r["seq"], locked63=False)
            need = audit["required_m"]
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
            need = reverse_reach(back[2] - max(0., dist), audit["required_m"])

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
        for source, xy in layers:
            hit = (xy[:, 0] >= -0.75) & (xy[:, 0] <= -0.35) & (abs(xy[:, 1]) <= 0.29)
            if (source=="ATLAS" and hit.any() and (r.get("mission78") or {}).get("kind")=="station"
                    and audit["required_m"] < REVERSE_PROBE):
                # The short leg has a shorter speed-limited stopping strip.
                # Keep the entire proved strip for the leg, including the
                # outer ground cell and any rotated atlas square touching it.
                # Live/rolling vetoes and the independent sweep stay intact.
                tail=(tail_extent58(audit["required_m"])+.5)*D
                edge=tail+D/np.sqrt(2)
                beyond=hit & (-xy[:,0]>edge+1.e-9)
                audit.update(atlas_tail_m85=round(tail,4),atlas_outside85=int(beyond.sum()))
                hit &= ~beyond
            if hit.any():
                audit.update(blocked_by=source, hit_xy=xy[hit][0].round(4).tolist())
                return reject("MAP_OCCUPIED")
        if (
            direct.get("raw_ok58") is not True
            or direct.get("stamp58") != r["path"]["scan_ns"]
        ):
            return reject(
                "SCAN_UNVERIFIED" if "raw_ok58" not in direct else "REAR_RETURN"
            )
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
        s.trail_limit58 = min(REVERSE_DISTANCE, round(audit["required_m"] - 0.02, 6),
                              getattr(s, "reverse_limit85", REVERSE_DISTANCE))
        audit["limit_m"] = s.trail_limit58
        if back is None:
            owner = getattr(s, "retreat_owner63", r.get("target_id"))
            binding = (r["task"], owner, m["epoch"], r["seq"])
            self.segment = (binding, {k: audit[k] for k in (
                "coverage_seq63", "required_m", "isolated58", "gap_m",
                "covered", "checked_cells", "stance_cells", "floor_source85", "atlas85") if k in audit})
        return True
