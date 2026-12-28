"""Local, odometry-aligned floor. No persisted cell can authorize motion."""

import math
import time
from dataclasses import dataclass
import numpy as np
from path6 import CELL, MID, N, field
from terrain37 import MAX_AGE_S, MAX_TRAVEL_M, LOCAL, R

SIZE = 200
CENTER = SIZE // 2
MAX_GAP = 0.35
POSITION_ERROR_M = .025


def measured_progress(states, start_t, base, end_t, pose, twist):
    """Validate map continuity after a bad endpoint. Never authorize a command."""
    from motion47 import measured_segment
    if tuple(states[-1].get("velocity",[])[:2]) != tuple(twist[:2]):
        return None
    q = measured_segment(states,start_t,base.tolist(),end_t,pose.tolist(),.60)
    if not q:
        return None
    speeds, errors = q["speeds"], q["errors_m"]
    if min(speeds)>0 and max(errors)<=.01 and q["error_m"]<=.01:
        return q
    # Only the initial velocity may be reversed. All positions must advance,
    # with at least two consecutive forward speeds after that sample. Check
    # the size of the first displacement independently of the bad velocity.
    if (len(speeds)<3 or not -.60 < speeds[0] < -.04 or min(speeds[1:])<=.04
            or max(errors[1:])>.01 or q["error_m"]>POSITION_ERROR_M):
        return None
    if q["steps_m"][0]>.60*q["first_dt"]+.01:
        return None
    q["initial_reverse"]=True
    return q


def reverse_spike74(previous, diag, base, pose, twist):
    """A single reversed velocity at the shared end of two forward windows.

    SDK state intervals need not equal scan intervals. Use only past samples
    and check both direction and displacement in the current body frame.
    """
    current = diag.get("short31")
    if not previous or not current or not diag.get("registered"):
        return False
    dt = current["t"]-previous["t"]
    if (current["t"] != diag.get("state_t") or not .06 <= dt <= .165
            or not .06 <= previous["window_s"] <= .15
            or not .06 <= current["window_s"] <= .15):
        return False
    before, now = (np.asarray(q["velocity"],float) for q in (previous,current))
    if before.shape!=(3,2) or now.shape!=(3,2) or not np.isfinite([before,now]).all():
        return False
    # The current 3-state window either starts on the suspect sample or
    # starts one SDK tick later. Reject a second reversal or a time hole.
    gap = dt-current["window_s"]
    if abs(gap)<=.001:
        if not np.allclose(now[0],before[-1],atol=1.e-5):
            return False
    elif not (.03<=gap<=.07 and now[0,0]>0):
        return False
    if (before[-1,0]>=0 or min(before[0,0],before[1,0],now[1,0],now[2,0])<=0
            or min(previous["net"][0],current["net"][0])<=0
            or not np.allclose(now[-1],twist[:2],atol=1.e-5)):
        return False
    def axes(a):
        c,s = math.cos(a),math.sin(a)
        return np.array([[c,-s],[s,c]])
    delta = (pose[:2]-base[:2]) @ axes(pose[2])
    estimates = np.vstack((before[:2] @ axes(base[2]).T @ axes(pose[2]),
                           now[-1],current["net"][:2]))
    return bool(delta[0]>0 and np.max(np.linalg.norm(delta-dt*estimates,axis=1))<=.022
                and np.linalg.norm(delta-dt*estimates.mean(axis=0))<=.018)


def motion_vote63(diag, previous_t, base, pose, twist):
    """Recover one bad velocity endpoint only with the matching three SDK states."""
    q = diag.get("short31")
    if not q or previous_t is None or diag.get("state_t") != q.get("t"):
        return False
    dt = q["window_s"]
    if not .06 <= dt <= .15 or abs(q["t"] - previous_t - dt) > .001:
        return False
    velocities = np.asarray(q["velocity"], float)
    if velocities.shape != (3, 2) or not np.isfinite(velocities).all():
        return False
    if not np.allclose(velocities[-1], twist[:2], atol=1e-5):
        return False
    c, s = math.cos(pose[2]), math.sin(pose[2])
    delta = (pose[:2] - base[:2]) @ np.array([[c, -s], [s, c]])
    net = np.asarray(q["net"][:2], float)
    if not np.isfinite(net).all() or np.linalg.norm(delta - dt * net) > .002:
        return False
    errors = np.linalg.norm(dt * velocities - delta, axis=1)
    return bool(np.count_nonzero(errors <= .018) >= 2)


@dataclass(frozen=True)
class Snapshot:
    dist: object
    t: float

    def distances(self, rot, shift, t):
        return self.dist if t == self.t else None


class Rolling:
    def __init__(self, *, pose_only=False):
        self.pose_only = pose_only
        self.times = np.full((2, 0, 0) if pose_only else (2, SIZE, SIZE), -np.inf)
        self.at = np.full_like(self.times, -np.inf)
        self.epoch = 0
        self.clear("START")

    def clear(self, why):
        # Keep the cause chain for the archive only. The live grid still
        # starts a fresh epoch on every invalid input.
        if getattr(self, "prev", None) is not None:
            self.gap76 = 1 if why in ("STATE_GAP", "TIME_GAP") else 0
        elif getattr(self, "gap76", 0) and why in ("STATE_GAP", "STATE_CLOCK", "TIME_GAP"):
            self.gap76 += 1
        else:
            self.gap76 = 0
        self.times.fill(-np.inf)
        self.at.fill(-np.inf)
        self.prev = None
        self.state_t = None
        self.window74 = None
        self.origin = None
        self.travel = 0.0
        self.reason = why
        self.epoch += 1

    def update(self, env, pose, t, seq, *, states=()):
        began = time.perf_counter()
        ns = env.diag.get("scan_ns")
        if not (type(ns) is int and ns > 0 and np.isfinite(t) and np.isfinite(pose).all()):
            self.clear("BAD_STAMP")
            return None
        # For a fast straight segment, validate a >55 mm displacement against
        # independent velocity samples in the odometry frame, including direction.
        vel = env.twist[:2]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        v = np.array([c * vel[0] - s * vel[1], s * vel[0] + c * vel[1]])
        bridge = False
        vote = False
        spike = False
        progress = None
        if self.prev:
            old, k, stamp, base, previous_v = self.prev
            dt = t - old
            dn = (ns - stamp) * 1e-9
            step = float(np.linalg.norm(pose[:2] - base[:2]))
            yaw = abs(math.remainder(pose[2] - base[2], math.tau))
            if seq <= k or dt <= 0 or dn <= 0:
                self.clear("CLOCK")
                return None
            corroborated = (
                step <= 0.60 * dt + 0.055
                and np.linalg.norm(pose[:2] - base[:2] - 0.5 * dt * (v + previous_v)) <= POSITION_ERROR_M
            )
            if not (0.04 <= dt <= MAX_GAP and 0.04 <= dn <= MAX_GAP and abs(dt - dn) <= 0.055):
                self.clear("TIME_GAP")
            else:
                if (not corroborated and .055 < step <= .60 * dt + .055
                        and seq == k + 1 and yaw <= .07 and dt <= .165 and dn <= .165):
                    vote = motion_vote63(env.diag, self.state_t, base, pose, env.twist)
                    if self.pose_only and not vote and self.window74:
                        elapsed = env.diag.get("state_t")
                        if elapsed is not None and abs(elapsed-self.state_t-dn)<=.055:
                            spike = reverse_spike74(self.window74,env.diag,base,pose,env.twist)
                            vote = spike
                    # A 10 Hz scan can span three 20 Hz state intervals. When
                    # the scan clock fails to explain the displacement, verify
                    # the whole measured interval before resetting the map.
                    if self.pose_only and not vote and states and env.diag.get("registered"):
                        progress = measured_progress(states, self.state_t, base,
                                                     env.diag.get("state_t"), pose, env.twist)
                if (step > .055 and not (corroborated or vote or progress)) or yaw > .07:
                    self.clear("POSE_JUMP")
                else:
                    bridge = seq != k + 1 or dt > 0.165 or dn > 0.165
                    self.travel += step
        self.state_t = env.diag.get("state_t")
        window = env.diag.get("short31")
        self.window74 = (window if self.pose_only and window and self.state_t is not None
                         and window.get("t")==self.state_t and env.diag.get("registered")
                         and tuple(window["velocity"][-1])==tuple(vel) else None)
        self.prev = (t, seq, ns, pose.copy(), v)
        if self.pose_only:
            # R6.63 writes observations once, in the planner's odometry map.
            env.diag["map47"] = dict(
                epoch=self.epoch, reset=self.reason, gap76=self.gap76 if self.reason else 0, bridge=bool(bridge),
                velocity_vote63=vote, reverse_spike74=spike, distance_m=round(self.travel, 4),
                update_ms=round(1000 * (time.perf_counter() - began), 3),
            )
            self.reason = None
            if progress:
                key = "integral47" if progress.get("initial_reverse") else "forward_interval"
                env.diag["map47"][key] = progress
            return Snapshot(None, t), None, None, t
        center = np.rint(pose[:2] / CELL).astype(np.int64)
        if self.origin is None:
            self.origin = center.copy()
        offset = self.origin - center
        if np.max(abs(offset)) > 32:
            for layer in (self.times, self.at):
                layer[:] = np.roll(layer, tuple(offset), axis=(1, 2))
                for dim, n in enumerate(offset):
                    if n:
                        np.moveaxis(layer, dim + 1, 0)[
                            slice(0, n) if n > 0 else slice(n, None)
                        ] = -np.inf
            self.origin = center.copy()
        c, s = math.cos(pose[2]), math.sin(pose[2])
        rot = np.array([[c, -s], [s, c]])
        shift = pose[:2] / CELL - self.origin + CENTER

        def coords(mask):
            return np.rint((np.argwhere(mask[LOCAL]) - R) @ rot.T + shift).astype(int).T

        hazard = env.occupied | env.down | env.weak
        i, j = coords(env.floor & ~hazard)
        # Vectorized assignment gives one vote per scan even when two cells round together.
        self.times[1, i, j] = self.times[0, i, j]
        self.times[0, i, j] = t
        self.at[1, i, j] = self.at[0, i, j]
        self.at[0, i, j] = self.travel
        if hazard.any():
            u, v = coords(hazard)
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    self.times[:, u + a, v + b] = -np.inf
        # Query only the local neighbourhood, once for every candidate trajectory.
        lo = np.rint(shift).astype(int) - 20
        roi = np.s_[lo[0] : lo[0] + 41, lo[1] : lo[1] + 41]
        seen = (self.times[1][roi] >= t - MAX_AGE_S) & (self.at[1][roi] >= self.travel - MAX_TRAVEL_M)
        xy = np.rint((np.argwhere(seen) + lo - shift) @ rot).astype(int)
        flank = xy[(abs(xy[:, 0]) <= 8) & (abs(xy[:, 1]) >= 5) & (abs(xy[:, 1]) <= 8)]
        # Export two additional rows for R6.63 braking without changing
        # the legacy rear distance field or the grid used for walking.
        brake = xy[(xy[:, 0] >= -15) & (xy[:, 0] < -13) & (abs(xy[:, 1]) <= 6)]
        ok = (xy[:, 0] >= -13) & (xy[:, 0] <= 0) & (abs(xy[:, 1]) <= 10)
        grid = np.zeros((N, N), bool)
        grid[tuple((xy[ok] + MID).T)] = True
        grid &= ~hazard
        dist = field(grid) if grid.any() else None
        if dist is not None:
            dist.flags.writeable = False
        env.diag["map47"] = dict(
            epoch=self.epoch,
            reset=self.reason,
            gap76=self.gap76 if self.reason else 0,
            bridge=bool(bridge),
            velocity_vote63=vote,
            distance_m=round(self.travel, 4),
            rear_cells=int(grid.sum()),
            side63=flank[~hazard[tuple((flank + MID).T)]].tolist(),
            rear=(np.argwhere(grid) - MID).tolist(),
            rear_brake63=brake[~hazard[tuple((brake + MID).T)]].tolist(),
            update_ms=round(1000 * (time.perf_counter() - began), 3),
        )
        self.reason = None
        return Snapshot(dist, t), None, None, t
