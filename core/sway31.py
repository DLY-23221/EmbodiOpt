"""Short-window SDK evidence for brake trials and station direction changes."""

import numpy as np
from limits6 import check_state, number


def short_motion(states):
    # Last three packets, ending at the actual state used in this sweep. No future samples.
    from support24 import relative

    if len(states) < 3:
        return None
    tail = list(states)[-5:]
    rows = tail[-3:]
    try:
        if any(check_state(s, s["t"]) != "OK" for s in rows):
            return None
        dt = np.diff([s["t"] for s in rows])
        src = np.diff([s["source_ns"] for s in rows]) * 1.0e-9
        if not all(np.all((t > 0) & (t <= 0.10)) for t in (dt, src)):
            return None
        poses = np.asarray([[*s["position"][:2], s["heading"]] for s in rows], float)
        vel = np.asarray([s["velocity"][:2] for s in rows], float)
        if (
            poses.shape != (3, 3)
            or vel.shape != (3, 2)
            or not np.isfinite(poses).all()
            or not np.isfinite(vel).all()
        ):
            return None
        # Express both displacements in the current body frame.
        net = -relative(poses[0], poses[-1]) / dt.sum()
        result = dict(t=rows[-1]["t"], window_s=float(dt.sum()), net=net.tolist(), velocity=vel.tolist())
        # Only contiguous 20 Hz packets on both clocks can support a direction vote.
        if vel[-1, 0] < -.04 and all(np.all((t >= .03) & (t <= .07)) for t in (dt, src)):
            last = -relative(poses[1], poses[-1])[0]
            result["steps_x_m"] = [float(net[0] * dt.sum() - last), float(last)]
            if len(tail)==5:
                from motion47 import forward_steps
                evidence=forward_steps(tail)
                if evidence and .18<=evidence["seconds"]<=.22:
                    result["forward200"]=evidence
        return result
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def forward_vote(diag, current, applied):
    """Is the last negative velocity isolated during established forward travel?"""
    q = diag.get("short31")
    if (not diag.get("registered") or not q or not number(applied)
            or not -applied < current[0] < -.04
            or not number(q.get("t")) or q["t"] != diag.get("state_t")):
        return False
    dt = q.get("window_s")
    steps = np.asarray(q.get("steps_x_m", []), float)
    vel = np.asarray(q.get("velocity", []), float)
    net = np.asarray(q.get("net", []), float)
    if (not number(dt) or not .06 <= dt <= .14 or steps.shape != (2,)
            or vel.shape != (3, 2) or net.shape != (3,)
            or not np.array_equal(vel[-1], current[:2])):
        return False
    # Two reversed velocities, a stall or an actual backwards step still brake.
    if not (np.all(steps>0) and abs(steps.sum()-net[0]*dt)<1e-6
            and abs(net[1])<=.04 and abs(net[2])<=.12 and np.all(vel[:2,0]>.04)):
        return False
    if (np.all(steps>.005)
            and np.all(np.linalg.norm((vel[:2]-net[:2])*dt,axis=1)<=.018)):
        return True
    # A short step alone is inconclusive. Require sustained travel in both
    # halves of the longer interval and a single isolated velocity outlier.
    wide=q.get("forward200")
    return bool(wide and wide["speeds"][-3:]==vel[:,0].tolist()
                and min(wide["speeds"][:-1])>.04
                and min(sum(wide["steps_m"][:2]),sum(wide["steps_m"][2:]))>.010
                and max(wide["errors_m"])<=.018 and wide["error_m"]<=.025)


def review(env, cfg, command, brake_test, missing, info):
    from path6 import MID

    short = env.diag.get("short31")
    if (
        not short
        or brake_test not in (0.12, 0.20)
        or command[2] != 0
        or not missing
        or missing.get("largest_missing_edge_x_m", 1) > 0
        or short["t"] != env.diag.get("state_t")
        or np.linalg.norm(info["offset"][:2]) > cfg.clearance
    ):
        return None
    region = np.s_[MID - 12 : MID + 13, MID - 10 : MID + 11]
    if env.weak[region].any() or env.down[region].any():
        return None
    u, v, _ = env.twist
    sx, sy, sw = short["net"]
    x, y, _ = info["net"]
    prev = np.asarray(short["velocity"])
    if (
        not np.isfinite([sx, sy, sw]).all()
        or not np.array_equal(prev[-1], [u, v])
        or not -0.015 <= sx <= 0.20
        or abs(sy) > 0.04
        or abs(sw) > 0.12
    ):
        return None
    # Both position histories must contradict the offending velocity component.
    # A repeated spike, static/zero odometry, or motion in the same direction fails.
    if u < -0.04 and (x <= 0 or sx <= 0 or (prev[:-1, 0] < -0.04).any()):
        return None
    if abs(v) > 0.12 and (y * v >= 0 or sy * v >= 0 or (abs(prev[:-1, 1]) > 0.12).any()):
        return None
    return short["net"]
