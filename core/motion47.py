"""Measured short forward motion shared by the map and SDK process (stdlib only)."""

import math

from limits6 import check_state, number


def forward_steps(rows):
    """Integrate each SDK interval in the first body frame using device time.

    This measures progress only. The map, direction vote and command verifier
    each have different requirements on the measured velocity samples.
    """
    if len(rows)<2:
        return None
    origin = [*rows[0].get("position", [])[:2], rows[0].get("heading")]
    if len(origin)!=3 or not all(map(number,origin)):
        return None
    c, s = math.cos(origin[2]), math.sin(origin[2])
    previous = None
    ex = ey = 0.
    errors, steps, speeds = [], [], []
    for f in rows:
        xy, vel = f.get("position", [])[:2], f.get("velocity", [])[:2]
        if (len(xy) != 2 or len(vel) != 2 or not all(map(number, (*xy, *vel)))
                or type(f.get("source_ns")) is not int or f["source_ns"] <= 0
                or check_state(f, f.get("t")) != "OK"
                or abs(math.hypot(*vel) - f["speed"]) > .001):
            return None
        yaw = math.remainder(f["heading"] - origin[2], math.tau)
        if abs(yaw) > .03:
            return None
        dx, dy = xy[0] - origin[0], xy[1] - origin[1]
        x, y = c * dx + s * dy, c * dy - s * dx
        vx = math.cos(yaw) * vel[0] - math.sin(yaw) * vel[1]
        vy = math.sin(yaw) * vel[0] + math.cos(yaw) * vel[1]
        speeds.append(vel[0])
        if previous is not None:
            last, px, py, u, v = previous
            dt = (f["source_ns"] - last["source_ns"]) * 1e-9
            if not (.03 <= dt <= .07 and .03 <= f["t"] - last["t"] <= .07):
                return None
            # Integrate both components in the original body frame, checking
            # every step as well as the total so opposite jumps cannot cancel.
            rx = x - px - (vx + u) * .5 * dt
            ry = y - py - (vy + v) * .5 * dt
            ex += rx
            ey += ry
            if x <= px or abs(y) > .01:
                return None
            errors.append(math.hypot(rx, ry))
            steps.append(x-px)
        previous = f, x, y, vx, vy
    seconds = (rows[-1]["source_ns"] - rows[0]["source_ns"]) * 1e-9
    if abs(seconds - (rows[-1]["t"] - rows[0]["t"])) > .02:
        return None
    return dict(seconds=seconds, forward_m=x, lateral_m=y, error_m=math.hypot(ex,ey),
                first_dt=(rows[1]["source_ns"]-rows[0]["source_ns"])*1.e-9,
                samples=len(rows), steps_m=steps, errors_m=errors, speeds=speeds)


def measured_segment(states, start_t, origin, end_t, end, speed_limit):
    """Require exact feedback endpoints, including timestamps and heading."""
    if not number(start_t) or not number(end_t) or not 0 < end_t - start_t <= .165:
        return None
    rows = [f for f in states if f["t"] >= start_t]
    if (len(rows) < 2 or rows[0]["t"] != start_t or rows[-1]["t"] != end_t
            or not all(number(x) for x in (*origin, *end))):
        return None
    for row, pose in ((rows[0], origin), (rows[-1], end)):
        if (*row.get("position", [])[:2], row.get("heading")) != tuple(pose):
            return None
    q = forward_steps(rows)
    if (not q or q["seconds"] > .165
            or math.hypot(q["forward_m"], q["lateral_m"]) > speed_limit * q["seconds"]):
        return None
    return q


def forward_interval(states, start_t, origin, end_t, end, speed_limit):
    """Extra travel on an existing command still requires every speed to agree."""
    q = measured_segment(states,start_t,origin,end_t,end,speed_limit)
    if not q or min(q["speeds"]) <= 0 or max(q["errors_m"]) > .01 or q["error_m"] > .01:
        return None
    return {k:q[k] for k in ("seconds","forward_m","lateral_m","error_m")}
