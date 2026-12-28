"""Fixed-heading connections from a measured station start to ordinary A* cells."""
import math
from dataclasses import dataclass

import numpy as np

from as2_agent.navigation.grid50 import B, L, rot, wrap
from as2_agent.navigation.footprint50 import separation
from place47 import CELL
from as2_agent.navigation.tune63 import REVERSE_DISTANCE, REVERSE_PROBE, SIDE_DISTANCE, SIDE_PROBE, STATION_ADVANCE_M


# Only translations with an existing measured local manoeuvre can be proposed.
# A connector can predict several steps. The controller runs one, then replans.
MOVES = {
    "FORWARD": ((1, 0), STATION_ADVANCE_M, 0.),
    "BACKUP": ((-1, 0), REVERSE_DISTANCE, REVERSE_PROBE - REVERSE_DISTANCE),
    "LEFT": ((0, 1), SIDE_DISTANCE, SIDE_PROBE - SIDE_DISTANCE),
    "RIGHT": ((0, -1), SIDE_DISTANCE, SIDE_PROBE - SIDE_DISTANCE),
}


@dataclass
class Departure:
    origin: np.ndarray
    mode: str
    steps: int

    def points(self):
        axis, step, _ = MOVES[self.mode]
        delta = rot(self.origin[2]) @ axis * step
        return [self.origin[:2] + i * delta for i in range(self.steps + 1)]

    def aligned(self, pose):
        axis, step, _ = MOVES[self.mode]
        delta = (pose[:2] - self.origin[:2]) @ rot(self.origin[2])
        return (abs(wrap(pose[2] - self.origin[2])) <= .025
                and abs(delta @ [-axis[1], axis[0]]) <= .025
                and -.015 <= delta @ axis <= step + .025)

    def receding(self, fixed):
        """Only original atlas cells on the departing side. Never applied to live hits."""
        axis = MOVES[self.mode][0]
        body = (fixed - self.origin[:2]) @ rot(self.origin[2])
        overlap = separation(*body.T, self.origin[2], cell=CELL) <= 0.
        return overlap & (body @ axis < -CELL/math.sqrt(2))


def _window(grid, lo, pose, cell, *, occupied=None):
    """Nearby blocked/unknown squares. Atlas samples use cell centres, fine map uses corners."""
    fine = occupied is None
    offset = .5 if fine else 0.
    radius = math.ceil(1.35 / cell)  # body + three 20 cm steps + braking and cell covers
    centre = np.floor(pose[:2]/cell + .5 - offset).astype(int) - lo
    ij = np.mgrid[-radius:radius+1, -radius:radius+1].reshape(2,-1).T + centre
    inside = ((ij >= 0) & (ij < grid.shape)).all(1)
    idx = tuple(ij[inside].T)
    blocked = ~inside
    solid = np.zeros(len(ij), bool)
    if fine:
        blocked[inside] = grid[idx] != 0
        solid[inside] = grid[idx] == 100
    else:
        blocked[inside] = grid[idx] == 0
        solid[inside] = occupied[idx] != 0
    xy = (ij[blocked] + lo + offset)*cell
    points = (xy - pose[:2]) @ rot(pose[2])
    pad = .5 * cell * (abs(math.cos(pose[2])) + abs(math.sin(pose[2])))
    return points, solid[blocked], pad, cell


def _side_escape(hits,axis,yaw,size):
    """No new intersection, even in the original axes of a rotated atlas."""
    # Each SAT gap is the max of two affine functions. A non-negative
    # slope on an active axis proves the separation can never decrease.
    c,s=math.cos(yaw),math.sin(yaw)
    u,v=hits.T
    sign=axis[1]
    pad=.5*size*(abs(c)+abs(s))
    x,y=c*u-s*v,s*u+c*v
    gaps=np.column_stack((abs(u)-L-pad,abs(v)-B-pad,
                          abs(x)-L*abs(c)-B*abs(s)-size/2,
                          abs(y)-L*abs(s)-B*abs(c)-size/2))
    slopes=np.column_stack((np.zeros(len(hits)),-sign*np.sign(v),
                            sign*s*np.sign(x),-sign*c*np.sign(y)))
    return ((gaps==gaps.max(axis=1,keepdims=True)) & (slopes>=0)).any(axis=1).all()


def connections(snap, pose, safe, crossing, fine_grid, excluded=()):
    """Return measured source edges, or None for a normal start. Never snap the start."""
    pose = np.asarray(pose, float)
    source = snap.index(pose)
    floor = snap.navigation_floor(crossing)
    if not floor[source]:
        return {}
    clouds = [_window(floor, snap.lo, pose, CELL, occupied=snap.walls | snap.occupied)]
    if fine_grid is not None:
        from as2_agent.mapping.navigation99 import CELL as fine_cell
        clouds.append(_window(*fine_grid, pose, fine_cell))
    if safe[source] and not any(
            (separation(*p[solid].T, pose[2], cell=size) <= 0.).any()
            for p, solid, _, size in clouds):
        return None

    roots = {}
    for mode, (axis, step, reserve) in MOVES.items():
        if mode in excluded:
            continue
        # The union of rectangles in an axis translation is one rectangle.
        # Only existing occupied cells wholly behind the centre along this
        # motion can recede. Unknown cells and semantic boundaries never can.
        for count in range(1, 4):
            move = np.asarray(axis) * (count * step + reserve)
            end = np.asarray(axis) * (count * step)
            clear = True
            for points, solid, pad, size in clouds:
                swept = separation(*(points-move/2).T, pose[2],
                                   L+abs(move[0])/2, B+abs(move[1])/2, size) <= 0.
                hits = points[swept]
                if (not solid[swept].all() or (hits @ axis >= -pad).any()
                        or (axis[1] and (hits @ axis >= -.18).any()
                            and not _side_escape(hits,axis,pose[2],size))
                        or (separation(*(hits-end).T, pose[2], cell=size) <= 0.).any()):
                    clear = False
                    break
            if not clear:
                continue
            leg = Departure(pose.copy(), mode, count)
            cell = snap.index(leg.points()[-1])
            if safe[cell]:
                roots[cell] = leg
                break
    return roots
