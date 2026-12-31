"""Swept rectangular body versus occupied squares in their own grid axes."""
import ctypes
import math
from pathlib import Path

import numpy as np

from as2_agent import ROOT
from as2_agent.navigation.grid50 import B, D, L
from as2_agent.navigation.tune63 import NARROW_WIDTH

EPS = 1.e-9


def _load_sweep():
    library = ROOT / "build/swept_cells.so"
    try:
        if library.stat().st_mtime_ns <= Path(__file__).with_name("swept_cells.cpp").stat().st_mtime_ns:
            return None
        kernel = ctypes.CDLL(str(library)).swept_cells
    except (OSError, AttributeError):
        return None
    array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS","ALIGNED"))
    kernel.argtypes = [array, ctypes.c_size_t, array, ctypes.c_size_t,
                       ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
    kernel.restype = ctypes.c_double
    return kernel


swept_cells = _load_sweep()


def separation(u, v, yaw, length=L, half=B, cell=D):
    """SAT gaps for a box and squares at body-axis offsets (u,v).

    yaw is the box heading relative to the cell grid. For a straight
    translation the union is a single longer box, with no sampling error.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    ac, sn = abs(c), abs(s)
    projection = .5*cell*(ac+sn)
    body = np.maximum(abs(u)-length, abs(v)-half) - projection
    grid = np.maximum(abs(c*u-s*v)-length*ac-half*sn,
                      abs(s*u+c*v)-length*sn-half*ac) - .5*cell
    return np.maximum(body,grid) - EPS


class Footprint:
    """Four separating axes per pose. The path and cell centres share axes."""

    def __init__(self, poses, pad=0., *, cell_size=D):
        self.xy = poses[:, :2]
        yaw = poses[:, 2, None]
        self.c, self.s = np.cos(yaw), np.sin(yaw)
        self.ac, self.ass = abs(self.c), abs(self.s)
        self.radius = .5 * cell_size
        self.cell = self.radius * (self.ac + self.ass)
        self.minimum = pad
        # Cover the half-segments on BOTH sides of each sample. For a straight
        # translation only the displacement projected onto each axis matters.
        # For a turn bound the corner travel by centre arc + radius * angle.
        dx, dy = np.diff(self.xy, axis=0).T
        da = abs(np.diff(poses[:, 2]))
        if (da > np.pi).any():
            da = abs((da + np.pi) % (2*np.pi) - np.pi)
        self.angle = da * .5
        self.turning = bool(da.any())
        self.straight = None
        if self.turning:
            self.travel = .5 * np.hypot(dx,dy) / np.sinc(da / (2*np.pi))
            # A turn elsewhere on a route must not enlarge the lateral
            # margin on a straight approach. Bound each interval separately.
            straight = da == 0.
            if not straight.any():
                return
            self.travel[straight] = 0.
            dx, dy = dx * straight, dy * straight
        c, s = self.c[:-1,0], self.s[:-1,0]
        self.straight = tuple(self._adjacent(.5 * abs(x)) for x in
                              (c*dx+s*dy, c*dy-s*dx, dx, dy))

    def _adjacent(self, step):
        margin = np.full(len(self.xy), self.minimum, float)
        np.maximum(margin[:-1], step, out=margin[:-1])
        np.maximum(margin[1:], step, out=margin[1:])
        return margin[:,None] + EPS

    def margins(self, half):
        if not self.turning:
            return self.straight
        margin = self._adjacent(self.travel + math.hypot(L,half)*self.angle)
        if self.straight is not None:
            return tuple(np.maximum(margin, axis) for axis in self.straight)
        return (margin,)*4

    def near(self, points, half, margins):
        reach = math.hypot(L,half) + self.radius + max(margins[2].max(), margins[3].max())
        bound = np.max(abs(self.xy), axis=0) + reach
        return points[(abs(points[:,0]) <= bound[0]) & (abs(points[:,1]) <= bound[1])]

    def contacts(self, points, half, margins):
        """One boolean per square. Contact at equality counts as occupied."""
        du, dv, dx, dy = margins
        x = points[:,0] - self.xy[:,0,None]
        y = points[:,1] - self.xy[:,1,None]
        return ((abs(self.c*x + self.s*y) <= L + self.cell + du)
                & (abs(self.c*y - self.s*x) <= half + self.cell + dv)
                & (abs(x) <= L*self.ac + half*self.ass + self.radius + dx)
                & (abs(y) <= L*self.ass + half*self.ac + self.radius + dy)).any(axis=0)

    def _sweep(self, points, half, margins, *, width):
        # Preserve NumPy's dtype and rounding on non-double inputs. Empty and
        # tiny sets do not benefit from packing the per-pose coefficients.
        if (swept_cells is None or len(points) < 16 or self.xy.dtype != np.float64
                or points.dtype != np.float64 or points.shape != (len(points), 2)):
            return None
        poses = np.column_stack((self.xy, self.c, self.s, self.cell, *margins))
        if poses.shape != (len(self.xy), 9):
            return None
        cells = np.require(points, requirements=("C", "A"))
        return swept_cells(poses, len(poses), cells, len(cells), L, self.radius, half, width)

    def blocked(self, points, half=B):
        margins = self.margins(half)
        nearby = self.near(points, half, margins)
        hit = self._sweep(nearby, half, margins, width=False)
        if hit is not None:
            return bool(hit)
        return any(self.contacts(nearby[i:i+128], half, margins).any()
                   for i in range(0, len(nearby), 128))

    def width(self, points):
        """Solve all four inequalities for the limiting centred half-width.

        Use the upper radius in each width interval. If a larger hypothetical
        body doesn't fit, retest at each execution width with its own padding.
        """
        cap = .5
        points = self.near(points, cap, self.margins(cap))
        if not len(points):
            return 1.
        for half, lower in ((cap,B), (B,NARROW_WIDTH/2), (NARROW_WIDTH/2,0.)):
            margins = self.margins(half)
            limit = self._sweep(points, half, margins, width=True)
            if limit is not None:
                if limit >= lower or not self.turning:
                    break
                continue
            du, dv, dx, dy = margins
            limit = half
            for i in range(0, len(points), 128):
                x = points[i:i+128,0] - self.xy[:,0,None]
                y = points[i:i+128,1] - self.xy[:,1,None]
                longitudinal = abs(self.c*x+self.s*y) <= L+self.cell+du
                lateral = abs(self.c*y-self.s*x)-self.cell-dv
                # A parallel grid axis either separates for every width or
                # imposes no extra restriction. EPS already includes contact.
                gx = (abs(x)-L*self.ac-self.radius-dx) / np.maximum(self.ass,1.e-15)
                gy = (abs(y)-L*self.ass-self.radius-dy) / np.maximum(self.ac,1.e-15)
                required = np.maximum(lateral, np.maximum(gx,gy))
                limit = min(limit, float(np.min(required, where=longitudinal, initial=half)))
            if limit >= lower or not self.turning:
                break
        return max(0., math.floor(2*limit*10000)/10000)
