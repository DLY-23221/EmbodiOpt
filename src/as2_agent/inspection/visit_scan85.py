"""Bind autonomous commands to the registered, confirmed LiDAR map."""
from copy import copy

import numpy as np

from as2_agent.navigation.grid50 import inside, rot
from path6 import CELL, MID, N
from as2_agent.navigation.tune63 import BYPASS_PROBE


class VisitScan:
    complete = False

    def bind(self, r, g, scene):
        self.complete = False
        occupied = getattr(g, "occupied", None)
        stamp = g.diag.get("scan_ns")
        if (not g.diag.get("registered") or not stamp or stamp != r["stamp_ns"]
                or not isinstance(occupied, np.ndarray) or occupied.shape != (N, N)
                or occupied.dtype != np.bool_):
            return None

        # Use the planner's confirmed scene, including its precise boundaries.
        # Only recovery with a verified rear trail can authorize reversing.
        bound = copy(scene)
        # Normally Scene.bind_scan already supplied this exact array. If a
        # derived scene lacks current hits, fill just those in the disposable
        # local layer. Keep the original body cells for global route ranking.
        bound.confirmed85 = occupied
        existing = getattr(scene, "occupied63", None)
        if existing is not occupied:
            missing = occupied if existing is None else occupied & ~existing
            if missing.any():
                xy = (np.argwhere(missing) - MID) * CELL
                ij = scene.cells(xy @ rot(scene.yaw).T)
                cells = tuple(ij[inside(ij)].T)
                bound.occ = scene.occ.copy()
                bound.occ[cells] = True
                bound.known = scene.known & ~bound.occ
                bound.refresh70()
                # Rebuilding the distance field must not erase existing
                # clearance penalties outside the newly blocked cells.
                np.maximum(bound.cost, scene.cost, out=bound.cost)
                if existing is not None:
                    bound.occupied63 = existing | occupied
                if hasattr(scene, "floor63"):
                    bound.floor63 = scene.floor63 & ~occupied
        bound.rear = False
        bound.reverse_hold63 = True
        self.key = r["task"], r["seq"], stamp
        self.scan = dict(stamp=stamp, policy="CONFIRMED_ONLY",
                         confirmed_cells=int(np.count_nonzero(occupied)))
        r["mission78"]["lidar85"] = self.scan
        self.complete = True
        return bound

    def clearance(self, r, diag, cmd, mode, distance=None, *, reach=BYPASS_PROBE, standoff=None):
        # The planner and Follow sweep the actual command on the bound
        # map, including changes to speed, curvature and braking distance.
        if not self.complete or self.key != (r["task"], r["seq"], r["stamp_ns"]):
            diag["phase"] = "LIDAR_UNAVAILABLE"
            return False
        diag["mission80"] = dict(mode=mode, seq=r["seq"], task=r["task"], stamp=r["stamp_ns"],
                                 range_m=distance, standoff=standoff, lidar85=self.scan.copy())
        return True
