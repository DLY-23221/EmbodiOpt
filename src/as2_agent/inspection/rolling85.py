"""Grid guidance from the measured pose to the fixed visit destination.

Cache connectivity and a static cost lower bound, never a previous polyline.
The SE(2) planner still checks each actual motion.
"""
import math

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from as2_agent.navigation.grid50 import D, M, L, rot
from as2_agent.navigation.footprint50 import separation
from as2_agent.navigation.tune63 import NARROW_WIDTH
from path6 import MID, CELL as SCAN_CELL
from as2_agent.inspection.semantic85 import CELL, CLEARANCE, PREFERRED, clearance_cost
from as2_agent.inspection.route_search import load

grid_search = load()


def obstacle_layers(scene, pose):
    """Rolling grid and current command verifier have different origins and axes."""
    # The outer ring bounds local searches. It is not an observed wall.
    ij = np.argwhere(scene.occ[1:-1, 1:-1]) + 1 - M
    angle = pose[2] - scene.yaw
    yield (ij*D + scene.offset) @ rot(angle).T + pose[:2], angle
    # Keep live body-frame measurements separate from atlas cells that
    # publish_ground may have copied into the local collision mask.
    scan = getattr(scene, "confirmed85", getattr(scene, "occupied63", None))
    if scan is not None:
        body = (np.argwhere(scan) - MID) * SCAN_CELL
        yield body @ rot(pose[2]).T + pose[:2], pose[2]


def obstacle_points(scene, pose):
    return np.vstack([points for points,_ in obstacle_layers(scene,pose)])


class StationApproach:
    """Optional final bend on open floor, in map coordinates. Never an arrival."""
    BEHIND_M = .95
    OFFSET_M = np.array([0., .40, -.40, .75, -.75, 1., -1.])
    OPEN_M = .55

    def __init__(self):
        self.via = None
        self.finished = False

    def finish(self):
        self.via = None
        self.finished = True

    def guide(self, path, start, goal, heading, room):
        # Only improve a direct approach from the wrong side of the arrow.
        # The normal solver owns confined aisles and every actual command.
        if self.finished:
            return None
        frame = rot(heading)
        rel = (start - goal) @ frame
        distance = np.linalg.norm(rel)
        if self.via is None:
            if not (1.1 <= distance <= 2.70 and rel[0] > 0):
                return None
            # Leave space for the body to swing at the bend. A lateral
            # offset prevents passing through the arrival disc on the way.
            bends = goal - self.BEHIND_M * frame[:, 0] + self.OFFSET_M[:, None] * frame[:, 1]
            costs = (np.linalg.norm(bends-start, axis=1) + np.hypot(self.BEHIND_M, self.OFFSET_M)
                     + L * np.abs(np.arctan2(self.OFFSET_M, self.BEHIND_M)))
            candidates = bends[np.argsort(costs)]
        else:
            # Once within the bend's hand-off radius, return control to the
            # real goal. Do not chase a waypoint behind the robot.
            if math.dist(start, self.via) <= .36 or rel[0] <= -self.BEHIND_M:
                self.finish()
                return None
            candidates = (self.via,)
        for bend in candidates:
            if self.via is None:
                line = bend - start
                closest = start + line * np.clip((goal-start) @ line / (line @ line), 0., 1.)
                if math.dist(closest, goal) < self.OPEN_M:
                    continue
            # Both chords must still exist in this scan. Check the actual
            # clearance at the bend as well as the static equipment preference.
            if not all(path.clear_chord(a, b, self.OPEN_M, preferred=True, live_room=room)
                       for a, b in ((start, bend), (bend, goal))):
                continue
            self.via = bend
            return bend
        if self.via is not None:
            self.finish()
        return None


class GoalGrid:
    """Eight-connected known floor with indivisible, already checked door edges."""

    def __init__(self, distance, lo, links, equipment=None):
        self.distance, self.lo = distance, lo
        self.equipment = equipment
        self.cells = np.argwhere(distance >= CLEARANCE).astype(np.int32)
        self.ids = np.full(distance.shape, -1, np.int32)
        count = len(self.cells)
        self.ids[tuple(self.cells.T)] = np.arange(count)
        ids = np.pad(self.ids, 1, constant_values=-1)
        x, y = self.cells.T + 1
        a, b = [], []
        for i, j in ((1, 0), (0, 1), (1, 1), (1, -1)):
            other = ids[x+i, y+j]
            ok = (other >= 0) & (ids[x+i, y] >= 0) & (ids[x, y+j] >= 0)
            a.append(np.flatnonzero(ok))
            b.append(other[ok])
        self.bridges = {}
        for start, ends in links.items():
            for end, line in ends.items():
                u, v = self.ids[start], self.ids[end]
                self.bridges[u, v] = np.asarray(line, dtype=np.int32)
                if u < v:
                    a.append([u])
                    b.append([v])
        a, b = np.concatenate(a), np.concatenate(b)
        length = np.linalg.norm(self.cells[a] - self.cells[b], axis=1) * CELL
        self.graph = csr_matrix((np.tile(length, 2), (np.r_[a,b], np.r_[b,a])),
                                shape=(count, count))
        self.length = self.graph.data.copy()
        self.src = np.repeat(np.arange(count, dtype=np.int32), np.diff(self.graph.indptr))
        self.dst = self.graph.indices
        self.diag = np.flatnonzero((self.length > CELL) & (self.length < 1.5*CELL))
        p, q = self.cells[self.src[self.diag]], self.cells[self.dst[self.diag]]
        self.corners = self.ids[p[:,0], q[:,1]], self.ids[q[:,0], p[:,1]]
        self.crossings = [(k, self.bridges[self.src[k], self.dst[k]])
                          for k in np.flatnonzero(self.length >= 1.5*CELL)]
        self.lower = self.lower_goal = None
        self.corner_ids = None
        # Swept doorway edges have their own dynamic cost and collision proof.
        # Leave those graphs with the full solver, including non-grid links.
        if grid_search is not None and not self.bridges and self.dst.dtype == np.int32:
            self.corner_ids = np.column_stack((self.dst, self.dst))
            self.corner_ids[self.diag] = np.column_stack(self.corners)
        self.world = (self.cells + self.lo) * CELL
        radius = float(np.max(self.distance))
        self.halo = math.ceil(radius / CELL) + 1 if math.isfinite(radius) else max(self.ids.shape)

    def prime(self, goal):
        """One reverse search for the static atlas destination, in the route worker."""
        if self.corner_ids is None or grid_search is None:
            return
        cell = self.indices(goal)
        if np.any(cell < 0) or np.any(cell >= self.ids.shape):
            return
        end = self.ids[tuple(cell)]
        if end < 0 or end == self.lower_goal:
            return
        pref = self.distance if self.equipment is None else np.minimum(self.distance,self.equipment)
        weight = 1. + clearance_cost(pref[tuple(self.cells.T)])
        self.graph.data[:] = .5 * self.length * (weight[self.src] + weight[self.dst])
        # Live occupancy, failed approaches and side preference can only
        # increase the cost. A lower bound cannot authorize a motion.
        self.lower = dijkstra(self.graph, indices=end)
        self.lower_goal = end

    def indices(self, xy):
        return np.floor(np.asarray(xy) / CELL + .5).astype(int) - self.lo

    def with_returns(self, base, xy):
        """Exact min(base, distance to hits). Farther cells cannot get cheaper.

        Both clearance and preference are bounded by the static clearance.
        Include that entire radius around every hit, even off the main route.
        """
        hits = self.indices(xy)
        valid = hits[((hits >= 0) & (hits < self.ids.shape)).all(axis=1)]
        if not len(valid):
            return base
        lo = np.maximum(0, valid.min(axis=0) - self.halo)
        hi = np.minimum(self.ids.shape, valid.max(axis=0) + self.halo + 1)
        mask = np.ones(tuple(hi-lo), np.uint8)
        mask[tuple((valid-lo).T)] = 0
        field = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * CELL
        room = base.astype(np.result_type(base, field),copy=True)
        area = room[lo[0]:hi[0],lo[1]:hi[1]]
        np.minimum(area, field, out=area)
        return room

    def clear_link(self, line, layers):
        """Only for an existing, swept atlas bridge. Check both end caps too."""
        a,b = (line[[0,-1]] + self.lo)*CELL
        direction = b-a
        length = np.linalg.norm(direction)
        axis = direction/length
        yaw = math.atan2(axis[1],axis[0])
        side = np.array([-axis[1],axis[0]])
        for hits,angle in layers:
            delta = hits - .5*(a+b)
            u,v = delta @ axis, delta @ side
            if angle is None:
                # Recorded failed approaches have no surviving grid orientation.
                pad = math.sqrt(.5)*D
                if ((abs(u)<=L+.5*length+pad)&(abs(v)<=NARROW_WIDTH/2+pad)).any():
                    return False
            elif (separation(u,v,yaw-angle,L+.5*length,NARROW_WIDTH/2)<=0.).any():
                return False
        return True

    def solve(self, pose, goal, scene, rejected=(), side=0, avoided=()):
        """Minimize length plus clearance cost to the goal through today's free space."""
        endpoints = self.indices([pose[:2], goal])
        if np.any(endpoints < 0) or np.any(endpoints >= self.ids.shape):
            return None
        start, end = self.ids[tuple(endpoints.T)]
        if start < 0 or end < 0 or start == end:
            return None
        layers = list(obstacle_layers(scene,pose))
        if len(avoided):
            # First try a route that leaves the failed approach clear. This
            # query never writes a cell to the live or persistent map.
            layers.append((np.asarray(avoided),None))
        hits = np.vstack([points for points,_ in layers])
        room = self.with_returns(self.distance,hits) if len(hits) else self.distance
        # A recently rejected sweep influences ranking only. Never manufacture
        # a hard obstacle from an old command or a guessed point on the route.
        preference = room if self.equipment is None else np.minimum(room,self.equipment)
        if len(rejected):
            preference = self.with_returns(preference,rejected)
        ray = np.linspace(pose[:2], goal, 1 + math.ceil(2*math.dist(pose[:2],goal)/CELL))
        x, y = self.indices(ray).T
        def ray_min(grid):
            return min(grid[x,y].min(), grid[x[1:],y[:-1]].min(), grid[x[:-1],y[1:]].min())

        if ray_min(preference) >= PREFERRED:
            return np.asarray([pose[:2], goal]), room, None
        cost = 1. + clearance_cost(preference)
        weight = cost[tuple(self.cells.T)]
        if side:
            # Tiny shifts in a symmetric obstacle can flip the winning side
            # every scan. Charge a small steering change on the near run only.
            axis = goal - pose[:2]
            axis /= np.linalg.norm(axis)
            dx, dy = (self.world - pose[:2]).T
            opposite = side * (axis[0]*dy - axis[1]*dx) < -CELL
            weight[opposite & (dx*dx + dy*dy <= 2.7**2)] += .05
        blocked = room[tuple(self.cells.T)] < CLEARANCE
        if blocked[start] or blocked[end]:
            return None
        weight[blocked] = np.inf
        path = None
        if grid_search is not None and self.corner_ids is not None:
            self.prime(goal)
            path = grid_search(self.graph, start, end, self.corner_ids, self.length,
                               self.lower, weight)
        if path is None:
            best, parent = self.full_search(start,end,weight,blocked,cost,layers)
        elif not len(path):
            return None
        else:
            lengths = np.linalg.norm(np.diff(self.cells[path], axis=0), axis=1) * CELL
            weights = weight[path]
            best = np.cumsum((.5 * lengths * (weights[1:] + weights[:-1]))[::-1])[-1]
        if not np.isfinite(best):
            return None
        # Compare the entire chord with the detour, including the tight dock.
        if (ray_min(room) >= CLEARANCE
                and math.dist(pose[:2], goal) * cost[x,y].mean() <= best):
            return np.asarray([pose[:2], goal]), room, None
        xy = self.world[path] if path is not None else self.expand(start,end,parent)
        xy[0], xy[-1] = pose[:2], goal
        return xy, room, cost

    def full_search(self,start,end,weight,blocked,cost,layers):
        """Reference solver, also used for indivisible swept links."""
        edges = self.graph.data
        edges[:] = .5 * self.length * (weight[self.src] + weight[self.dst])
        if blocked.any():
            left, right = self.corners
            edges[self.diag[blocked[left] | blocked[right]]] = np.inf
        for k, line in self.crossings:
            idx = tuple(line.T)
            edges[k] = (np.inf if not self.clear_link(line,layers)
                        else self.length[k] * cost[idx].mean())
        values, parent = dijkstra(self.graph, indices=end, return_predecessors=True)
        return values[start], parent

    def expand(self,start,end,parent):
        cells = [self.cells[start]]
        u = start
        while u != end:
            v = parent[u]
            bridge = self.bridges.get((u, v))
            if bridge is None:
                cells.append(self.cells[v])
            else:
                cells.extend(bridge[1:])
            u = v
        return (np.asarray(cells) + self.lo) * CELL


def shortcut(xy, room, cost, lo, limit):
    """Shorten the selected run only if the shortcut keeps its clearance cost."""
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    n = min(len(xy), int(np.searchsorted(arc, limit, side="right")) + 1)
    prefix = xy[:n]
    cells = np.floor(prefix / CELL + .5).astype(int) - lo
    density = cost[tuple(cells.T)]
    via = np.cumsum(np.diff(arc[:n]) * .5 * (density[1:] + density[:-1]))
    # Compare all visible chords together, with the same grid and diagonal
    # neighbours as the search. The suffix cost is identical for each pair.
    delta = prefix[1:] - xy[0]
    length = np.linalg.norm(delta, axis=1)
    steps = max(1, math.ceil(2*length.max()/CELL))
    uv = xy[0] + delta[:,None,:] * np.linspace(0., 1., steps+1)[None,:,None]
    x, y = np.moveaxis(np.floor(uv/CELL+.5).astype(int) - lo, -1, 0)
    # An average cost can hide a single close corner. Compare each chord
    # against the tightest point on just the prefix it would replace.
    via_room = np.minimum.accumulate(room[tuple(cells.T)])[1:]
    required = np.maximum(CLEARANCE,np.minimum(via_room-CELL,PREFERRED-CELL))
    safe = ((room[x,y].min(axis=1) >= required)
            & (room[x[:,1:],y[:,:-1]].min(axis=1) >= required)
            & (room[x[:,:-1],y[:,1:]].min(axis=1) >= required))
    direct = length * cost[x,y].mean(axis=1)
    viable = np.flatnonzero(safe & (length > .10) & (direct <= via + CELL))
    if not len(viable):
        # Rejecting a shortcut on cost alone must not discard a viable live
        # detour in favour of the old map. Keep only the first clear segment.
        first = np.flatnonzero(safe & (length > .10) & (arc[1:n] <= .30))
        return int(first[0]) + 1 if len(first) else None
    return int(viable[-1]) + 1
