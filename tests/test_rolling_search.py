"""Offline equivalence and cost of repeated station searches. No hardware."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from as2_agent.inspection import rolling85 as rolling
from as2_agent.navigation.grid50 import M
from path6 import MID, N


def view():
    return SimpleNamespace(occ=np.zeros((2*M+1, 2*M+1), bool), yaw=0.,
                           offset=np.zeros(2), confirmed85=np.zeros((N,N), bool))


def fixture():
    distance = np.full((151, 101), .9, np.float32)
    distance[:, :6] = distance[:, -6:] = 0.
    equipment = np.ones_like(distance)
    equipment[60:100, 35:50] = .42
    return rolling.GoalGrid(distance, np.array([-30, -50]), {}, equipment)


class Search(unittest.TestCase):
    def test_local_field_matches_full_transform_including_outlying_hits(self):
        import cv2
        grid = fixture()
        for points in ([[1.,.35]], [[-1.5,2.5],[5.95,-2.45]], [[200.,-15.]]):
            mask = np.ones(grid.ids.shape,np.uint8)
            for i,j in grid.indices(points):
                if 0 <= i < mask.shape[0] and 0 <= j < mask.shape[1]:
                    mask[i,j] = 0
            expected = cv2.distanceTransform(mask,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*rolling.CELL
            original = grid.distance.copy()
            actual = grid.with_returns(grid.distance,points)
            np.testing.assert_allclose(actual,np.minimum(expected,original),atol=1.e-6)
            np.testing.assert_array_equal(grid.distance,original)

    def test_live_corner_block_and_unsupported_accelerator_use_safe_result(self):
        dist = np.zeros((6,6))
        dist[1:3,1:3] = .5
        grid = rolling.GoalGrid(dist,np.array([-1,-1]),{})
        live = view()
        with patch.object(rolling, 'grid_search', return_value=None):
            self.assertIsNotNone(grid.solve(np.zeros(3),np.array([.05,.05]),live))
        dist[1,2] = dist[2,1] = 0.
        grid = rolling.GoalGrid(dist,np.array([-1,-1]),{})
        self.assertIsNone(grid.solve(np.zeros(3),np.array([.05,.05]),live))

    def test_changed_obstacle_and_new_destination_never_reuse_the_last_path(self):
        grid, live = fixture(), view()
        pose, goal = np.zeros(3), np.array([4.,0.])
        original = grid.solve(pose,goal,live)[0]
        live.confirmed85[MID+32,:] = True
        live.occ[M+32,:] = True
        self.assertIsNone(grid.solve(pose,goal,live))
        new_goal = np.array([1.,.35])
        np.testing.assert_allclose(grid.solve(pose,new_goal,live)[0][-1], new_goal)
        np.testing.assert_allclose(grid.solve(pose,goal,view())[0],original)

    def test_only_one_static_search_for_a_leg_with_many_dynamic_updates(self):
        grid = fixture()
        goal = np.array([4.,0.])
        if rolling.grid_search is None:
            self.skipTest('optional native station search unavailable')
        with patch.object(rolling, 'dijkstra', wraps=rolling.dijkstra) as full:
            grid.prime(goal)
            for i in range(8):
                live = view()
                live.occ[M+40,M-3:M+i] = True
                line,_,_ = grid.solve(np.array([i*.05,0.,0.]),goal,live)
                self.assertGreater(abs(line[np.argmin(abs(line[:,0]-(2.+i*.05))),1]),.24)
            self.assertEqual(full.call_count,1)

    def test_optimized_grid_has_same_cost_and_feasibility_as_full_search(self):
        if rolling.grid_search is None:
            self.skipTest('optional native station search unavailable')
        grid = fixture()
        rng = np.random.default_rng(608)
        for i in range(30):
            pose = np.array([0., .15*(i%3), 0.])
            goal = np.array([4., .15*(i%4)])
            live = view()
            live.occ[M+rng.integers(9,71,24),M+rng.integers(-34,35,24)] = True
            live.confirmed85[MID+20,MID+i-12] = True
            args = (pose,goal,live,[[1.,.3]],i%3-1,[[2.,-.4]])
            accelerated = grid.solve(*args)
            with patch.object(rolling,'grid_search',None):
                reference = grid.solve(*args)
            self.assertEqual(accelerated is None,reference is None)
            if reference is None:
                continue
            def score(result):
                line,room,cost = result
                self.assertIsNotNone(cost)
                ij = grid.indices(line)
                x,y = ij.T
                self.assertTrue((room[x,y]>=rolling.CLEARANCE).all())
                for a,b in ((x[:-1],y[1:]),(x[1:],y[:-1])):
                    self.assertTrue((room[a,b]>=rolling.CLEARANCE).all())
                step = np.linalg.norm(np.diff(line,axis=0),axis=1)
                self.assertLessEqual(step.max(),math.sqrt(2)*rolling.CELL+1.e-8)
                weights = cost[x,y].copy()
                dx,dy = (line-pose[:2]).T
                axis = (goal-pose[:2])/np.linalg.norm(goal-pose[:2])
                weights[((i%3-1)*(axis[0]*dy-axis[1]*dx)<-rolling.CELL)
                        & (dx*dx+dy*dy<=2.7**2)] += .05
                return ((weights[1:]+weights[:-1])*.5@step)
            self.assertAlmostEqual(score(accelerated),score(reference),places=6)


if __name__ == '__main__':
    unittest.main()
