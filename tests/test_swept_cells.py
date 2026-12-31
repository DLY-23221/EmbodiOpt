"""Differential checks against the full NumPy swept-body tests."""
import unittest
from unittest.mock import patch

import numpy as np

from as2_agent.navigation import footprint50 as fp


class SweptCells(unittest.TestCase):
    def compare(self, poses, cells, size, pad=0.):
        body = fp.Footprint(poses, pad, cell_size=size)
        def result():
            return body.width(cells), body.blocked(cells), body.blocked(cells, .19)
        with patch.object(fp, 'swept_cells', None):
            expected = result()
        self.assertEqual(result(), expected)

    def test_mixed_translations_rotations_and_source_grids(self):
        if fp.swept_cells is None:
            self.skipTest("native sweep unavailable")
        rng = np.random.default_rng(1047)
        with patch.object(fp, 'swept_cells', wraps=fp.swept_cells) as call:
            for count in [1, 2, 16, 83]:
                for size in [.02, .05]:
                    for i in range(12):
                        cells = rng.uniform(-1., 1., size=(1025, 2))[::2]
                        cells[:,1] += np.sign(cells[:,1]) * (.07 * i)
                        poses = np.cumsum(rng.normal(0.,.025,size=(count,3)),axis=0)
                        poses[:,2] += 3.14
                        poses[::3,2] -= np.pi * 2
                        poses[:count//2,2] = 0.
                        self.compare(poses, cells, size, pad=(i%3)*.003)
            self.assertGreater(call.call_count, 80)

    def test_touching_is_blocked_and_parallel_width_is_identical(self):
        poses = np.zeros((25,3))
        poses[:,0] = np.linspace(0.,.5,len(poses))
        for shift in [-1.e-8, 0., 1.e-8]:
            for half in [.19, .21, .31]:
                cells = np.column_stack((np.linspace(-.5, 1., 400),np.full(400,half+.025+shift)))
                self.compare(poses, cells, .05)
                self.assertEqual(fp.Footprint(poses).blocked(cells,half),shift<=0.)
        self.compare(poses.astype(np.float32),cells.astype(np.float32),.05)
        self.compare(poses,np.empty((0,2)),.05)


if __name__ == "__main__":
    unittest.main()
