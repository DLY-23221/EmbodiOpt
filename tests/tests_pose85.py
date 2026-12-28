"""Offline pose telemetry and measured localization gates."""
import copy
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT)]
from as2_agent.navigation.maps57 import Catalogue
from place47 import atomic

from as2_agent.inspection import pose85


class Telemetry(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        c = self.c = Catalogue(tmp.name, "lab", "test")
        c.status = "ALIGNED"
        c.source = "as2_shared/lab/current.npz"
        c.local_epoch = 4
        c.hyp = (c.base, None, bytes.fromhex("a" * 64))
        empty = cKDTree(np.empty((0, 2)))
        c.tf = np.array([20., -10., math.pi / 2])
        c.published = (4, np.array([1., 2., math.pi / 2]), c.tf.copy(), (empty,) * 4, "lab")
        c.proof70 = (c.published, 2_000_000_000, 36)
        self.g = SimpleNamespace(diag=dict(map47=dict(epoch=4), registered=True,
                                           odom30=[1., 3., 1.], scan_ns=3_500_000_000))

    def test_named_registration_publishes_the_actual_base_revision(self):
        cells = np.unique(np.random.default_rng(20).integers(-26, 27, (160, 2)), axis=0)
        rows = np.zeros((len(cells), 5), np.int32)
        rows[:, :2], rows[:, 3] = cells, 9
        atomic(self.c.base, rows)
        c = Catalogue(self.c.base57, "lab", "second")
        blank = np.zeros((109, 109), bool)
        g = SimpleNamespace(floor=blank, down=blank, occupied=blank, place_features=cells,
                            diag=dict(registered=True, map47=dict(epoch=1), odom30=[2., 1., 0.]))
        for i in range(1, 31):
            g.diag["scan_ns"] = i * 100_000_000
            c.add(g)
            if i < 30:
                self.assertNotIn("pose85", c.hints(g))
        place = c.hints(g)
        self.assertEqual(place["revision85"], hashlib.sha256(rows.tobytes()).hexdigest())
        np.testing.assert_allclose(pose85.valid_pose(dict(path=g.diag, place57=place)),
                                   [0, 0, 0], atol=1e-6)

    def test_world_translation_rotation_and_proof(self):
        for compact in (True, False):
            hint = self.c.hints(self.g, compact=compact)
            self.assertIn("pose85", hint)
            p = hint["pose85"]
            np.testing.assert_allclose(p["pose"], [1., .5, 1.])
            self.assertEqual((p["site"], p["epoch"], p["scan_ns"], p["verified_ns"]),
                             ("lab", 4, 3_500_000_000, 2_000_000_000))
            self.assertIn("ground70", hint)
            self.assertEqual(hint["revision85"], "a" * 64)
            self.assertEqual(pose85.valid_pose(dict(place57=hint, path=self.g.diag)), p["pose"])

    def test_cart_prior_requires_clear_map_footprint_before_both_votes(self):
        from as2_agent.inspection.cart99 import CartFix
        # A repeatable 2D alias at the same standstill must never publish
        # a transform, including the static obstacle and floor layers.
        cells = np.unique(np.random.default_rng(20).integers(-26, 27, (160, 2)), axis=0)
        rows = np.zeros((len(cells), 5), np.int32)
        rows[:, :2], rows[:, 3] = cells, 9
        atomic(self.c.base, rows)
        c = Catalogue(self.c.base57, "lab", "pilot")
        grid = np.zeros((100,100),np.int8)
        grid[60,50] = 100  # 21 cm forward under the body, centre cell still clear
        fix = CartFix(None,(None,None,grid,np.array([-50,-50]),{}))
        c.footprint_check = fix.clear_pose
        blank = np.zeros((109,109),bool)
        g = SimpleNamespace(floor=blank, down=blank, occupied=blank, place_features=cells,
                            diag=dict(registered=True, map47=dict(epoch=1), odom30=[2.,1.,0.]))
        for i in range(1,31):
            g.diag["scan_ns"]=i*100_000_000
            c.add(g)
        self.assertIsNone(c.tf)
        self.assertIsNone(c.hyp)
        self.assertEqual(c.hints(g),{})
        self.assertEqual(c.last60["candidates"][0]["reason"],"FOOTPRINT_BLOCKED")
        grid[60,50]=0
        for i in range(31,61):
            g.diag["scan_ns"]=i*100_000_000
            c.add(g)
        self.assertIn("pose85",c.hints(g))
        grid[60,50]=-1
        self.assertEqual(c.hints(g),{})

    def test_cart_footprint_checked_in_map_coordinates(self):
        from unittest.mock import Mock
        self.c.footprint_check = Mock(return_value=False)
        self.assertEqual(self.c.hints(self.g,compact=True),{})
        np.testing.assert_allclose(self.c.footprint_check.call_args.args[0], [1.,.5,1.])

    def test_no_automatic_historical_or_disputed_alignment(self):
        for key, value in (("explicit", None), ("source", "as2_shared/lab/old.npz"),
                           ("status", "HISTORY_LOCAL"), ("status", "CHECKING"),
                           ("history76", {"file": "old"}), ("conflicts70", 1),
                           ("inconsistent76", self.c.tf), ("disputed76", self.c.tf),
                           ("proof70", (self.c.published, 2_000_000_000, 25))):
            c = copy.copy(self.c)
            setattr(c, key, value)
            hint = c.hints(self.g)
            self.assertNotIn("pose85", hint, key)
            self.assertIn("registration70", hint)
        for changes in (dict(scan_ns=3_500_000_001), dict(registered=False),
                        dict(map47=dict(epoch=5)), dict(map47=dict(epoch=4, reset="GAP"))):
            self.assertNotIn("pose85", self.c.hints(SimpleNamespace(diag=dict(self.g.diag, **changes))))
        self.c.forget_alignment()
        self.assertNotIn("pose85", self.c.hints(self.g))

    def test_reject_replayed_or_malformed_rows(self):
        r = dict(path=self.g.diag, place57=self.c.hints(self.g))
        self.assertIn("pose85", r["place57"])
        self.assertIsNone(pose85.valid_pose(r, "other"))
        self.assertIsNone(pose85.valid_pose(r, map_revision="b" * 64))
        self.assertIsNotNone(pose85.valid_pose(r, map_revision="a" * 64))
        del r["path"]["scan_ns"]
        self.assertIsNotNone(pose85.valid_pose(r))
        for path, bad in [
            ("path.registered", False), ("path.scan_ns", 4), ("path.map47.epoch", 2),
            ("path.map47.reset", "TIME_GAP"), ("place57.name", "elsewhere"),
            ("place57.pose85.epoch", 5), ("place57.pose85.site", "other"),
            ("place57.pose85.pose", [0, math.inf, 0]), ("place57.pose85.pose", [True, 0, 0]),
            ("place57.pose85.pose", []), ("place57.pose85.verified_ns", 1_999_999_999),
            ("place57.pose85.verified_ns", 3_500_000_001), ("place57.registration70.matches", 0),
            ("place57.registration70.scan_ns", 0), ("site47", "HISTORY_LOCAL"),
            ("match60", dict(result="DRIFT")), ("match60", dict(name="other", result="ALIGNED")),
            ("place57.revision85", "bad"), ("path", None), ("place57", [])]:
            item = copy.deepcopy(r)
            target = item
            *parents, key = path.split(".")
            for parent in parents:
                target = target[parent]
            target[key] = bad
            self.assertIsNone(pose85.valid_pose(item), path)


def trials(full=False):
    stations = ("CART", "ROBOT", "EXT-A", "EXT-B", "EXT-C", "MEETING") if full else ("START", "CART-C")
    return [dict(station=station, run_id=f"run-{i}-{k}", map_revision="a" * 64,
                 measured=True, success=True, wrong_room=False, seconds=30.,
                 reference_pose=[i, 0., math.pi], pose=[i, .15, math.radians(-175)])
            for i, station in enumerate(stations) for k in range(4 if full else 5)]


class Validation(unittest.TestCase):
    def test_blank_schema_cannot_approve_trials(self):
        schema = pose85.manual_schema()
        self.assertEqual(set(schema["fields"]), set(trials()[0]))
        self.assertFalse(pose85.evaluate_loc([schema["template"]] * 10)["passed"])

    def test_cart_requires_all_ten_and_matching_revision(self):
        rows = trials()
        result = pose85.evaluate_loc(rows)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["map_revision"], "a" * 64)
        self.assertFalse(pose85.evaluate_loc(rows, map_revision="new")["passed"])
        for bad in [dict(success=False), dict(seconds=30.001), dict(seconds=-1),
                    dict(pose=[0, .151, math.pi]), dict(pose=[0, 0, math.radians(-174)]),
                    dict(pose=[math.nan, 0, 0]), dict(measured=1), dict(wrong_room=True),
                    dict(wrong_room=None), dict(success="false"), dict(station="CART-C"),
                    dict(run_id="run-0-1"), dict(map_revision="b" * 64), dict(reference_pose=None)]:
            self.assertFalse(pose85.evaluate_loc([dict(rows[0], **bad), *rows[1:]])["passed"], bad)
        for invalid in [[], {}, None, rows[:9], rows + rows, [None] * 10,
                        [dict(r, reference_pose=[0, 0, 0], pose=[0, 0, 0]) for r in rows]]:
            self.assertFalse(pose85.evaluate_loc(invalid)["passed"])

    def test_full_nearest_rank_and_wrong_room_veto(self):
        rows = trials(True)
        self.assertFalse(pose85.evaluate_loc([r for r in rows if r["station"]!="EXT-C"])["passed"])
        rows[0].update(pose=[1., 0., 0.])
        self.assertTrue(pose85.evaluate_loc(rows)["passed"])
        rows[1].update(pose=[1., 0., 0.])
        self.assertFalse(pose85.evaluate_loc(rows)["passed"])
        rows[0].update(success=False, pose=None)
        self.assertTrue(pose85.evaluate_loc(rows)["passed"])  # 22/23 within P95
        rows[1].update(pose=[0, 0, math.pi])
        self.assertTrue(pose85.evaluate_loc(rows)["passed"])
        rows[0].update(wrong_room=True)
        self.assertFalse(pose85.evaluate_loc(rows)["passed"])
        rows[0].update(wrong_room=False)
        rows[1].update(seconds=30.1)
        self.assertFalse(pose85.evaluate_loc(rows)["passed"])


class Offline(unittest.TestCase):
    def setUp(self):
        self.near = np.array([(i, -14) for i in range(-12, 11)] +
                             [(-12, j) for j in range(-13, -3)] + [(7, 8), (8, 8)])
        self.fixed = self.near[:, ::-1] * [-1, 1] + [31, -22]

    def test_independent_sparse_scan_alignment_and_ambiguity(self):
        result = pose85.align_scan(self.fixed, self.near)
        self.assertEqual(result["reason"], "CANDIDATE")
        np.testing.assert_allclose(result["transform_xy_cells_yaw_rad"], [31, -22, math.pi / 2], atol=.01)
        twins = np.vstack([self.fixed, self.fixed + [100, 0]])
        self.assertEqual(pose85.align_scan(twins, self.near)["reason"], "AMBIGUOUS_POSE")
        self.assertEqual(pose85.align_scan(self.fixed, self.near[:23])["reason"], "LINEAR_GEOMETRY")
        self.assertEqual(pose85.align_scan(self.fixed, self.near[:1])["reason"], "TOO_FEW_FEATURES")

    def test_cli_replay_separate_only_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "lab"
            folder.mkdir()
            for name, xy in (("current", self.fixed), ("trial", self.near)):
                rows = np.zeros((len(xy), 5), np.int32)
                rows[:, :2], rows[:, 3] = xy, 5
                atomic(folder / (name + ".npz"), rows)
            summary = Path(d) / "summary.json"
            site = dict(name="lab", checks60=[dict(result="NO_MATCH", features=35)],
                        registration76=[dict(reason="DRIFT")],
                        sessions=[dict(status="SEPARATE", version="trial.npz"),
                                  dict(status="UPDATED", version="missing.npz")])
            summary.write_text(json.dumps(dict(site47=site)))
            out = io.StringIO()
            with redirect_stdout(out):
                pose85.main(["replay", str(summary), "--map", str(folder / "current.npz"), "--fallback"])
            data = json.loads(out.getvalue())
            self.assertEqual(data["results"], {"NO_MATCH": 1})
            self.assertEqual(data["registration76"], [{"reason": "DRIFT"}])
            self.assertEqual(len(data["fallback"]), 1)
            self.assertEqual(data["fallback"][0]["reason"], "CANDIDATE")
            self.assertEqual(data["fallback"][0]["baseline60"]["reason"], "TOO_FEW_FEATURES")
            self.assertNotIn("passed", data)
            records = Path(d) / "measured.json"
            records.write_text(json.dumps(trials()))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(pose85.main(["validate", str(records), "--revision", "different"]), 1)
                actual = [dict(row, map_revision=data["comparison_revision"]) for row in trials()]
                records.write_text(json.dumps(actual))
                self.assertEqual(pose85.main(["validate", str(records), "--map", str(folder / "current.npz")]), 0)


if __name__ == "__main__":
    unittest.main()
