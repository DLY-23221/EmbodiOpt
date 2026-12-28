"""Offline checks for the source checkout and the two default permission paths."""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


class Checkout(unittest.TestCase):
    def test_agent_rejects_motion_by_default(self):
        from as2_agent.agent.tools import parse_action
        find = '{"tool":"active_find","target":"椅子"}'
        with self.assertRaises(ValueError):
            parse_action(find)
        self.assertEqual(parse_action(find, allow_active=True)["tool"], "active_find")

    def test_controller_and_agent_share_a_checkout(self):
        from as2_agent.agent import runner
        from as2_agent.inspection import lab85
        from as2_agent.skills import follow_skill85
        from as2_agent.mapping import mapping99
        from as2_agent.app import panel56
        for module in (runner, lab85, follow_skill85, mapping99):
            self.assertEqual(module.ROOT, ROOT)
        self.assertTrue((panel56.HERE / "sport56.py").is_file())

    def test_transport_download_validates_before_writing(self):
        from tempfile import TemporaryDirectory
        from hashlib import sha256
        from scripts.fetch_assets import ensure
        with TemporaryDirectory() as tmp:
            target = pathlib.Path(tmp) / "sdk.zip"
            expected = sha256(b"checked").hexdigest()
            with self.assertRaises(ValueError):
                ensure(target, expected, lambda _: b"bad")
            self.assertFalse(target.exists())
            ensure(target, expected, lambda _: b"checked")
            ensure(target, expected, lambda _: self.fail("offline cache ignored"))
            target.write_bytes(b"local")
            with self.assertRaises(ValueError):
                ensure(target, expected, lambda _: b"checked")
            self.assertEqual(target.read_bytes(), b"local")

    def test_source_tree_has_its_runtime_inputs(self):
        for path in ("configs/as2w.yaml", "core/fixed15.npz", "sdk/vendor/unitree_sdk2py.zip",
                     "src/as2_agent/app/viewer.html", "src/as2_agent/mapping/glim99.cpp",
                     "src/as2_agent/mapping/octree99.cpp", "scripts/qwen35.sha256"):
            self.assertTrue((ROOT / path).is_file(), path)


if __name__ == "__main__":
    unittest.main()
