"""Cleanup exercises use disposable directories only."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/clean_scans.py"


class Cleanup(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), "missing cleanup command")
        spec = importlib.util.spec_from_file_location("clean_scans", SCRIPT)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "project"
        self.downloads = Path(work.name) / "下载"
        self.downloads.mkdir()
        self.loc = self.root / "reports/localization"
        self.loc.mkdir(parents=True)

    def mission(self, char, name="survey", station="SURVEY", finished=True):
        folder = self.root / "runs" / ("AS2_R6_63_mission_" + char * 32)
        report = folder / "report"
        report.mkdir(parents=True)
        meta = dict(mode="observe", preview=True, mission78=dict(
            kind="station", operation=name, station=station, outcome="CAPTURE_ENDED"))
        (report / "summary.json").write_text(json.dumps(meta))
        if finished:
            (report / "finish.json").write_text('{"end": 1}')
        for key in ["trace", "nav50", "sport_state", "joint_state29"]:
            (report / (key+".jsonl")).write_text("sample\n")
        path = folder / (folder.name + "_report.zip")
        with zipfile.ZipFile(path, "w") as z:
            for p in report.iterdir():
                z.write(p, p.name)
        (self.downloads / path.name).write_bytes(path.read_bytes())
        return path

    def plan(self):
        return self.mod.plan(self.root, self.downloads, tracked=set())

    def test_keeps_all_unique_data_and_downloads(self):
        p = self.mission("a")
        backup = self.downloads / p.name
        signature = hashlib.sha256(p.read_bytes()).hexdigest()
        todo = self.plan()
        self.assertTrue(p.exists())
        self.assertIn(p, todo)
        self.mod.apply(self.root, self.downloads, todo, tracked=set())
        self.assertFalse(p.exists())
        self.assertEqual(hashlib.sha256(backup.read_bytes()).hexdigest(), signature)
        for key in ("trace", "sport_state"):
            self.assertTrue((p.parent / "report" / (key+".jsonl")).is_file())
        self.assertFalse(self.plan())

    def test_skip_foreign_unfinished_tracked_and_mismatched(self):
        self.mission("1","approach","SURVEY")
        self.mission("2",finished=False)
        self.mission("3","teach-turn","MEETING-C")
        p = self.mission("4")
        (self.downloads / p.name).write_bytes(b"not the report")
        q = self.mission("5","track","TRACK")
        d = self.downloads / q.name
        d.unlink()
        d.symlink_to(q)
        t = self.mission("6")
        self.assertFalse(self.mod.plan(self.root, self.downloads, tracked={t}))

    def test_changed_backup_aborts_before_deleting_anything(self):
        p, q = self.mission("a"), self.mission("b")
        todo = self.plan()
        (self.downloads / q.name).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.mod.apply(self.root, self.downloads, todo, tracked=set())
        self.assertTrue(p.exists() and q.exists())

    def test_refuses_symlinked_mission(self):
        p = self.mission("a")
        dest = self.root / "other"
        p.parent.rename(dest)
        p.parent.symlink_to(dest, target_is_directory=True)
        self.assertFalse(self.plan())



    def unused(self):
        return self.mod.unused(self.root, self.downloads, tracked=set())

    def test_empty_resumption_keeps_parent_and_new_observations(self):
        parent = self.loc / ("survey_" + "e"*32)
        parent.mkdir()
        (parent / "sample_0000.npz").write_bytes(b"scan")
        for key in "abc":
            self.mission(key)
            d = self.loc / ("survey_" + key*32)
            d.mkdir()
            (d/"session.json").write_text(json.dumps(dict(inherited=1,parent=parent.name)))
            (d/"sample_0000.npz").write_bytes(b"scan" if key != "b" else b"new")
            if key=="c":
                (d/"operator_notes.txt").write_text("keep")
        empty = self.loc / ("survey_" + "a"*32)
        todo = self.unused()
        self.assertIn(empty/"sample_0000.npz", todo)
        self.assertEqual({p.parent for p in todo if self.loc in p.parents}, {empty})
        self.mod.clean_unused(self.root, self.downloads, todo, tracked=set())
        self.assertFalse(empty.exists())
        self.assertEqual((parent/"sample_0000.npz").read_bytes(),b"scan")
        self.assertTrue((self.loc/("survey_"+"c"*32)/"operator_notes.txt").is_file())

    def test_rebuild_without_source_and_edited_rebuild_are_preserved(self):
        src=self.loc/("survey_"+"e"*32)
        src.mkdir()
        (src/"sample_0000.npz").write_bytes(b"same")
        for k in "abc":
            d=self.loc/("rebuild_"+k*32)
            d.mkdir()
            (d/"sample_0000.npz").write_bytes(b"same" if k!="a" else b"different")
            (d/"session.json").write_text(json.dumps(dict(parent=src.name,inherited=1)))
            (d/"survey.json").write_text("{}")
            if k=="b":
                (d/"semantic.json").write_text("{}")
        selected=self.unused()
        self.assertEqual({p.parent for p in selected},{d})
        (src/"sample_0000.npz").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.mod.clean_unused(self.root,self.downloads,selected,tracked=set())
        self.assertTrue((d/"sample_0000.npz").exists())

    def test_active_atlas_and_dependencies_survive(self):
        parent,child,unused=[self.loc/("atlas_"+k*32) for k in "abc"]
        for d in (parent,child,unused):
            (d/"reference").mkdir(parents=True)
            (d/"atlas.json").write_text(json.dumps(dict(candidate_only=True,revision="key")))
            (d/"current.npz").write_bytes(b"map")
            (d/"reference"/"sample_0000.npz").write_bytes(b"original")
        (child/"fusion92.json").write_text(json.dumps(dict(base=parent.name,donor=parent.name)))
        todo=self.unused()
        self.assertTrue(todo)
        self.assertTrue(all(unused in p.parents for p in todo))
        (unused/"reference"/"review.jpg").write_bytes(b"personal photo")
        self.assertFalse(self.unused())

    def test_redundant_logs_require_matching_archive_and_unused_trace(self):
        p=self.mission("d")
        report=p.parent/"report"
        survey=self.loc/("survey_"+"d"*32)
        survey.mkdir()
        (survey/"session.json").write_text('{"inherited":0}')
        (survey/"sample_0000.npz").write_bytes(b"new")
        (report/"nav50.jsonl").write_bytes(b"edited")
        todo=self.unused()
        self.assertIn(report/"joint_state29.jsonl",todo)
        for n in ("trace.jsonl","sport_state.jsonl","nav50.jsonl"):
            self.assertNotIn(report/n,todo)
        (self.downloads/p.name).unlink()
        self.assertFalse(self.unused())


if __name__ == "__main__":
    unittest.main()
