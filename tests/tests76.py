"""Archive registration, isolated from motion and real map files."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"src"), str(root/"core"), str(root)]
from tests57 import scanframe
from as2_agent.navigation.maps57 import Catalogue
from place47 import atomic, features, unpack


class Maps(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)/"maps"
        self.folder = self.root/"as2_shared/lab"
        self.folder.mkdir(parents=True)
        self.base = self.folder/"current.npz"
        self.cells = np.unique(np.random.default_rng(20).integers(-26,27,(160,2)),axis=0)
        self.rows = np.zeros((len(self.cells),5),np.int32)
        self.rows[:,:2] = self.cells
        self.rows[:,3] = 9
        _,self.g = scanframe(1)
        self.g.floor[:] = self.g.occupied[:] = False
        self.g.place_features = self.cells
        self.g.diag.update(registered=True,odom30=[0.,0.,0.])

    def feed(self,c,n):
        for _ in range(n):
            self.g.diag["scan_ns"] += 100000000
            self.g.diag["state_t"] = self.g.diag["scan_ns"]*1e-9
            c.add(self.g)

    def test_repeated_gap_can_join_only_with_documented_chain(self):
        from map47 import Rolling
        cases = [
            (True, ("STATE_GAP","STATE_CLOCK","STATE_CLOCK"), True),
            (False, ("STATE_GAP","STATE_CLOCK","STATE_CLOCK"), True),
            (True, ("STATE_GAP","INVALID_INPUT","STATE_CLOCK"), False),
            (True, ("STATE_CLOCK",), False),
        ]
        for i_case,(pose_only,reasons,expected) in enumerate(cases):
            c=Catalogue(self.root,"gap",f"trial{i_case}")
            roll=Rolling(pose_only=pose_only)
            g=self.g
            g.diag["evidence19"]=dict(clusters=[dict(sign=1,kind42="WALL",
                cells=[[i,j] for i in range(10,45) for j in (-18,18)])])
            for i,t in enumerate([1.,1.8]):
                if i:
                    for reason in reasons:
                        roll.clear(reason)
                g.diag.update(state_t=t,scan_ns=int(t*1e9),odom30=[.10*i,0.,0.])
                roll.update(g,np.asarray(g.diag["odom30"]),t,i+1)
                c.add(g)
            self.assertEqual(c.count,2 if expected else 1)
            self.assertFalse(c.hints(g))

    def test_expansion_is_archive_only_until_reobserved(self):
        atomic(self.base,self.rows)
        c=Catalogue(self.root,"lab","extension")
        self.feed(c,30)
        self.assertEqual(c.status,"ALIGNED")
        self.g.diag["odom30"]=[3.,0.,0.]
        self.g.place_features=np.random.default_rng(91).integers(-20,20,(120,2))+[14,0]
        self.feed(c,30)
        self.assertFalse(c.hints(self.g))
        self.assertEqual(c.status,"EXTENDING")
        c.finish()
        self.assertEqual(c.status,"UPDATED")
        self.assertGreater(len(unpack(self.base)),len(self.rows))

    def test_reentry_needs_two_matches_and_live_verification(self):
        atomic(self.base,self.rows)
        c=Catalogue(self.root,"lab","returning")
        self.feed(c,30)
        self.g.diag["odom30"]=[5.,0.,0.]
        self.g.place_features=np.random.default_rng(91).integers(-20,20,(120,2))
        self.feed(c,15)
        self.g.diag["odom30"]=[0.,0.,0.]
        self.g.place_features=self.cells
        self.feed(c,15)
        self.assertFalse(c.hints(self.g))
        self.feed(c,15)
        self.assertIn("registration70",c.hints(self.g))
        c.finish()
        self.assertEqual(c.status,"UPDATED")

    def test_repeated_incompatible_pose_is_not_new_territory(self):
        atomic(self.base,self.rows)
        c=Catalogue(self.root,"lab","repeated")
        self.feed(c,30)
        self.g.diag["odom30"]=[3.,0.,0.]
        self.g.place_features=self.cells+[14,0]
        self.feed(c,30)
        self.assertTrue(any(r["reason"]=="DRIFT" for r in c.registration76))
        self.feed(c,45)
        self.assertFalse(c.hints(self.g))
        c.finish()
        self.assertEqual(c.status,"SEPARATE")
        np.testing.assert_array_equal(unpack(self.base),self.rows)

    def test_stitch_ignores_duplicate_partial_and_other_sites(self):
        from as2_agent.mapping.stitch76 import stitch
        atomic(self.base,self.rows)
        fragment=self.rows.copy()
        fragment[:,:2]+=np.array([50,40])
        fragment=np.vstack([fragment,[101,100,5,0,0]]).astype(np.int32)
        for name in ("one","two","unused_partial"):
            f=self.folder/(name+".npz")
            atomic(f,fragment)
            f.with_suffix(".json").write_text(json.dumps(dict(version=f.name,status="SEPARATE")))
        other=self.folder.parent/"hall"/"third.npz"
        other.parent.mkdir()
        atomic(other,fragment)
        other.with_suffix(".json").write_text(json.dumps(dict(version=other.name,status="SEPARATE")))
        audit=stitch(self.root.parent,"lab",self.root.parent/"review")
        self.assertEqual(audit["reasons"],dict(FULL=1,DUPLICATE=1))
        self.assertEqual(audit["cells"],len(self.rows)+1)
        np.testing.assert_array_equal(unpack(self.base),self.rows)
        with self.assertRaises(FileExistsError):
            stitch(self.root.parent,"lab",self.root.parent/"review")

    def test_real_conflict_cannot_write_current(self):
        atomic(self.base,self.rows)
        c=Catalogue(self.root,"lab","conflict")
        self.feed(c,30)
        self.g.place_features=np.argwhere(np.ones((9,9),bool))+32
        self.feed(c,10)
        self.assertFalse(c.hints(self.g))
        c.finish()
        self.assertEqual(c.status,"SEPARATE")
        np.testing.assert_array_equal(unpack(self.base),self.rows)

    def test_history_bridge_updates_only_new_votes_after_global_match(self):
        atomic(self.base,self.rows)
        f=self.folder/"bridge.npz"
        patch=np.unique(np.random.default_rng(100).integers(-16,17,(46,2)),axis=0)
        extra=self.rows[:len(patch)].copy()
        extra[:,:2]=patch+[52,0]
        bridge=np.vstack([self.rows,extra])
        # The old scan has a different origin and heading from the named map.
        bridge[:,:2]=bridge[:,[1,0]]*[-1,1]+[6,3]
        atomic(f,bridge)
        f.with_suffix(".json").write_text(json.dumps(dict(status="SEPARATE",version=f.name)))
        self.g.place_features=patch
        c=Catalogue(self.root,"lab","next")
        self.feed(c,45)
        self.assertEqual(c.status,"HISTORY_LOCAL")
        self.assertFalse(c.hints(self.g))
        c.finish()
        self.assertEqual(c.status,"UPDATED")
        result=unpack(self.base)
        self.assertEqual(len(result),len(bridge))
        self.assertTrue((result[result[:,0]<30,3]==9).all())
        np.testing.assert_array_equal(np.unique(result[result[:,0]>30,:2],axis=0),extra[:,:2])
        self.assertTrue((result[result[:,0]>30,3]==45).all())

    def test_history_does_not_replace_named_base(self):
        atomic(self.base,self.rows)
        f=self.folder/"old_1.npz"
        other=self.rows.copy()
        other[:,:2]=np.random.default_rng(111).integers(-39,40,(len(other),2))
        atomic(f,other)
        f.with_suffix(".json").write_text(json.dumps(dict(status="SEPARATE",version=f.name)))
        self.g.place_features=features(other)
        c=Catalogue(self.root,"lab","next")
        self.feed(c,45)
        self.assertTrue(any(a.get("file","").endswith("old_1.npz")
                            for check in c.audit60 for a in check["candidates"]))
        self.assertFalse(c.hints(self.g))
        c.finish()
        np.testing.assert_array_equal(unpack(self.base),self.rows)
        self.assertEqual(c.sessions[-1]["history76"]["file"],f.name)


if __name__ == "__main__":
    unittest.main()
