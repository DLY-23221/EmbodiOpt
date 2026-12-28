"""No sensor or live map is involved in cleaning a review copy."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'core'),str(ROOT)]
from as2_agent.mapping import cleanup99 as m
from as2_agent.mapping import navigation99 as nav


class Cleanup(unittest.TestCase):
    def setUp(self):
        self.g=np.array([[-1,0,100],[0,100,100]],np.int8)
        self.k=np.array([[0,0,nav.LOW],[0,nav.WALL,nav.DROP|nav.LOW]],np.uint8)
        self.lo=np.array([-8,30])
        self.base=m.identity(self.g,self.lo,self.k,'base')
        self.edits=dict(self.base,confirmed_clear=True,include_structure=False,include_drop=False,cells=[2])

    def test_display_index_selects_exactly_one_voxel_and_preserves_source(self):
        g,k=m.apply(self.g,self.k,self.base,self.edits)
        # row-major map x,y IDs, independent of browser zoom and inversion
        self.assertEqual(g.tolist(),[[-1,0,0],[0,100,100]])
        self.assertEqual(k[0,2],0)
        self.assertEqual(self.g[0,2],100)
        self.assertEqual(self.k[0,2],nav.LOW)

    def test_no_unknown_blank_duplicate_or_invalid_selection(self):
        for cells in ([0],[1],[2,2],[],[True],[2.0],[-1],[6],[4],[5]):
            with self.subTest(cells=cells),self.assertRaises(ValueError):
                m.apply(self.g,self.k,self.base,dict(self.edits,cells=cells))

    def test_explicit_structural_and_negative_review(self):
        g,k=m.apply(self.g,self.k,self.base,dict(self.edits,cells=[4,5],include_structure=True,include_drop=True))
        self.assertEqual(g.tolist(),[[-1,0,100],[0,0,0]])
        self.assertEqual(k[1].sum(),0)

    def test_stale_or_unconfirmed_action_rejected(self):
        for changes in [dict(confirmed_clear=False),dict(confirmed_clear=1),dict(revision='old'),dict(include_structure='yes')]:
            with self.assertRaises(ValueError):
                m.apply(self.g,self.k,self.base,dict(self.edits,**changes))
        for other in (m.identity(self.g,self.lo+1,self.k,'base'),
                      m.identity(self.g,self.lo,self.k+1,'base'),
                      m.identity(self.g.T.copy(),self.lo,self.k.T.copy(),'base')):
            with self.assertRaises(ValueError):
                m.apply(self.g,self.k,other,self.edits)

    def test_both_resolutions_change_but_only_after_last_overlapping_block(self):
        g=np.zeros((100,100),np.int8)
        lo=np.array([-50,-50])
        g[49:51,50]=100
        k=(g>0).astype(np.uint8)
        ident=m.identity(g,lo,k,'base')
        for cells,blocked in (([4950],1),([4950,5050],0)):
            a,b=m.apply(g,k,ident,dict(self.edits,**ident,cells=cells))
            rows=nav.coarse(a,lo,(b&nav.WALL)>0)
            self.assertEqual(rows[(rows[:,:2]==0).all(1)][0,4],blocked)

    def test_field_review_projects_the_rear_strip_in_body_axes(self):
        from as2_agent.mapping import field_review99 as field
        lo=np.array([-50,-50])
        g=np.zeros((100,100),np.int8)
        g[59:61,19:21]=100  # body faces map +Y, so +X is to its right
        g[59:61,79:81]=100
        rear=field.rear_cells(nav.coarse(g,lo,g==100),[0.,0.,np.pi/2],g,lo)
        self.assertEqual(len(rear),1)
        self.assertEqual(rear[0]['xy'],[4,-12])
        self.assertAlmostEqual(rear[0]['body'][0],-.60)
        self.assertAlmostEqual(rear[0]['body'][1],-.20)
        self.assertEqual(sorted(rear[0]['ids']),[5919,5920,6019,6020])

    def test_field_review_rejects_other_maps_and_unlocalized_frames(self):
        from as2_agent.mapping import field_review99 as field
        with TemporaryDirectory() as tmp:
            report=Path(tmp)/'report'
            report.mkdir()
            (report/'summary.json').write_text(json.dumps(dict(mission78=dict(revision='current'))))
            row=dict(seq=17,mission78=dict(pose85=None),path={},map17={})
            (report/'trace.jsonl').write_text(json.dumps(row)+'\n')
            for revision in ['old','current']:
                with self.assertRaises(ValueError):
                    field.read(Path(tmp),revision,17)

    def test_field_frame_does_not_inherit_observations_from_the_route(self):
        from as2_agent.mapping import field_review99 as field
        with TemporaryDirectory() as tmp:
            report=Path(tmp)
            (report/'summary.json').write_text(json.dumps(dict(mission78=dict(revision='r'))))
            rows=[dict(seq=i,t_s=i*.1,mission78=dict(pose85=[1.,0.,np.pi/2]),
                       path=dict(registered=True,evidence19=dict(confirmed=[[2,1]] if i==1 else [])),
                       map17=dict(floor50=[[2,1],[2,1]] if i==2 else [])) for i in range(1,4)]
            (report/'trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            frame=field.read(report,'r',None)
            self.assertEqual(frame['seq'],3)
            self.assertEqual(frame['counts'],[[19,2,1,1]])
            self.assertEqual(frame['floor'],[])
            self.assertEqual(frame['hits'],[])

    def test_fresh_annotations_keep_the_previous_review_separate(self):
        earlier=dict(self.edits)
        current,kinds=m.apply(self.g,self.k,self.base,earlier)
        ident=m.identity(current,self.lo,kinds,'v2')
        change=dict(ident,cells=[4],confirmed_clear=True,include_structure=True,include_drop=False)
        combined=m.combine_reviews(self.g,self.k,self.lo,self.base,earlier,'v2',change)
        self.assertEqual(combined['cells'],[2,4])
        self.assertEqual(earlier['cells'],[2])
        self.assertEqual(change['cells'],[4])
        self.assertTrue(np.array_equal(m.apply(self.g,self.k,self.base,combined)[0],
                                       m.apply(current,kinds,ident,change)[0]))
        for error in [dict(cells=[2]),dict(confirmed_clear=False),dict(revision='v1'),
                      dict(include_structure=False),dict(sha256='wrong')]:
            with self.assertRaises(ValueError):
                m.combine_reviews(self.g,self.k,self.lo,self.base,earlier,'v2',dict(change,**error))


if __name__=='__main__':
    unittest.main()
