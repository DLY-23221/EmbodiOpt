"""Exercise the live and recorded display without a camera or motion connection."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'core'),str(root)]
from as2_agent.inspection.atlas_ui85 import PatrolLayer, WALL, FLOOR
from as2_agent.app.preview50 import draw_map
from as2_agent.navigation.layers60 import finish60


class Overlay(unittest.TestCase):
    def setUp(self):
        self.floor=np.ones((90,100),np.uint8)
        fixed=np.zeros_like(self.floor)
        fixed[60,50]=1
        snap=SimpleNamespace(revision="test",lo=np.array([-60,-70]),floor=self.floor,
                             occupied=fixed,walls=fixed,
                             data={"zones":{"MEETING":{"door":[[0.,-1.4],[0.,-.6]]}}})
        self.atlas=PatrolLayer(snap,[-.5,-.5,0.])
        self.point=SimpleNamespace(origin=np.zeros(3),stamp=150,epoch=7,goal_xy=np.array([0.,-1.]))
        self.row=dict(seq=3,task=1,stamp_ns=150,t_s=3.,site47="LOCATING",
                      nav50=dict(seq=3,mode="TURN_BLOCKED",cmd=[0,0,0],live56=True),
                      mission78=dict(kind="station",target="MEETING-C",stage="TURN_BLOCKED",pose85=[-1.,-1.,0.]),
                      path=dict(status="OK",registered=True,scan_ns=150,map47=dict(epoch=7),odom30=[5.,4.,1.]),
                      map17=dict(occ=[],floor=[]),seek57=dict(phase="TURN_BLOCKED"))

    def pixel(self,x,y):
        self.row["atlas85"]=self.atlas.view(self.row,self.point)
        img=draw_map(np.zeros((720,1280,3),np.uint8),self.row,atlas=self.atlas)
        return tuple(img[313+y,12+x])

    def test_same_map_rotates_with_vehicle_and_updates_after_correction(self):
        pose=self.row["mission78"]["pose85"]
        for angle in [0.,math.pi/2,-math.pi/2,math.pi,.65]:
            pose[2]=angle
            view=self.atlas.view(self.row,self.point)
            m=self.atlas.transform(view)
            uv=m@np.array([60.,50.,1.])
            np.testing.assert_allclose(uv,[math.sin(angle),-math.cos(angle)],atol=1e-6)
            np.testing.assert_allclose(view["goal"],[math.cos(angle),-math.sin(angle)],atol=1e-6)
        pose[:]=[-.5,-1.,0.]
        self.assertEqual(self.pixel(167,216),WALL)
        self.assertEqual(self.pixel(167,184),FLOOR)
        self.assertEqual(self.floor[60,50],1)

    def test_live_returns_win_over_map_and_legacy_layer_is_suppressed(self):
        self.point.goal_xy=np.array([3.,4.])
        self.row["place57"]=dict(epoch=7,walls=[[12,0]])
        self.row["map17"].update(floor=[[20,0]],occ=[[15,2]])
        self.assertEqual(self.pixel(167,184),WALL)
        self.assertEqual(self.pixel(167,210),FLOOR)
        self.assertEqual(self.pixel(161,200),(54,81,230))
        self.row["map17"]["occ"].append([20,0])
        self.assertEqual(self.pixel(167,184),(54,81,230))

    def test_pending_meeting_target_is_inside_for_live_view_and_replay(self):
        self.row["nav50"]["pending_entry85"]=[[1.,0.],[1.67,0.],[2.6,.1]]
        for point in (self.point,None):
            self.assertEqual(self.atlas.view(self.row,point)["goal"],[2.6,.1])
        np.testing.assert_array_equal(self.point.goal_xy,[0.,-1.])

    def test_no_stale_pose_or_mixed_epochs(self):
        self.assertIn("pose",self.atlas.view(self.row,self.point))
        for obj,field,bad in [(self.point.__dict__,"origin",None),(self.point.__dict__,"epoch",9),
                              (self.point.__dict__,"stamp",120),(self.row["path"],"registered",False),
                              (self.row["path"],"status","SELF_REF_UNCERTAIN"),
                              (self.row["path"]["map47"],"reset","JUMP"),
                              (self.row["mission78"],"pose85",None),
                              (self.row["mission78"],"pose85",[float("nan"),0.,0.])]:
            old=obj.get(field)
            obj[field]=bad
            self.assertNotIn("pose",self.atlas.view(self.row,self.point),field)
            obj[field]=old
        self.assertIn("pose",self.atlas.view(self.row,self.point))

    def test_recorded_map_embedded_once_and_old_rows_can_be_replayed(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            self.row["nav50"]["planner_mode56"]="NO_FIX"
            (path/"report").mkdir()
            (path/"report"/"trace.jsonl").write_text((json.dumps(self.row)+"\n")*2)
            finish60(path,self.atlas)
            html=(path/"routes.html").read_text()
            self.assertEqual(html.count('"patrolMap85":'),1)
            self.assertEqual(html.count('"atlas85":'),2)
            self.assertIn('实验室底图',html)
            self.assertNotIn('"actual60":"NO_FIX"',html)


if __name__=="__main__":
    unittest.main()
