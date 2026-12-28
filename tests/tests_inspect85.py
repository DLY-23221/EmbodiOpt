"""Offline inspection fixtures. No model weights or robot connection."""
import json
from pathlib import Path
import sys
import unittest
import unittest.mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from as2_agent.inspection.inspect85 import analyze


def item(x, label="cart", **kw):
    return dict(label=label, box=[x, 15, x+45, 85], confidence=.9, **kw)


def frame(*items, station="CART-C", **kw):
    return dict(dict(station=station, image=None, detections=list(items), covered=True,
                     points=None, pose=None), **kw)


def pair(*items, **kw):
    return [frame(*items, **kw), frame(*items, station="CART-L", **kw)]


def image():
    return np.repeat(np.tile(np.arange(200, dtype=np.uint8), (100, 1))[:, :, None], 3, axis=2)


class Reply:
    def __init__(self, **data):
        self.data = data

    def reply(self, messages, images=None, limit=224, prefix=""):
        return json.dumps(self.data)


class Inventory(unittest.TestCase):
    def visual_visit(self,zone,rows,*,empty=False,covered=True,model=None):
        from as2_agent.inspection.lab85 import decide
        frames=[dict(station=zone+"-C",pose=[4.34,-6.77,-1.03],captured_at=str(i),sensor_time=i+1,
                     image=image()+i,points=np.zeros((12,3))) for i in range(3)]
        review=[dict(covered=covered,occluded=not covered,empty=empty,cabinet_closed=False,
                     objects=[dict(box=b,whole=True) for b in boxes]) for boxes in rows]
        data={"zones":{zone:{"polygon":[[10.,10.],[10.,11.],[11.,11.]]}}}
        with unittest.mock.patch('as2_agent.inspection.inspect85._review',side_effect=review):
            return decide(zone,frames,model or object(),None,data)

    def test_robot_empty_seat_review_keeps_raw_counts(self):
        robots=[[6,10,38,80],[49,10,81,80],[93,10,125,80]]
        extra=robots+[[138,20,170,63]]
        model=unittest.mock.Mock()
        model.reply.side_effect=["ROBOT"]*3+(["ROBOT"]*3+["SEAT","NO"])*2
        result=self.visual_visit("ROBOT",[robots,extra,extra],model=model)
        self.assertEqual((result["status"],result["count"]),("OK",3),result)
        self.assertEqual(result["raw_counts"],[3,4,4])
        self.assertEqual(result["frame_counts"],[3,3,3])
        self.assertEqual([v["count"] for v in result["frames"]],[3,3,3])
        self.assertEqual(result["frames"][1]["boxes"][-1]["local_review"],"EMPTY_SEAT")

    def test_robot_color_on_seat_alone_never_removes_a_robot(self):
        from as2_agent.inspection.inspect85 import _review_robot_boxes
        model=unittest.mock.Mock()
        pic=image()
        pic[15:60,60:100]=(0,210,245)
        for first,second,expected in [("ROBOT","YES","ROBOT"),("SEAT","YES","ROBOT"),
                                      ("SEAT","NO","EMPTY_SEAT"),("SEAT","?","UNSURE")]:
            obj=dict(box=[50,5,110,80],source="QWEN")
            model.reply.side_effect=[first,second]
            _review_robot_boxes(dict(boxes=[obj]),model,pic)
            self.assertGreater(obj["torso_yellow"],.5)
            self.assertEqual(obj["local_review"],expected)

    def test_robot_quantity_does_not_assume_registered_number(self):
        boxes=[[6+46*i,10,38+46*i,80] for i in range(4)]
        for n in (0,1,2,4):
            out=self.visual_visit("ROBOT",[boxes[:n]]*3,empty=n==0)
            self.assertEqual((out["status"],out["count"]),("MISMATCH",n))
            self.assertEqual(out["frame_counts"],[n]*3)
        out=self.visual_visit("ROBOT",[boxes[:2],boxes[:2],boxes[:3]])
        self.assertEqual(out["frame_counts"],[2,2,3])
        self.assertIn("不一致",out["reason"])

    def test_robot_unavailable_closeup_keeps_frame_evidence(self):
        model=unittest.mock.Mock()
        model.reply.side_effect=RuntimeError("inference unavailable")
        out=self.visual_visit("ROBOT",[[[20,10,80,80]]]*3,model=model)
        self.assertEqual(out["frame_counts"],[1,1,1])
        self.assertIsNone(out["count"])
        self.assertIn("机械结构",out["reason"])

    def test_cart_counts_chassis_with_top_rack_cut_and_no_range(self):
        # Two distinct chassis. One touches the top edge throughout.
        rows=[[[22,0,95,67],[117,11,180,68]],[[22,0,95,67],[117,0,192,68]],
              [[22,0,95,67],[117,11,180,68]]]
        result=self.visual_visit("CART",rows)
        self.assertEqual((result["status"],result["count"]),("OK",2),result)
        self.assertTrue(all("range_m" not in e for v in result["frames"] for e in v["boxes"]))

    def test_visual_count_uses_observations_including_explicit_empty(self):
        for zone,n in (("CART",1),("CART",3),("ROBOT",3),("EXT-A",1),("EXT-B",1),("EXT-C",1)):
            boxes=[[5+60*i,15,48+60*i,87] for i in range(n)]
            result=self.visual_visit(zone,[boxes]*3)
            self.assertEqual((result["count"],result["status"]),(n,"MISMATCH" if zone=="CART" else "OK"),result)
        result=self.visual_visit("CART",[[]]*3,empty=True)
        self.assertEqual((result["count"],result["status"]),(0,"MISMATCH"))
        self.assertIsNone(self.visual_visit("CART",[[]]*3)["count"])
        self.assertIsNone(self.visual_visit("CART",[[]]*3,empty=True,covered=False)["count"])

    def test_visual_count_does_not_double_count_or_fill_missing_cart(self):
        a,b=[10,8,70,82],[110,8,190,80]
        for rows in ([[a,b],[a],[a,b]],[[a,[12,8,70,82]]]*3):
            result=self.visual_visit("CART",rows)
            self.assertEqual(result["status"],"UNKNOWN")
            self.assertNotEqual(result["count"],2)

    def test_visual_cart_review_sees_images_and_skips_depth_at_camera_resolution(self):
        from as2_agent.inspection.lab85 import decide
        from PIL import Image
        model=unittest.mock.Mock()
        model.reply.side_effect=['{"objects":[{"bbox_2d":[100,0,395,800]},{"bbox_2d":[555,110,810,860]}]}',
                                 '{"whole":[true,true],"view":"FULL"}']*3
        scene=np.resize(image(),(1080,1920,3))
        frames=[dict(station="CART-C",captured_at=str(i),sensor_time=i+1,
                     image=scene+i,points=np.ones((40,3))) for i in range(3)]
        with unittest.mock.patch("depth43.project_pair",side_effect=AssertionError) as project:
            result=decide("CART",frames,model,None)
        self.assertEqual((result["status"],result["count"]),("OK",2))
        self.assertEqual(model.reply.call_count,6)
        for call in model.reply.call_args_list:
            self.assertIsInstance(call.kwargs["images"][0],Image.Image)
        project.assert_not_called()

    def test_malformed_response_retries_compact_coordinates(self):
        from unittest.mock import Mock
        m=Mock()
        m.reply.side_effect=['{"objects":[{"bbox_2d": [','[[100,80,460,920],[500,80,900,920]]',
                             '{"view":"FULL","whole":[true,true]}']
        result=analyze("CART",[dict(image=image())],model=m)
        self.assertEqual(m.reply.call_count,3)
        self.assertEqual(len(result["frames"][0]["pending"]),2)
        self.assertIsNone(result["count"])

    def test_double_parse_failure_is_explicit(self):
        from unittest.mock import Mock
        m=Mock()
        m.reply.return_value='{"objects":[oops'
        result=analyze("CART",[dict(image=image())],model=m)
        self.assertEqual(result["status"],"UNKNOWN")
        self.assertIn("解析",result["reason"])
        self.assertEqual(m.reply.call_count,2)
    def test_additional_station_does_not_rerun_prior_inference(self):
        from unittest.mock import Mock
        detector=Mock(return_value=[item(5),item(70)])
        frames=[dict(image=image()+i,station="CART-C",covered=True) for i in range(3)]
        cache={}
        analyze("CART",frames[:2],detector=detector,view_cache=cache)
        result=analyze("CART",frames,detector=detector,view_cache=cache)
        self.assertEqual(result["status"],"OK")
        self.assertEqual(detector.call_count,3)
    def check(self, zone, frames, count, status, **kw):
        result = analyze(zone, frames, **kw)
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["count"], result["status"]), (count, status), result)
        return result

    def test_touching_carts_and_duplicate_proposal(self):
        self.check("CART", pair(item(10), item(55), item(11)), 2, "OK")

    def test_one_wide_cart_and_three_carts(self):
        wide = dict(item(15), box=[15, 10, 170, 90])
        self.check("CART", pair(wide), 1, "MISMATCH")
        self.check("CART", pair(item(5), item(51), item(110)), 3, "MISMATCH")
        self.check("CART", pair(wide), 1, "OK", expected=1)

    def test_repeats_are_not_an_independent_recheck(self):
        a = frame(item(30), pose=[0, 0, 0])
        b = frame(item(80), station="CART-R", pose=[0, 0, .45])
        self.check("CART", [a, a, b], 1, "UNKNOWN")

    def test_ambiguous_views_do_not_pass(self):
        items = item(10), item(62)
        for more in (frame(*items, occluded=True), frame(item(10)), frame(*items, covered=False),
                     frame(*items, item(120, partial=True))):
            self.check("CART", [frame(*items), more], 2, "UNKNOWN")
        self.check("CART", pair(*items, covered=False), 2, "UNKNOWN")

    def test_map_disagreement_and_close_neighbours(self):
        a = frame(item(10, map_xy=[2,.1]), item(60, map_xy=[2,-.1]))
        b = frame(item(80, map_xy=[2,-.12]), item(25, map_xy=[2,.12]), station="CART-R")
        self.check("CART", [a,b], 2, "OK")
        b["detections"][0]["map_xy"] = [4, 1]
        self.check("CART", [a,b], 2, "UNKNOWN")

    def test_full_recheck_can_resolve_side_occlusion_only_at_same_positions(self):
        a,b=item(10,map_xy=[2,0]),item(80,map_xy=[2,.9])
        side=frame(a,station="CART-L",covered=False)
        rear=[frame(a,b,captured_at=str(i)) for i in (1,2)]
        self.check("CART",[side,*rear],2,"OK")
        side["detections"]=[item(10,map_xy=[3,2])]
        self.check("CART",[side,*rear],2,"UNKNOWN")

    def test_robots_reflection_self_and_outside(self):
        robots = [item(i,"robot") for i in (5,55,110)]
        extra = [item(160,"robot", **flags) for flags in
                 (dict(reflection=True), dict(self=True), dict(inside=False))]
        result = self.check("ROBOT", pair(*robots, *extra), 3, "OK")
        self.assertEqual(len(result["frames"][0]["outside"]), 1)

    def test_extinguisher_positions_closed_case_and_empty(self):
        self.check("EXT-A", pair(item(8,"灭火器"), item(65,"fire extinguisher")), 2, "MISMATCH")
        self.check("EXT-B", pair(empty=True), 0, "MISMATCH")
        self.check("EXT-B", pair(empty=True, cabinet_closed=True), None, "UNKNOWN")
        self.check("EXT-B", pair(item(30, "fire hydrant")), None, "UNKNOWN")

    def test_three_fresh_frames_at_one_extinguisher_station(self):
        for zone in ("EXT-A", "EXT-B", "EXT-C"):
            views = [dict(image=image()+i, station=zone+"-C", covered=True,
                          captured_at=f"2026-12-24T09:00:0{i}+08:00") for i in range(3)]
            def detect(im):
                return [item(12+int(im[0,0,0]), "fire_extinguisher")]
            self.check(zone, views, 1, "OK", detector=detect)
            self.check(zone, [views[0]]*3, 1, "UNKNOWN", detector=detect)
            frozen = [dict(v, image=image()) for v in views]
            self.check(zone, frozen, 1, "UNKNOWN", detector=detect)
            self.check(zone, views, 2, "UNKNOWN",
                       detector=lambda im: [item(10,"灭火器"), item(70,"灭火器")])
            views[1]["image"] = image()+80
            self.check(zone, views, 1, "UNKNOWN", detector=detect)

    def test_extinguisher_grounding_with_lidar_at_one_station(self):
        from depth43 import TL, ROT
        base = np.array([[2,y,z] for y in np.linspace(-.15,.15,15)
                         for z in np.linspace(-.16,.4,18)])
        points = (base-TL) @ ROT["CAD_Z90"]
        im = np.tile(image(), (11,10,1))[:1080,:1920]
        views = [dict(station="EXT-A-C", image=im+i, pose=[0,0,0], points=points,
                      captured_at=f"2026-12-24T09:00:0{i}") for i in range(3)]
        model = Reply(covered=True, occluded=False, door_closed=True, cabinet_closed=False,
                      objects=[dict(bbox_2d=[480,315,570,630], whole=True, inside=True)])
        self.check("EXT-A", views, 1, "OK", model=model, detector=lambda im: [],
                   polygon=[[1,-1],[3,-1],[3,1],[1,1]])
        model.data["cabinet_closed"] = True
        self.check("EXT-A", views, None, "UNKNOWN", model=model)

    def test_ext_c_foreground_recovery_does_not_override_closed_case(self):
        from unittest.mock import patch
        im=np.tile(image(),(11,10,1))[:1080,:1920]
        model=Reply(covered=True,occluded=False,cabinet_closed=False,
                    objects=[dict(bbox_2d=[480,315,570,630], whole=True)])
        frames=[dict(station="EXT-C-C",image=im+i,captured_at=str(i),
                     sensor_time=i+1,points=np.ones((1,3))) for i in range(3)]
        ok=dict(status="OK",raw_m=2.1)
        bad=dict(status="FOREGROUND")
        with patch('as2_agent.inspection.inspect85._measure',side_effect=[ok,bad,ok]):
            result=self.check("EXT-C",frames,1,"OK",model=model)
            self.assertNotIn("range_m",result["frames"][1]["pending"][0])
        with patch('as2_agent.inspection.inspect85._measure',side_effect=[ok,bad,bad]):
            self.check("EXT-C",frames,1,"UNKNOWN",model=model)
        frames[1]["cabinet_closed"]=True
        with patch('as2_agent.inspection.inspect85._measure',side_effect=[ok,bad,ok]):
            self.check("EXT-C",frames,1,"UNKNOWN",model=model)

    def test_polygon_outside_and_border(self):
        poly = [[0,0],[2,0],[2,2],[0,2]]
        a,b = item(10,map_xy=[.5,.5]), item(60,map_xy=[1.5,.5])
        self.check("CART", pair(a,b,item(120,map_xy=[3,1])), 2, "OK", polygon=poly)
        self.check("CART", pair(a,b,item(120,map_xy=[2.01,1])), 2, "UNKNOWN", polygon=poly)
        self.check("CART", pair(a,b), None, "UNKNOWN", polygon=[[1,2],[3]])

    def test_ambiguous_returns_do_not_confirm_two(self):
        self.check("CART", pair(item(10,map_xy=[2,0]),item(70,map_xy=[2,0])), 2, "UNKNOWN")

    def test_invalid_model_data_does_not_erase_previous_observations(self):
        views = [frame(item(10)), dict(image=image())]
        self.check("CART", views, 1, "UNKNOWN", model=Reply(objects="bad"))

    def test_no_evidence_and_bad_input(self):
        for frames in ([], [{}], pair(), [frame(dict(item(10),box=[2,3,1,5]))],
                       [frame(item(10), detections=None)], pair(dict(item(5), confidence=.1))):
            self.check("CART", frames, None, "UNKNOWN")

    def test_detector_masks_are_private(self):
        mask = np.ones((100,200), np.uint8)
        data = [item(12, _mask=mask), item(65, _mask=mask)]
        frames = [dict(image=image()+i, station=s, covered=True)
                  for i,s in enumerate(("CART-C","CART-L"))]
        self.check("CART", frames, 2, "OK", detector=lambda im: data)
        self.assertIs(data[0]["_mask"], mask)

    def test_grounding_requires_physical_support_and_ignores_reported_count(self):
        model = Reply(covered=True, occluded=False, count=8, objects=[
            dict(bbox_2d=[320, 315, 487, 650], whole=True, inside=True),
            dict(bbox_2d=[505, 315, 680, 650], whole=True, inside=True)])
        im = np.tile(image(), (11,10,1))[:1080,:1920]
        frames = [dict(station=s, image=im+i) for i,s in enumerate(("CART-C","CART-L"))]
        self.check("CART", frames, None, "UNKNOWN", model=model)
        from depth43 import TL, ROT
        # Two fronts at the same range. Work back to raw lidar coordinates.
        base = np.array([[2,y,z] for y in np.linspace(-.8,.8,61)
                         for z in np.linspace(-.12,.42,18)])
        for f in frames:
            f["points"] = (base-TL) @ ROT["CAD_Z90"]
            f["pose"] = [1, 2, 0]
        result = self.check("CART", frames, 2, "OK", model=model)
        self.assertEqual(len(result["frames"][0]["boxes"]), 2)
        self.assertAlmostEqual(result["frames"][0]["boxes"][0]["map_xy"][0], 3, delta=.12)


class StationaryExtinguishers(unittest.TestCase):
    """Manual bursts from the 09:51 field report, with no stored images or cloud."""
    def setUp(self):
        im=np.tile(image(),(11,10,1))[:1080,:1920]
        self.frames=[dict(station="EXT-B-C",image=im+i,captured_at=str(i),
                          sensor_time=i+1,points=np.ones((1,3))) for i in range(3)]
        self.boxes=[[960,421,1064,739],[960,428,1056,741],[960,421,1075,739]]
        self.depths=[dict(status="FOREGROUND",required=12,near_m=n,shared=s,support=k,peak_support=p)
                     for n,s,k,p in [(.590,4085,404,260),(.606,3678,435,303),(.611,4415,510,313)]]

    def inspect(self,zone="EXT-B",**kw):
        from unittest.mock import patch
        reviews=[dict(objects=[dict(box=b,whole=True)],covered=True,occluded=False,
                      cabinet_closed=False) for b in self.boxes]
        for f in self.frames:
            f["station"]=zone+"-C"
        with patch('as2_agent.inspection.inspect85._review',side_effect=reviews),patch('as2_agent.inspection.inspect85._measure',side_effect=self.depths):
            return analyze(zone,self.frames,model=object(),**kw)

    def test_stable_visible_count_never_fabricates_distance(self):
        result=self.inspect()
        self.assertEqual((result["status"],result["count"]),("OK",1))
        self.assertEqual(result["count_source"],"VISUAL_EXT")
        self.assertIn("距离待复核",result["reason"])
        for v in result["frames"]:
            self.assertFalse(v["boxes"])
            self.assertEqual(v["pending"][0]["depth"],"FOREGROUND")
            self.assertNotIn("range_m",v["pending"][0])
            self.assertNotIn("map_xy",v["pending"][0])
        self.assertEqual(self.inspect(expected=2)["status"],"UNKNOWN")
        self.assertEqual(self.inspect("ROBOT")["status"],"UNKNOWN")
        self.assertEqual(self.inspect(polygon=[[0,-1],[4,-1],[4,1],[0,1]])["status"],"UNKNOWN")

    def test_one_wall_flag_cannot_overrule_two_agreeing_ranges(self):
        self.depths[0].update(status="OK",raw_m=1.662,near_m=1.588)
        self.depths[1].update(status="OK",raw_m=1.664,near_m=1.588)
        self.depths[2].update(status="POSSIBLE_WALL",near_m=1.59)
        result=self.inspect("EXT-A")
        self.assertEqual((result["status"],result["count"]),("OK",1))
        self.assertEqual(result["frames"][2]["pending"][0]["depth"],"POSSIBLE_WALL")
        self.depths[1]["raw_m"]=2.1
        self.assertEqual(self.inspect("EXT-A")["status"],"UNKNOWN")
        self.depths[1]["status"]="POSSIBLE_WALL"
        self.assertEqual(self.inspect("EXT-A")["status"],"UNKNOWN")

    def test_missing_conflicting_or_sparse_returns_keep_review(self):
        saved=self.depths[2]
        for bad in [dict(status="POSSIBLE_WALL"),dict(status="NO_CLOUD"),dict(status="SPARSE"),
                    dict(near_m=1.5),dict(peak_support=2),dict(shared=0),dict(support=2)]:
            self.depths[2]=dict(saved,**bad)
            self.assertEqual(self.inspect()["status"],"UNKNOWN",bad)
        self.depths[2]=saved
        self.frames[1]["cabinet_closed"]=True
        self.assertEqual(self.inspect()["status"],"UNKNOWN")
        self.frames[1].update(cabinet_closed=False,sensor_time=1)
        self.assertEqual(self.inspect()["status"],"UNKNOWN")
        self.frames[1]["sensor_time"]=2
        self.boxes[1]=[220,421,320,739]
        self.assertEqual(self.inspect()["status"],"UNKNOWN")


class RearCart(unittest.TestCase):
    # Recorded box positions, synthetic lidar with an isolated nearer return.
    boxes = [[[538,194,960,583],[960,194,1382,583]],
             [[591,194,945,581],[975,194,1329,581]],
             [[536,194,941,585],[960,194,1365,585]]]

    def setUp(self):
        from depth43 import TL, ROT
        im = np.tile(image(), (11,10,1))[:1080,:1920]
        self.frames, self.reviews = [], []
        for i,boxes in enumerate(self.boxes):
            base = [[2,y,z] for y in np.linspace(-1.,1.,90) if abs(y) > .12
                    for z in np.linspace(-.10,.85,40)]
            base.append([1.4,.45,.15])
            if i != 1:
                base.append([1.4,-.35,.15])
            self.frames.append(dict(station="CART-C",image=im+i,captured_at=str(i),
                                    sensor_time=i+1,points=(np.array(base)-TL)@ROT["CAD_Z90"]))
            self.reviews.append(dict(covered=True,occluded=False,
                                     objects=[dict(box=b,whole=True) for b in boxes]))

    def inspect(self, **kwargs):
        from unittest.mock import patch
        with patch('as2_agent.inspection.inspect85._review',side_effect=self.reviews):
            result=analyze("CART",self.frames,model=object(),**kwargs)
        json.dumps(result,allow_nan=False)
        return result

    def test_stable_boxes_count_without_inventing_range(self):
        result=self.inspect()
        self.assertEqual((result["status"],result["count"]),("OK",2))
        self.assertEqual(result["count_source"],"STATIONARY_CART")
        self.assertEqual(result["candidate_count"],2)
        self.assertEqual([len(v["boxes"]) for v in result["frames"]],[0,1,0])
        for v in result["frames"]:
            for p in v["pending"]:
                self.assertEqual(p["depth"],"FOREGROUND")
                self.assertGreater(p["depth_details"]["shared"],20)
                self.assertNotIn("map_xy",p)
                self.assertNotIn("range_m",p)
        self.assertEqual(self.inspect(expected=3)["status"],"UNKNOWN")

    def test_repeated_cloud_or_pixels_and_unconfirmed_visual(self):
        for field in ("image","sensor_time"):
            old=self.frames[2][field]
            self.frames[2][field]=self.frames[1][field]
            self.assertEqual(self.inspect()["status"],"UNKNOWN")
            self.frames[2][field]=old
        self.reviews[0]["occluded"]=True
        self.assertEqual(self.inspect()["status"],"UNKNOWN")
        self.reviews[0]["occluded"]=False
        del self.reviews[1]["objects"][0]["whole"]
        self.assertEqual(self.inspect()["status"],"UNKNOWN")

    def test_overlap_changed_view_or_missing_vehicle(self):
        for bad in ([900,194,1329,581],[1160,194,1514,581]):
            self.reviews[1]["objects"][1]["box"]=bad
            self.assertEqual(self.inspect()["status"],"UNKNOWN")
        self.reviews[1]["objects"].pop()
        self.assertEqual(self.inspect()["status"],"UNKNOWN")

    def test_no_cloud_sparse_cloud_or_map_membership(self):
        self.assertEqual(self.inspect(polygon=[[0,-2],[4,-2],[4,2],[0,2]])["status"],"UNKNOWN")
        self.frames[0]["points"]=self.frames[0]["points"][-4:]
        result=self.inspect()
        self.assertEqual(result["status"],"UNKNOWN")
        self.assertEqual(result["candidate_count"],2)
        self.assertIn("雷达",result["reason"])
        self.assertNotIn("遮挡",result["reason"])
        self.frames[0]["points"]=None
        self.assertEqual(self.inspect()["status"],"UNKNOWN")


class StationaryRobots(unittest.TestCase):
    def setUp(self):
        # Reproduce the range pattern of the 09:30 inspection (237, 243, 248).
        im = np.tile(image(), (11,10,1))[:1080,:1920]
        self.frames=[dict(station="ROBOT-C",image=im+i,captured_at=str(i),
                          sensor_time=i+1,points=np.ones((1,3))) for i in range(3)]
        boxes=[[[497,242,634,588],[787,213,922,592],[1133,234,1373,660]],
               [[497,240,637,588],[785,213,924,591],[1129,233,1375,658]],
               [[497,240,637,588],[785,212,924,591],[1127,233,1380,657]]]
        self.reviews=[dict(covered=True,occluded=False,
                           objects=[dict(box=b,whole=True) for b in row]) for row in boxes]
        self.ranges=[2.836,2.266,1.642,2.838,2.268,None,2.836,2.267,1.640]

    def inspect(self,**kwargs):
        from unittest.mock import patch
        depth=[dict(status="FOREGROUND") if d is None else
               dict(status="OK",raw_m=d,xy_m=[d,0]) for d in self.ranges]
        with patch('as2_agent.inspection.inspect85._review',side_effect=self.reviews), patch('as2_agent.inspection.inspect85._measure',side_effect=depth):
            result=analyze("ROBOT",self.frames,model=object(),**kwargs)
        json.dumps(result,allow_nan=False)
        return result

    def test_single_range_failure_keeps_count_only(self):
        result=self.inspect()
        self.assertEqual((result["status"],result["count"]),("OK",3))
        self.assertEqual(result["count_source"],"STATIONARY_ROBOT")
        self.assertIn("8/9",result["reason"])
        self.assertEqual([v["count"] for v in result["frames"]],[3,2,3])
        self.assertNotIn("range_m",result["frames"][1]["pending"][0])
        self.assertEqual(self.inspect(expected=4)["status"],"UNKNOWN")

    def test_no_cross_zone_or_duplicate_recovery(self):
        self.assertEqual(self.inspect(polygon=[[0,-2],[4,-2],[4,2],[0,2]])["status"],"UNKNOWN")
        self.frames[1]["sensor_time"]=1
        self.assertEqual(self.inspect()["status"],"UNKNOWN")
        self.frames[1]["sensor_time"]=2
        self.frames[1]["image"]=self.frames[0]["image"]
        self.assertEqual(self.inspect()["status"],"UNKNOWN")

    def test_unstable_depth_or_visual_disagreement(self):
        for d in (None,2.20):
            self.ranges[-1]=d
            self.assertEqual(self.inspect()["status"],"UNKNOWN")
        self.ranges[-1]=1.64
        self.reviews[1]["occluded"]=True
        self.assertEqual(self.inspect()["status"],"UNKNOWN")
        self.reviews[1]["occluded"]=False
        obj=self.reviews[1]["objects"][-1]
        obj["whole"]=False
        self.assertEqual(self.inspect()["status"],"UNKNOWN")
        obj.update(whole=True,box=[1420,250,1620,640])
        self.assertEqual(self.inspect()["status"],"UNKNOWN")
        self.reviews[1]["objects"].pop()
        self.assertEqual(self.inspect()["status"],"UNKNOWN")

    def test_robot_prompt_compact_first_and_seated(self):
        from unittest.mock import Mock
        m=Mock()
        m.reply.side_effect=['[[310,200,490,650]]','{"view":"FULL","whole":[true]}']
        r=analyze("ROBOT",[dict(image=image())],model=m)
        self.assertEqual(len(r["frames"][0]["pending"]),1)
        first,second=m.reply.call_args_list
        self.assertEqual(first.kwargs["prefix"],"")
        self.assertIn("坐姿",first.args[0][0]["content"][1]["text"])
        self.assertNotIn("底座可见",second.args[0][0]["content"][1]["text"])


class Room(unittest.TestCase):
    def test_meeting_door_cannot_certify_empty_seats(self):
        def burst(site, door="OPEN", covered=True):
            return [frame(station="MEETING-"+site, lidar_door=door, covered=covered,sensor_time=n+1,
                          captured_at=site+str(n)) for n in range(3)]
        def check(views):
            return analyze("MEETING", views, required_room_views=("MEETING-L","MEETING-R"),
                           switch_state="ON")
        c,l,r=map(burst,"CLR")
        for views in (c, c+l, c+l+[r[0]]*3, c+l+burst("R",covered=False),
                      burst("C","CLOSED")+l+r, burst("C","UNKNOWN")+l+r):
            self.assertEqual(check(views)["people"],"UNKNOWN")
        self.assertEqual(check(c+l+r)["people"],"NOT_SEEN")
        self.assertEqual(check(burst("C",covered=False)+l+r)["people"],"NOT_SEEN")
        person=frame(item(10,"person",inside=True),station="MEETING-L",captured_at="new")
        self.assertEqual(check(c+[person])["people"],"PRESENT")
        self.assertEqual(analyze("MEETING",c)["people"],"NOT_SEEN")

    def test_indoor_prompt_only_requires_assigned_seats(self):
        from unittest.mock import Mock
        for side,sector in (("L","左侧座位区"),("R","右侧座位区")):
            model=Mock()
            model.reply.side_effect=['[]','{"view":"FULL","door":"UNKNOWN","inside":[]}']
            f=dict(self.burst([150])[0],station="MEETING-"+side)
            result=analyze("MEETING",[f],model=model,detector=lambda im:[],
                           required_room_views=("MEETING-L","MEETING-R"))
            prompt=model.reply.call_args.args[0][0]["content"][1]["text"]
            self.assertNotIn("door",prompt)
            self.assertIn(sector,prompt)
            self.assertNotIn("座位全貌",prompt)
            self.assertEqual(result["people"],"UNKNOWN")

    def test_uncertain_door_prevents_negative_not_positive(self):
        from unittest.mock import Mock
        model=Mock()
        model.reply.side_effect=['[[50,150,275,850]]','{"view":"PARTIAL","door":"UNKNOWN","inside":[true]}']
        f=dict(self.burst([150])[0],station="MEETING-L")
        result=analyze("MEETING",[f],model=model,detector=lambda im:[item(10,"person")],
                       required_room_views=("MEETING-L","MEETING-R"))
        self.assertEqual(result["people"],"PRESENT")
        self.assertNotIn("未看清室内",result["reason"])

    def test_unmatched_coat_needs_explicit_local_review(self):
        from unittest.mock import Mock
        frames=self.burst([150]*3)
        for f in frames:
            f["image"]=np.tile(f["image"],(11,10,1))[:1080,:1920]
        box='[[440,359,510,481]]'
        flags='{"view":"FULL","door":"OPEN","inside":[true]}'
        for verdict,expected in [("EMPTY_SEAT","NOT_SEEN"),("PERSON","UNKNOWN"),
                                 ("UNSURE","UNKNOWN"),("not EMPTY_SEAT","UNKNOWN")]:
            model=Mock()
            model.reply.side_effect=[box,flags,verdict]*3
            result=analyze("MEETING",frames,model=model,detector=lambda im:[])
            self.assertEqual(result["people"],expected)
            self.assertEqual(result["light"],"ON")
            self.assertEqual(model.reply.call_count,9)
            self.assertNotIn("inside",model.reply.call_args_list[0].args[0][0]["content"][1]["text"])
            local=model.reply.call_args_list[2].kwargs["images"][0]
            self.assertLess(local.width,960)
            self.assertGreater(local.width,135)
            detail=result["room_samples"][0]["people_evidence"]
            self.assertEqual(detail["empty_seats"],int(verdict=="EMPTY_SEAT"))
            self.assertEqual((detail["yolo"],detail["qwen"]),(0,1))
            self.assertNotIn("box",json.dumps(detail))

    def test_seat_review_does_not_override_a_person_or_hidden_room(self):
        from unittest.mock import Mock
        model=Mock()
        model.reply.side_effect=['[[50,150,275,850]]','{"view":"FULL","door":"OPEN","inside":[true]}']
        result=analyze("MEETING",self.burst([151]),model=model,detector=lambda im:[item(10,"person")])
        self.assertEqual(result["people"],"PRESENT")
        self.assertEqual(model.reply.call_count,2)
        model.reply.side_effect=['[[50,150,275,850]]','{"view":"BLOCKED","door":"CLOSED","inside":[true]}']*3
        result=analyze("MEETING",self.burst([151]*3),model=model,detector=lambda im:[])
        self.assertEqual(result["people"],"UNKNOWN")
        self.assertEqual(model.reply.call_count,8)

    def test_local_person_hit_cannot_be_reported_as_empty_room(self):
        from unittest.mock import Mock
        model=Mock()
        model.reply.side_effect=['[[440,359,510,481]]','{"view":"FULL","door":"OPEN","inside":[true]}']*3
        frames=self.burst([150]*3)
        for f in frames:
            f["image"]=np.tile(f["image"],(11,10,1))[:1080,:1920]
        def detect(im):
            return [] if im.shape[1]==1920 else [item(30,"person")]
        result=analyze("MEETING",frames,model=model,detector=detect)
        self.assertEqual(result["people"],"UNKNOWN")
        self.assertEqual(model.reply.call_count,6)
        self.assertEqual(result["room_samples"][0]["people_evidence"]["local_review"],"PERSON")

    @staticmethod
    def burst(levels):
        return [dict(station="MEETING-C",captured_at=str(i),image=np.uint8(
            image().astype(float)*.2+level-20+i)) for i,level in enumerate(levels)]

    def test_model_door_field_ignored_when_interior_visible(self):
        from unittest.mock import Mock
        model=Mock()
        model.reply.side_effect=['[]','{"view":"FULL","door":"CLOSED","inside":[]}']*3
        result=analyze("MEETING",self.burst([160]*3),model=model,detector=lambda im:[])
        self.assertEqual((result["door"],result["people"]),("UNKNOWN","NOT_SEEN"))
        self.assertEqual(result["light_source"],"AMBIENT_ESTIMATE")
        self.assertEqual(result["light"],"ON")
        self.assertEqual(model.reply.call_args_list[0].kwargs["prefix"],"")
        self.assertTrue(result["frames"][0]["interior_visible"])
        self.assertIn("推测",result["reason"])

    def test_wall_and_unseen_interior_cannot_establish_absence_or_lighting(self):
        from unittest.mock import Mock
        model=Mock()
        model.reply.side_effect=['[]','{"view":"BLOCKED","door":"CLOSED"}']*3
        result=analyze("MEETING",self.burst([160]*3),model=model,detector=lambda im:[])
        self.assertEqual((result["people"],result["light"]),("UNKNOWN","UNKNOWN"))
        self.assertEqual(result["door"],"UNKNOWN")
        self.assertFalse(result["frames"][0]["interior_visible"])

    def test_scene_light_independent_of_ambiguous_person(self):
        model=Reply(covered=True,door_closed=False,occluded=False,objects=[])
        result=analyze("MEETING",self.burst([42]*3),model=model,
                       detector=lambda im:[item(10,"person")])
        self.assertEqual((result["people"],result["light"]),("UNKNOWN","OFF"))
        self.assertEqual(result["light_source"],"AMBIENT_ESTIMATE")
        for levels in ([105]*3,[40,160,160]):
            result=analyze("MEETING",self.burst(levels),model=model,detector=lambda im:[])
            self.assertEqual((result["people"],result["light"]),("NOT_SEEN","UNKNOWN"))
        frozen=self.burst([160])[0]
        result=analyze("MEETING",[frozen]*3,model=model,detector=lambda im:[])
        self.assertEqual(result["light"],"UNKNOWN")

    def test_room_brightness_reference_and_window(self):
        from as2_agent.inspection.room85 import ambient_reference, brightness, estimate
        off,on=[brightness(f["image"]) for f in self.burst([85,125])]
        ref=ambient_reference(off,on)
        self.assertEqual(estimate(off,ref),"OFF")
        self.assertEqual(estimate(on,ref),"ON")
        self.assertEqual(estimate(brightness(self.burst([105])[0]["image"]),ref),"UNKNOWN")
        with self.assertRaises(ValueError):ambient_reference(on,on)
        scene=self.burst([95])[0]["image"]
        scene[:,0:50]=255
        self.assertEqual(estimate(brightness(scene)),"UNKNOWN")

    def test_bright_hall_and_reflective_glass(self):
        from as2_agent.inspection.room85 import ambient_reference, brightness, estimate
        def scene(level,i=0):
            im=np.full((140,240,3),192+i,np.uint8)
            im[20:80,100:160]=level+i
            return im
        dark,lit,glass=[brightness(scene(v)) for v in (52,205,104)]
        self.assertEqual(estimate(glass),"ON")  # old wide view measures the hall
        ref=ambient_reference(dark,lit,closed=glass)
        self.assertEqual(len(ref["cells"]),9)
        def check(level,doors):
            batch=[frame(image=scene(level,i),station="MEETING-C",lidar_door=door,sensor_time=i+1)
                   for i,door in enumerate(doors)]
            return analyze("MEETING",batch,lighting=ref)
        for level,expected in ((52,"OFF"),(205,"ON")):
            out=check(level,["OPEN"]*3)
            self.assertEqual((out["light"],out["people"]),(expected,"NOT_SEEN"))
            self.assertEqual(out["room_samples"][0]["brightness"]["median"],level)
        for doors,state in ((["CLOSED","OPEN","CLOSED"],"UNKNOWN"),(["OPEN"]*3,"OPEN")):
            out=check(104,doors)
            self.assertEqual((out["door"],out["people"],out["light"]),(state,"UNKNOWN","UNKNOWN"))
            self.assertIn("反光",out["reason"])
        self.assertEqual(check(52,["CLOSED"]*3)["light"],"UNKNOWN")
        with self.assertRaises(ValueError):ambient_reference(dark,lit,closed=lit)

    def test_frosted_door_separates_occupancy_from_light(self):
        from as2_agent.inspection.room85 import ambient_reference, brightness
        def scene(level,open_door,offset=0):
            im=np.full((224,384,3),215+offset,np.uint8)
            pane=im[32:128,160:256]
            pane[:]=level
            if open_door:
                pane[::5]=level+40
                pane[2::5]=level-40
            return im
        samples=[brightness(scene(level,opened),features=True)
                 for level,opened in ((55,True),(183,True),(105,False),(183,False))]
        ref=ambient_reference(*samples)
        def run(level,opened,door="OPEN"):
            return analyze("MEETING",[frame(station="MEETING-C",lidar_door=door,sensor_time=i+1,
                           image=scene(level,opened,i)) for i in range(3)],lighting=ref)
        for level,expected in ((105,"OFF"),(183,"ON"),(144,"UNKNOWN")):
            out=run(level,False,"CLOSED")
            self.assertEqual((out["door"],out["people"],out["light"]),("CLOSED","UNKNOWN",expected))
            self.assertEqual(out["status"],"UNKNOWN")
            self.assertFalse(out["room_samples"][0]["interior_visible"])
            if expected!="UNKNOWN":
                self.assertEqual(out["light_source"],"GLASS_CALIBRATED")
        self.assertEqual(run(183,False)["door"],"OPEN")
        self.assertEqual(run(183,False,"UNKNOWN")["door"],"UNKNOWN")
        self.assertEqual(run(183,True)["light"],"ON")
        self.assertEqual(run(183,True,"UNKNOWN")["door"],"UNKNOWN")
        self.assertNotEqual(run(183,True,"CLOSED")["door"],"OPEN")
        with self.assertRaises(ValueError):ambient_reference(*samples[:3],samples[1])
        with self.assertRaises(ValueError):ambient_reference(*samples[:3],samples[2])

    def test_small_or_peripheral_bright_patch_does_not_calibrate_room(self):
        from as2_agent.inspection.room85 import ambient_reference
        dark=np.full((5,8),60)
        for area in (np.s_[1:3,3:5],np.s_[:,:2]):
            lit=dark.copy()
            lit[area]=210
            with self.assertRaises(ValueError):ambient_reference(dict(tiles=dark),dict(tiles=lit))

    def test_camera_failure_cannot_hide_or_manufacture_a_lidar_decision(self):
        broken=[dict(station="MEETING-C",sensor_time=i,door="CLOSED",
                     lidar_door="OPEN",image=np.zeros((80,100,3),np.uint8)) for i in (1,2,3)]
        result=analyze("MEETING",broken)
        self.assertEqual((result["door"],result["door_source"]),("OPEN","LIDAR"))
        self.assertEqual(result["status"],"UNKNOWN")
        self.assertEqual(analyze("MEETING",[broken[0]]*3)["door"],"UNKNOWN")

    def test_door_needs_consistent_explicit_observations(self):
        def view(i,state):
            return frame(image=image()+i,station="MEETING-C",lidar_door=state,sensor_time=i)
        self.assertEqual(analyze("MEETING",[view(1,"OPEN")]*3)["door"],"UNKNOWN")
        self.assertEqual(analyze("MEETING",[view(1,"OPEN"),view(2,"OPEN")])["door"],"OPEN")
        self.assertEqual(analyze("MEETING",[view(1,"OPEN"),view(2,"CLOSED")])["door"],"UNKNOWN")
        result=analyze("MEETING",[view(1,"CLOSED"),view(2,"CLOSED")])
        self.assertEqual((result["door"],result["people"],result["light"]),("CLOSED","UNKNOWN","UNKNOWN"))
    def test_calibrated_lamp(self):
        from as2_agent.inspection.inspect85 import lamp_references
        off=image()
        off[10:30,40:60]=60
        off[10:30,10:30]=60
        on=off.copy()
        on[10:30,10:30]=180
        boxes=([10,10,30,30],[40,10,60,30])
        ref=lamp_references(off,on,*boxes)
        self.room(frame(image=off),"NOT_SEEN","OFF",lighting=ref)
        self.room(frame(image=on),"NOT_SEEN","ON",lighting=ref)
        with self.assertRaises(ValueError):lamp_references(off,off,*boxes)
    def room(self, f, people, light="UNKNOWN", **kw):
        result = analyze("MEETING", [f], **kw)
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["people"], result["light"]), (people, light), result)
        self.assertIsNone(result["count"])
        self.assertEqual(result["status"], "UNKNOWN" if "UNKNOWN" in (people, light) else "OK")

    def test_closed_door_corridor_and_visibility(self):
        self.room(frame(lidar_door="CLOSED"), "UNKNOWN")
        self.room(frame(covered=False), "UNKNOWN")
        self.room(frame(item(5,"person")), "UNKNOWN")
        self.room(frame(item(5,"person",inside=False)), "NOT_SEEN")
        self.room(frame(item(5,"person",inside=True)), "PRESENT")
        self.room(frame(item(5,"person",inside=True), lidar_door="CLOSED"), "UNKNOWN")

    def test_only_matching_room_person_is_confirmed(self):
        model = Reply(covered=True, door_closed=False, occluded=False, light="ON",
                      objects=[dict(bbox_2d=[50,150,275,850], inside=True)])
        f = dict(image=image())
        self.room(f, "PRESENT", model=model, detector=lambda im: [item(10,"person")])
        self.room(f, "UNKNOWN", model=model, detector=lambda im: [])

    def test_lamp_reference_and_bad_exposure(self):
        cfg = dict(lamp=[10,10,30,30], background=[40,10,60,30], off=0., on=.5)
        im = image()
        im[10:30,40:60] = 60
        for level, answer in ((180,"ON"), (60,"OFF"), (100,"UNKNOWN"), (255,"UNKNOWN")):
            im[10:30,10:30] = level
            self.room(frame(image=im), "NOT_SEEN", answer, lighting=cfg)
        self.room(frame(image=np.full_like(im,255)), "UNKNOWN", lighting=cfg)
        self.room(frame(), "NOT_SEEN", "OFF", switch_state="OFF")


if __name__ == "__main__":
    unittest.main()
