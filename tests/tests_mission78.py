"""Active missions through the actual planner and a mock AS2 actuator."""
import math
import sys
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from as2_agent.agent.runner import Agent, parse_action, parse_args
from tests57 import scanframe, settings, sample
from as2_agent.app.drive56 import verified
from as2_agent.navigation.grid50 import rot
from as2_agent.skills.mission78 import Mission, validate_motion


class Missions(unittest.TestCase):
    def test_open_item_command_through_agent_and_detector(self):
        from as2_agent.app.preview50 import parse
        from as2_agent.skills.target82 import configure
        cmd = "去找到红色灭火器，并走到面前拍照"
        label = "open/红色灭火器"
        action = dict(tool="active_approach",target="红色灭火器")
        with tempfile.TemporaryDirectory() as tmp:
            a = Agent(Mock(),tmp,"as2",allow_motion=True)
            a.model.reply.return_value = json.dumps(action)
            a.run_mission = Mock(return_value={"status":"mock"})
            a.ask(cmd)
            a.run_mission.assert_called_once_with(cmd,"approach",label)
        args = ["preview50","--preview","--auto-search","--search-step","--mission",
                "approach","--command",label]
        with patch.object(sys,"argv",args),patch.object(sys.stdin,"isatty",return_value=True):
            self.assertEqual(parse().command,label)
        vision = Mock()
        configure(vision,label,[0])
        self.assertEqual(vision.mission_label,"object")
        self.assertNotIn(0,vision.detector_classes)
        self.assertEqual(Mission(settings(),"approach",label).result()["target"],"红色灭火器")
        self.assertEqual(validate_motion("帮我找工具箱",dict(tool="active_find",target="工具箱")),
                         ("find","open/工具箱"))
        for target in ("灭火器","蓝色灭火器","红色消防栓","红色物品","红色箱子","--live"):
            with self.assertRaises(ValueError):
                validate_motion(cmd,dict(action,target=target))
        with self.assertRaises(ValueError):
            validate_motion("不要去找到红色灭火器并走到面前",action)

    def test_open_item_uses_selected_mask_for_depth(self):
        from concurrent.futures import Future
        from depth43 import TL,ROT
        from as2_agent.skills.target82 import observations
        label = "open/红色灭火器"
        self.m = Mission(settings(),"approach",label)
        review = Future()
        self.m.candidate_review.submit = Mock(return_value=review)
        frame = np.zeros((1080,1920,3),np.uint8)
        frame[220:820,100:510,2] = 210
        frame[240:800,760:1160,2] = 210
        boxes,masks = observations(label,frame,[],[],[])
        self.assertEqual(len(boxes),2)
        raw = (np.array([[1.4,y,z] for y in np.linspace(-.08,.08,7)
                         for z in np.linspace(-.1,.2,8)])-TL)@ROT["CAD_Z90"]
        for _ in range(12):
            self.feed(boxes,masks=masks,points=raw)
            self.assertFalse(any(self.guard.last))
            self.assertIsNone(self.m.first_hit)
        review.set_result(2)
        for _ in range(10):
            self.feed(boxes[::-1],masks=masks[::-1],points=raw)
            if self.m.outcome:
                break
        self.assertEqual(self.m.outcome,"ARRIVED")
        self.assertEqual(self.m.final["verified_by"],"QWEN")
        self.assertAlmostEqual(self.m.final["range_m"],1.4,places=2)
        self.assertEqual(self.m.final["box"],boxes[1]["box"])
        self.assertEqual(self.m.candidate_review.requests,1)

    def test_open_item_no_substitution_on_lock_loss(self):
        from concurrent.futures import Future
        self.m = Mission(settings(),"approach","open/工具箱")
        f = Future()
        f.set_result(1)
        self.m.candidate_review.submit = Mock(return_value=f)
        item = dict(box=[810,240,1110,790],confidence=.86,signature84=[31]*48)
        for _ in range(5):
            self.feed([item])
        self.assertTrue(self.m.first_hit)
        for _ in range(12):
            self.feed([dict(item,signature84=[210]*48)])
            self.assertIsNone(self.m.goal.current)
            self.assertFalse(any(self.guard.last))
        self.assertEqual(self.m.outcome,"OBJECT_LOST")

    def test_landmark_reappearing_box_requires_new_review(self):
        from concurrent.futures import Future
        self.m = Mission(settings(),"find","pillar_front/potted plant")
        first,second = Future(),Future()
        self.m.candidate_review.submit = Mock(side_effect=[first,second])
        plant = dict(box=[855,285,1065,685],confidence=.90)
        self.feed([plant])
        self.feed([])
        first.set_result(1)
        self.feed([plant])
        self.feed([plant])
        self.assertIsNone(self.m.first_hit)
        self.assertEqual(self.m.candidate_review.submit.call_count,2)

    def test_landmark_selection_is_bound_to_current_boxes(self):
        from concurrent.futures import Future
        boxes = [dict(box=[420,260,655,680],confidence=.98),
                 dict(box=[855,285,1065,685],confidence=.82)]
        self.m = Mission(settings(),"find","pillar_front/potted plant")
        answer = Future()
        self.m.candidate_review.submit = Mock(return_value=answer)
        for _ in range(16):
            self.feed(boxes)
            self.assertFalse(any(self.guard.last))
            self.assertIsNone(self.m.first_hit)
        answer.set_result(2)
        for _ in range(6):
            self.feed(boxes[::-1])
        self.assertEqual(self.m.outcome,"FOUND")
        self.assertEqual(self.m.first_hit["box"],boxes[1]["box"])
        self.assertEqual(self.m.candidate_review.submit.call_count,1)

    def test_landmark_negative_and_stale_match_resume_search(self):
        from concurrent.futures import Future
        self.m = Mission(settings(),"approach","pillar_front/potted plant")
        reply = Future()
        self.m.candidate_review.submit = Mock(return_value=reply)
        plant = dict(box=[855,285,1065,685],confidence=.90)
        self.feed([plant])
        reply.set_result(1)
        self.feed([])
        reply = Future()
        reply.set_result(0)
        self.m.candidate_review.submit.return_value = reply
        for _ in range(25):
            self.feed([dict(plant,box=[345,285,555,685])])
            self.assertEqual(self.guard.last[0],0.)
        self.assertIsNone(self.m.first_hit)
        self.assertGreater(self.guard.last[2],0.)

    def test_structured_reference(self):
        action = parse_action('{"tool":"active_approach","target":"绿植","reference":"柱子","relation":"前方"}',
                              allow_active=True)
        self.assertEqual(validate_motion("帮我走到柱子前方的绿植面前",action),
                         ("approach","pillar_front/potted plant"))
        with self.assertRaises(ValueError):
            validate_motion("帮我走到绿植面前",action)
        with self.assertRaises(ValueError):
            validate_motion("帮我走到柱子前方的绿植面前",dict(action,relation="后面"))

    def test_recorded_plant_and_color_commands(self):
        def request(command,target,**kw):
            return validate_motion(command,dict(tool="active_approach",target=target,**kw))
        for sentence in ("帮找到一个柱前的绿植，走到它面前","帮我到找一个柱子前的绿植，并走到它面前"):
            for target in ("柱前的绿植","柱子前的绿植","盆栽","绿植"):
                self.assertEqual(request(sentence,target),("approach","pillar_front/potted plant"))
        self.assertEqual(request("找到绿植走到它面前","绿植"),("approach","potted plant"))
        self.assertEqual(request("帮我找到一个红色走到它面前","红色"),("approach","red:object"))
        self.assertEqual(request("走到绿色的绿植面前","绿色盆栽"),("approach","green:potted plant"))
        for text,target in (("走到红色消防栓面前","红色"),("走到柱子后面的绿植面前","盆栽"),
                            ("走到蓝色的绿植面前","绿植"),("走到绿植面前","柱前的绿植")):
            with self.assertRaises(ValueError):
                request(text,target)

    def test_visual_box_does_not_interrupt_relocation(self):
        self.m = Mission(settings(),"approach","red:object")
        for _ in range(310):
            self.feed(people=1)
            if self.m.scans:
                break
        self.assertIsNone(self.m.outcome)
        self.assertEqual(self.m.stage,"MOVE")
        for _ in range(20):
            self.feed(people=1)
            if self.guard.last[0]>0:
                break
        self.assertEqual(self.m.scans,1)
        self.assertGreater(self.guard.last[0],0.)

    def test_color_requests_use_model_then_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Agent(Mock(),tmp,"as2",allow_motion=True)
            a.run_mission = Mock(return_value={"status":"mock"})
            for command,name,label in (
                    ("帮我找到一个红色的物品，并走到他面前","红色物品","red:object"),
                    ("帮我找到一个红色消防栓，并走到他面前","红色消防栓","red:fire hydrant"),
                    ("走到穿蓝色上衣的人面前","蓝色人","blue:person"),
                    ("找个人并靠近他","人","person"),
                    ("走到背包面前","背包","backpack")):
                a.run_mission.reset_mock()
                a.model.reply.side_effect = [json.dumps(dict(tool="active_approach",target=name))]
                a.ask(command)
                a.run_mission.assert_called_once_with(command,"approach",label)
            a.run_mission.reset_mock()
            cmd = "帮我找到一个红色消防栓，并走到他面前"
            a.model.reply.side_effect = ['{"tool":"done","answer":"当前画面未检测到"}',
                                         '{"tool":"active_approach","target":"红色消防栓"}']
            a.ask(cmd)
            a.run_mission.assert_called_once_with(cmd,"approach","red:fire hydrant")
            for text,target in ((cmd,"红色物品"),(cmd,"消防栓"),("不要靠近穿红衣服的人","红色人"),
                                ("找到红色箱子并走到面前","红色物品"),("走到红色消防栓面前","蓝色消防栓")):
                with self.assertRaises(ValueError):
                    validate_motion(text,dict(tool="active_approach",target=target))

    def test_color_detection_and_search(self):
        from as2_agent.skills.target82 import observations
        frame = np.zeros((1080,1920,3),np.uint8)
        mask = np.zeros(frame.shape[:2],np.uint8)
        mask[300:700,850:1070] = 1
        frame[mask>0] = (0,0,220)
        boxes = [dict(box=[850,300,1070,700],confidence=.84)]
        seen,ms = observations("red:object",frame,[],[],[])
        self.assertEqual(len(seen),1)
        self.assertEqual(ms[0].shape,mask.shape)
        self.assertFalse(observations("red:object",frame,[],[],[(3,mask)])[0])
        self.assertFalse(observations("red:fire hydrant",frame,[],[],[])[0])
        self.assertFalse(observations("blue:fire hydrant",frame,boxes,[mask],[])[0])
        found,ms = observations("red:fire hydrant",frame,boxes,[mask],[])
        self.assertEqual(len(found),1)
        self.m = Mission(settings(),"find","red:fire hydrant")
        for _ in range(24):
            self.feed()
        self.assertGreater(self.guard.last[2],0)
        for _ in range(8):
            self.feed(found,masks=ms)
        self.assertEqual(self.m.outcome,"FOUND")
        self.assertEqual(self.m.result()["target"],"红色消防栓")

    def test_color_cli_and_detector_configuration(self):
        from as2_agent.app.preview50 import parse
        from as2_agent.skills.target82 import configure
        for name,label,cls in (("红色物品","red:object",56),("红色消防栓","red:fire hydrant",10),
                               ("穿蓝色上衣的人","blue:person",0),("背包","backpack",24)):
            args = ["preview50","--preview","--auto-search","--search-step","--mission",
                    "approach","--command",name]
            with patch.object(sys,"argv",args),patch.object(sys.stdin,"isatty",return_value=True):
                a = parse()
            self.assertEqual(a.command,label)
            vision = Mock()
            configure(vision,label,[0])
            self.assertIn(cls,vision.detector_classes)
            self.assertEqual(0 in vision.detector_classes,cls==0)
            self.assertEqual(Mission(settings(),"approach",label).result()["target"],name)

    def test_red_item_with_depth_can_approach(self):
        from depth43 import TL,ROT
        from as2_agent.skills.target82 import observations
        frame = np.zeros((1080,1920,3),np.uint8)
        frame[310:735,818:1102] = (5,10,230)
        boxes,masks = observations("red:object",frame,[],[],[])
        self.m = Mission(settings(),"approach","red:object")
        for _ in range(100):
            cloud = np.array([[1.8-self.xy[0],y,z] for y in np.linspace(-.09,.09,10)
                              for z in np.linspace(-.1,.24,16)])
            self.feed(boxes,masks=masks,points=(cloud-TL)@ROT["CAD_Z90"])
            if self.m.outcome:
                break
        self.assertEqual(self.m.outcome,"ARRIVED",self.row.get("seek57"))
        self.assertTrue(self.m.final_jpeg)
        self.assertAlmostEqual(1.80-self.xy[0],1.50,delta=.05)

    def test_person_approach_uses_same_tracked_person(self):
        from depth43 import TL,ROT
        from as2_agent.skills.target82 import observations
        self.m = Mission(settings(),"approach","blue:person")
        frame = np.zeros((1080,1920,3),np.uint8)
        mask = np.zeros(frame.shape[:2],np.uint8)
        mask[120:900,780:1140] = 1
        boxes = [dict(box=[780,120,1140,900],confidence=.9)]
        frame[130:225,780:1140] = (240,0,0)
        self.assertFalse(observations("blue:person",frame,boxes,[mask],[(5,mask)])[0])
        frame[300:475,780:1140] = (240,0,0)
        batch = np.stack([mask])
        def person(tid):
            # Detector and tracker independently index the same batch of masks.
            obs,ms = observations("blue:person",frame,boxes,[batch[0]],[(tid,batch[0])])
            self.assertEqual(len(obs),1)
            points = np.array([[1.92-self.xy[0],y,z] for y in np.linspace(-.15,.15,15)
                               for z in np.linspace(-.1,.65,24)])
            self.feed(obs,people=1,masks=ms,pedestrians=[(tid,mask)],points=(points-TL)@ROT["CAD_Z90"])
        for _ in range(20):
            person(5)
        self.assertGreater(self.guard.last[0],0.,self.row.get("seek57"))
        person(6)
        self.assertFalse(any(self.guard.last))
        self.assertIsNone(self.row["mission78"]["best"])
        for _ in range(85):
            person(5)
            if self.m.outcome:
                break
        self.assertEqual(self.m.outcome,"ARRIVED",self.row["mission78"])
        self.assertGreater(self.m.final["range_m"],1.30)

    def test_spoken_search_and_photo(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Mock()
            a = Agent(model,tmp,"as2",allow_motion=True)
            a.run_mission = Mock(return_value={"status":"mock"})
            a.call = Mock(side_effect=AssertionError("must not take a separate snapshot"))
            model.reply.return_value = '{"tool":"active_find","target":"椅子"}'
            for cmd in ("、帮我找到一把椅子，拍照","帮我找到一把椅子，并 拍照",
                        "麻烦你，找把椅子；顺便拍张照！", "找一把椅子、把它放在画面中央拍照"):
                with self.subTest(cmd=cmd):
                    a.run_mission.reset_mock()
                    a.ask(cmd)
                    a.run_mission.assert_called_once_with(cmd,"find","chair")
            for cmd in ("帮我找把椅子、背包", "找椅子；不要动", "、如果看到椅子就找它"):
                a.run_mission.reset_mock()
                self.assertEqual(a.ask(cmd)["status"],"stopped")
                a.run_mission.assert_not_called()

    def test_semantic_review_of_unfamiliar_phrasing(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Mock()
            a = Agent(model,tmp,"as2",allow_motion=True)
            a.history = ["上轮任务是走到椅子面前"]
            a.run_mission = Mock(return_value={"status":"mock"})
            cmd = "麻烦四下瞧瞧哪儿有把椅子，给它来张特写"
            for decision in ("none","approach","find"):
                model.reply.side_effect = ['{"tool":"active_find","target":"椅子"}',json.dumps({"intent":decision,"target":"椅子"})]
                a.ask(cmd)
                if decision == "find":
                    a.run_mission.assert_called_once_with(cmd,"find","chair")
                else:
                    a.run_mission.assert_not_called()
                review = model.reply.call_args.args[0]
                self.assertEqual(review[-1]["content"],cmd)
                self.assertNotIn("上轮任务",str(review))

    def test_operator_text_only(self):
        find = dict(tool="active_find",target="椅子")
        patrol = dict(tool="active_patrol",target="人")
        self.assertEqual(validate_motion("主动寻找椅子。",find), ("find","chair"))
        for cmd in ("主动寻把椅子", "主动寻找一 把椅子", "主动寻找一把椅子",
                    "请帮我主动找一下 1 把 办公椅", "主动寻找一　把椅子"):
            with self.subTest(cmd=cmd):
                self.assertEqual(validate_motion(cmd,find), ("find", "chair"))
        self.assertEqual(validate_motion("主动寻找一台笔记本电脑",dict(find,target="笔记本电脑")), ("find","laptop"))
        self.assertEqual(validate_motion("主动寻找 cell phone",dict(find,target="手机")), ("find","cell phone"))
        self.assertEqual(validate_motion("自主巡检有没有人",patrol), ("patrol","person"))
        self.assertEqual(validate_motion("找椅子",find), ("find","chair"))
        approach = dict(find,tool="active_approach")
        for command in ("帮我找到一把椅子并走到椅子面前", "先找椅子，然后走到它面前拍照", "靠近那把椅子"):
            self.assertEqual(validate_motion(command,approach), ("approach","chair"))
            with self.assertRaises(ValueError):
                validate_motion(command,find)
        for command in ("找椅子","找到椅子，不要走过去","走到桌子前","走到椅子前再去找背包","你能走近椅子吗？"):
            with self.assertRaises(ValueError):
                validate_motion(command,approach)
        with self.assertRaises(ValueError):
            validate_motion("你能走近椅子吗？",approach,lambda *args: True)
        for command in ("原地找椅子","不要主动寻找椅子","如果有人就自主巡检","上次自主巡检", "先观察，再自主巡检"):
            with self.subTest(command=command), self.assertRaises(ValueError):
                validate_motion(command, patrol if "巡检" in command else find)
        for cmd in ("主动寻找蓝色椅子", "主动寻一把", "主动寻找两把椅子",
                    "主动寻找椅子再转身", "主动寻找椅子，别动", "主动寻找一把椅子吗"):
            with self.subTest(cmd=cmd), self.assertRaises(ValueError):
                validate_motion(cmd,find)
        for action in (dict(find,target="背包"),dict(find,tool="active_patrol")):
            with self.assertRaises(ValueError):
                validate_motion("主动寻找椅子",action)
        with self.assertRaises(ValueError):
            parse_action('{"tool":"active_find","target":"椅子","speed":1}',allow_active=True)
        with self.assertRaises(ValueError):
            parse_action('{"tool":"active_find","target":"椅子"}')
        self.assertFalse(parse_args([]).allow_motion)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            parse_args(["--source","latest","--allow-motion"])

    def setUp(self):
        from tests50 import Integration56 as Harness
        self.h = Harness()
        self.h.setUp()
        self.guard = self.h.guard
        self.guard.scan_enabled = self.guard.step57 = True
        self.m = Mission(settings(),"patrol","chair")
        self.xy = np.zeros(2)
        self.yaw = 0.
        self.i = 0

    def feed(self, boxes=(), people=0, obstacle=None, configure=None, **kwargs):
        self.i += 1
        yaw = math.remainder(self.yaw,math.tau)
        row, world = scanframe(self.i,yaw,"LOST")
        world.points64=np.empty((0,5),np.int32)
        row["detector_count"] = people
        row["strips57"] = dict(front=dict(clear=True))
        world.diag["odom30"] = row["path"]["odom30"] = [*self.xy,yaw]
        if obstacle is not None:
            from path6 import MID
            point = (np.array(obstacle)-self.xy) @ rot(yaw)
            cell = np.rint(point/.05).astype(int)
            world.occupied[tuple(cell+MID)] = True
            cells = [cell.tolist()]
            row["map17"].update(occ=cells,weak=[],drops=[])
            world.diag["evidence19"].update(confirmed=cells,clusters=[
                dict(decision="CONFIRMED",points=350,count=10,cells=cells,
                     centre_mm=[*(point*1000).astype(int).tolist(),300],kind42="BULK",sign=1)])
        g = self.guard
        world.twist = row["path"]["twist"] = list(g.last)
        if configure:
            configure(row,world)
        row["applied57"] = g.last[0]
        self.m.observe(row,boxes,b"jpg",**kwargs)
        self.row = row
        p = self.h.controller.step(row,world,search=self.m)
        self.m.constrain(row,p)
        self.h.t += .1
        p["t"] = self.h.t-.04
        feedback = sample(self.h.t,speed=math.hypot(*g.last[:2]),w=g.last[2])
        feedback.update(position=[*self.xy.tolist(),0.],heading=yaw)
        g.state(feedback)
        if self.h.t-g.service.checked > .7:
            g.service.refresh("follow")
        g.view(p)
        g.auto_start(lambda:None,lambda:False)
        g.tick()
        self.assertIsNone(g.fault)
        if p["valid"]:
            self.assertIn(p["action57"],("SCAN","BYPASS","APPROACH","SIDESTEP","BACKUP"))
            self.assertTrue(verified(p,auto_search=True,max_forward=g.max_forward))
            self.assertFalse(verified(p))
        self.xy += rot(yaw)@np.asarray(g.last[:2])*.1
        self.yaw += g.last[2]*.1
        return p

    def test_find_stops_before_second_observation(self):
        self.m = Mission(settings(),"find","chair")
        for _ in range(25):
            self.feed()
        self.assertGreater(self.guard.last[2],0)
        box = dict(box=[1300,200,1540,780],confidence=.84)
        self.assertFalse(self.feed([box])["valid"])
        self.assertIsNone(self.m.outcome)
        for _ in range(8):
            self.feed([box])
        self.assertIsNone(self.m.outcome)
        self.assertLess(self.guard.last[2],0)
        for x in range(1250,809,-40):
            self.feed([dict(box=[x,200,x+240,780],confidence=.85)])
        for _ in range(6):
            self.feed([dict(box=[840,200,1080,780],confidence=.85)])
        self.assertEqual(self.m.outcome,"FOUND")
        self.assertEqual(self.m.result()["final"]["position"],"中间")
        self.assertEqual(self.m.result()["first"]["position"],"右侧")
        self.assertFalse(any(self.guard.last))

    def test_two_stations(self):
        for _ in range(650):
            self.feed()
            if self.m.outcome:
                break
        self.assertEqual(self.m.outcome,"COMPLETE",self.m.result())
        self.assertGreater(self.xy[0],.55)
        self.assertLess(self.xy[0],.85)
        self.assertGreater(self.yaw,12.)
        self.assertFalse(any(self.guard.last))

    def test_scan_without_current_lidar_proof_is_rejected(self):
        self.m = Mission(settings(),"find","chair")
        for _ in range(16):
            p=self.feed(people=2)
        self.assertTrue(p["valid"])
        self.assertEqual(p["action57"],"SCAN")
        self.assertEqual(p["proof57"]["mission80"]["mode"],"scan")
        del p["proof57"]["mission80"]
        self.assertFalse(verified(p,auto_search=True))

    def test_patrol_can_relocate_with_a_visual_detection(self):
        for _ in range(360):
            self.feed(people=1)
            if self.m.outcome:
                break
        self.assertNotEqual(self.m.outcome,"PERSON_UNRESOLVED")
        self.assertEqual(self.m.scans,1)
        self.assertGreater(np.linalg.norm(self.xy),.3)

    def test_relocation_stops_on_confirmed_obstacle_only(self):
        for _ in range(310):
            self.feed()
            if self.guard.last[0] > 0:
                break
        self.assertGreater(self.guard.last[0],0.)
        self.assertTrue(self.feed(people=1)["valid"])
        self.assertTrue(self.feed(configure=self.front_lidar)["valid"])
        self.assertFalse(self.feed(obstacle=self.in_front(.54))["valid"])
        self.assertFalse(any(self.guard.last))
        self.assertEqual(self.m.outcome,"BYPASS_BLOCKED")

    @staticmethod
    def front_lidar(row,world):
        world.points64=np.array([[540,0,z,z+350,1] for z in range(-60,240,15)],np.int32)

    def in_front(self, distance):
        return self.xy + rot(self.yaw)[:,0]*distance

    def test_dispatch_and_child_options(self):
        from as2_agent.app.preview50 import parse
        with tempfile.TemporaryDirectory() as tmp, patch('as2_agent.agent.runner.ROOT',Path(tmp)), \
             patch.object(sys.stdin,"isatty",return_value=True), patch.dict(os.environ,DISPLAY=":0",DASHSCOPE_API_KEY=""):
            def child(cmd,cwd):
                with patch.object(sys,"argv",cmd[1:]), patch("getpass.getpass",side_effect=AssertionError()):
                    a = parse()
                self.assertEqual(a.command,"chair")
                self.assertEqual(a.live,live)
                self.assertEqual(a.auto_follow,live)
                self.assertTrue(a.auto_search and a.search_step and a.no_qwen_recover)
                self.assertFalse(a.allow_reverse or a.allow_sidestep)
                folder = Path(tmp)/"runs"/("AS2_R6_63_mission_"+a.mission_id)
                (folder/"report").mkdir(parents=True)
                (folder/"report/summary.json").write_text(json.dumps(dict(preview=a.preview,
                    mission78=dict(kind=a.mission,target="椅子",outcome="CANCELLED",first=None,scans=0,leg_m=0.))))
                return Mock(returncode=0)
            model = Mock()
            model.reply.return_value = '{"tool":"active_find","target":"椅子"}'
            for live in (False, True):
                agent = Agent(model, Path(tmp)/str(live),"as2",allow_motion=live,motion_preview=not live)
                for cmd in ("主动寻找椅子", "主动寻把椅子", "主动寻找一 把椅子","请你转一圈帮我找一把椅子"):
                    with patch('as2_agent.agent.runner.subprocess.run',side_effect=child) as run:
                        r = agent.ask(cmd)
                        self.assertIn(cmd,model.reply.call_args.args[0][1]["content"])
                        self.assertIn("active_find",model.reply.call_args.args[0][0]["content"])
                        run.assert_called_once()
                        self.assertEqual(r["steps"][0]["action"]["tool"], "active_find")
                        self.assertIn("取消", r["answer"])
                        self.assertEqual(r["status"],"stopped")
                with patch('as2_agent.agent.runner.subprocess.run') as run:
                    for cmd in ("主动搜背包", "主动寻把红色椅子", "主动寻找一把椅子，别动","只看画面找椅子"):
                        r = agent.ask(cmd)
                        self.assertEqual(r["status"], "stopped")
                        self.assertNotIn("请输入", r["answer"])
                        self.assertNotIn("例如", r["answer"])
                    run.assert_not_called()
            with patch('as2_agent.agent.runner.subprocess.run') as run:
                Agent(model,Path(tmp)/"off","as2").ask("主动寻找椅子")
                run.assert_not_called()

    def test_model_selects_mission_or_stops_without_silent_read_only_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Mock()
            agent = Agent(model,Path(tmp),"as2",allow_motion=True)
            agent.run_mission = Mock(return_value={"status":"mock"})
            agent.video.scan = Mock(side_effect=AssertionError("unexpected read-only sampling"))
            model.reply.side_effect = ['{"tool":"find","target":"椅子"}',
                                       '{"tool":"active_find","target":"椅子"}']
            agent.ask("主动寻把椅子")
            agent.run_mission.assert_called_once_with("主动寻把椅子","find","chair")
            agent.run_mission.reset_mock()
            model.reply.side_effect = ['{"tool":"find","target":"椅子"}']*2
            self.assertEqual(agent.ask("主动寻找一 把椅子")["status"],"stopped")
            agent.run_mission.assert_not_called()
            model.reply.side_effect = ['{"tool":"done","answer":"无法执行"}']
            agent.ask("主动寻找椅子")
            agent.run_mission.assert_not_called()

    def test_passive_misreading_of_colloquial_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Mock()
            a = Agent(model,tmp,"as2",allow_motion=True)
            cmd = "麻烦四下瞧瞧哪儿有把椅子，给它拍张照"
            a.run_mission = Mock(return_value={"status":"mock"})
            a.call = Mock(side_effect=AssertionError("premature sampling"))
            model.reply.side_effect = ['{"tool":"find","target":"椅子"}',
                                       '{"intent":"find","target":"椅子"}',
                                       '{"tool":"active_find","target":"椅子"}']
            a.ask(cmd)
            a.run_mission.assert_called_once_with(cmd,"find","chair")

    def test_capture_to_cancel(self):
        from as2_agent.app.preview50 import Tap, parse
        import cv2
        args = "--live --auto-follow --auto-search --search-step --mission find --command 椅子".split()
        with patch.object(sys,"argv",["preview50",*args]), patch.object(sys.stdin,"isatty",return_value=True), \
                patch.dict(os.environ,DISPLAY=":0"), patch('as2_agent.app.preview50.Window'), tempfile.TemporaryDirectory() as tmp:
            a = parse()
            vision = Mock(return_value=[], n_detected=0, segments=[],
                          mission_boxes=[dict(box=[840,400,1080,700],confidence=.85)],
                          last_yolo_ms=1.,last_reid_ms=0.,last_mot_ms=0.)
            panel = Mock(screen={},displayed=None)
            panel.push.return_value = dict(why="WAIT")
            tap = Tap(a,settings(),vision,None,panel,io.StringIO(),Path(tmp))
            tap.window = None
            tap.input = lambda: None
            image = cv2.imencode(".jpg",np.zeros((1080,1920,3),np.uint8))[1].tobytes()
            start = time.monotonic()-1.4
            try:
                for k in range(1,16):
                    t = time.monotonic()-.02
                    pair = k,t,t,k*10**8,image,b"cdr"
                    _, world = scanframe(k)
                    world.points64 = np.empty((0,5),np.int32)
                    world.diag["evidence19"].update(max_points=0,clusters=[])
                    with patch('as2_agent.app.preview50.latest',return_value=pair),patch.object(tap.perception,"frame",return_value=world):
                        tap.poll({},start,start+120.)
                    if tap.done:
                        break
                self.assertEqual(tap.mission.outcome,"FOUND")
                self.assertTrue(tap.done)
                panel.cancel.assert_called_once()
                self.assertGreaterEqual(panel.push.call_count,3)
                for call in panel.push.call_args_list:
                    self.assertFalse(any(call.args[0]["cmd"]))
                tap.action("r")
                panel.send.assert_not_called()
            finally:
                tap.close47()

    def chair(self, depth=True, distance=1.85, **kw):
        from depth43 import TL,ROT
        x = distance-self.xy[0]
        base = np.array([[x,y,z] for y in np.linspace(-.08,.08,7) for z in np.linspace(-.1,.2,8)])
        mask = np.zeros((1080,1920),np.uint8)
        scale = min(1.,1.85/x)
        top,bottom = round(515-250*scale),round(515+265*scale)
        left,right = round(960-200*scale),round(960+200*scale)
        mask[top:bottom,left:right] = 1
        boxes = [dict(box=[left,top,right,bottom],confidence=.83)]
        return self.feed(boxes,masks=[mask],points=(base-TL)@ROT["CAD_Z90"] if depth else None,**kw)

    def test_attached_surface_is_photo_only_evidence(self):
        from depth43 import TL,ROT
        self.m = Mission(settings(),"approach","potted plant")
        mask = np.zeros((1080,1920),np.uint8)
        mask[150:700,760:1160] = 1
        boxes = [dict(box=[760,150,1160,700],confidence=.85)]
        body = [[1.32,y,z] for y in np.linspace(-.13,.13,40) for z in np.linspace(-.05,.40,40)]
        for end in (1.22,1.32):
            # Both fall in the same depth layer. Only the second touches the body in 3D.
            stem = [[x,y,.32] for x in np.arange(1.12,end,.008) for y in np.linspace(-.025,.025,6)]
            raw = (np.asarray(body+stem)-TL)@ROT["CAD_Z90"]
            for _ in range(18):
                self.feed(boxes,masks=[mask],points=raw)
                self.assertFalse(any(self.guard.last))
                self.assertIsNone(self.m.goal.range_m)
                if self.m.outcome:
                    break
            if end==1.22:
                self.assertIsNone(self.m.outcome)
                self.assertEqual(self.m.goal.depth["status"],"FOREGROUND")
        self.assertEqual(self.m.outcome,"ARRIVED")
        self.assertEqual(self.m.final["range_source"],"CONNECTED")
        self.assertAlmostEqual(self.m.final["range_m"],1.32,places=2)
        self.assertAlmostEqual(self.m.goal.depth["near_m"],1.12,places=2)
        self.assertEqual(self.m.final_jpeg,b"jpg")

    def test_map_photo_requires_fresh_unobstructed_prior(self):
        from types import SimpleNamespace
        from as2_agent.skills.object79 import ObjectGoal
        goal = ObjectGoal()
        goal.current = dict(box=[830,200,1090,750])
        goal.confirmed_at = 1.
        goal.confirmed_target = np.array([1.60,0.])
        goal.depth = dict(status="SPARSE")
        pose = np.array([.25,0.,0.])
        scene = SimpleNamespace(relative=lambda p:p,local=lambda p,q:p-q[:2],hits=np.array([[1.35,0.]]))
        distance,source = goal.photo_fix(2.,scene,pose,{})
        self.assertEqual(source,"MAP_ONLY")
        self.assertAlmostEqual(distance,1.35)
        self.assertIsNone(goal.range_m)
        self.assertEqual(goal.photo_fix(3.1,scene,pose,{}),(None,None))
        goal.depth = dict(status="FOREGROUND")
        self.assertEqual(goal.photo_fix(2.,scene,pose,{}),(None,None))
        goal.depth = dict(status="SPARSE")
        scene.hits = np.array([[.6,0.],[1.35,0.]])
        self.assertEqual(goal.photo_fix(2.,scene,pose,{}),(None,None))
        goal.depth = dict(status="ATTACHED_SURFACE",photo_xy_m=[1.35,0.])
        for t in (1.8,1.9,2.):
            goal.locate(t,pose)
        self.assertEqual(goal.photo_fix(2.,scene,pose,{}),(None,None))
        scene.hits = scene.hits[1:]
        self.assertEqual(goal.photo_fix(2.,scene,pose,{})[1],"CONNECTED_MAP")
        goal.update(2.1,None,None,None)
        self.assertFalse(goal.photo_samples)

    def test_photo_band_while_translation_blocked(self):
        self.m = Mission(settings(),"approach","chair")
        for _ in range(20):
            self.chair(distance=1.46,people=1)
            self.assertFalse(any(self.guard.last))
            if self.m.outcome:
                break
        self.assertEqual(self.m.outcome,"ARRIVED")
        self.assertEqual(self.m.final["range_source"],"DIRECT")
        self.assertEqual(self.m.goal.still,3)

    def test_too_close_photo_never_backs_up_or_claims_arrival(self):
        self.m = Mission(settings(),"approach","chair")
        for _ in range(20):
            self.chair(distance=1.05)
            self.assertFalse(any(self.guard.last))
            if self.m.outcome:
                break
        self.assertEqual(self.m.outcome,"PHOTO_ONLY")
        self.assertEqual(self.m.final_jpeg,b"jpg")

    def test_layered_chair(self):
        from depth43 import TL,ROT
        from as2_agent.skills.object79 import surface
        mask = np.zeros((1080,1920),np.uint8)
        mask[361:598,835:1022] = 1
        chair = np.array([[2.2,y,z] for y in np.linspace(-.02,.28,12) for z in np.linspace(.02,.42,13)])
        def distance(points):
            return surface((points-TL)@ROT["CAD_Z90"],mask)
        self.assertIsNone(distance(np.vstack((chair,[1.4,.1,.15]))))
        value = distance(np.vstack((chair,[3.8,.1,.22])))
        self.assertIsNotNone(value)
        self.assertAlmostEqual(value,2.2,places=2)
        # Only a small distant patch through a large open mask is not a chair fix.
        self.assertIsNone(distance(chair+[1.6,0.,0.]))
        wall = np.array([[3.8,y,z] for y in np.linspace(-1.5,1.7,100) for z in np.linspace(.02,.65,20)])
        self.assertIsNone(distance(wall))

    def test_recorded_chair_near_surface(self):
        from as2_agent.skills.object79 import ObjectGoal
        root = Path(__file__).resolve().parents[1]/"runs"/"AS2_R6_63_mission_b8627321797746099d43fe7975cc298e"
        if not root.exists():
            self.skipTest("Local chair point-cloud recording not installed")
        goal = ObjectGoal()
        for name,seq,expected in (("ok",27,2.067),("failure",28,2.033),("failure_retry",34,2.030)):
            with self.subTest(seq=seq),np.load(root/f"chair_{name}.npz",allow_pickle=False) as data:
                self.assertEqual(int(data["seq"]),seq)
                l,t,r,b = data["box"].tolist()
                mask = np.zeros((1080,1920),np.uint8)
                mask[t:b,l:r] = data["mask"]
                projected = (None,data["xyz"],data["uv"],data["alt"])
                goal.update(seq*.1,dict(box=[l,t,r,b]),projected,mask)
                self.assertEqual(goal.depth["status"],"OK",goal.depth)
                self.assertAlmostEqual(goal.range_m,expected,delta=.025)
                self.assertLess(goal.depth["span_m"],.26)
                self.assertGreater(goal.depth["support"],400)
                if seq==28:
                    self.assertEqual(goal.ranges,2)
                if seq==34:
                    self.assertEqual(goal.ranges,1)

    def test_linked_depth_tail_and_sparse_foreground(self):
        from depth43 import TL,ROT
        from as2_agent.skills.object79 import surface
        mask = np.zeros((1080,1920),np.uint8)
        mask[345:620,815:1030] = 1
        chair = [[2.06,y,z] for y in np.linspace(-.04,.28,14) for z in np.linspace(.02,.4,12)]
        tail = [[d,.12,.22] for d in np.arange(2.1,3.55,.01)]
        for count in (1,6):
            cloud = np.array(chair+tail*count)
            self.assertAlmostEqual(surface((cloud-TL)@ROT["CAD_Z90"],mask),2.06,delta=.03)
        # Point chain bridges a sparse nearer return to the dense surface.
        front = [[d,.12,.22] for d in np.arange(1.5,2.06,.1)]
        self.assertIsNone(surface((np.array(front+chair)-TL)@ROT["CAD_Z90"],mask))

    def test_chair_rejects_compact_clutter_and_one_view_occluder(self):
        from as2_agent.skills.object79 import measure
        mask = np.zeros((1080,1920),np.uint8)
        mask[310:715,780:1160] = 1
        chair = np.array([[2.15,y,z] for y in np.linspace(-.18,.18,12)
                          for z in np.linspace(.0,.36,10)])
        pixels = np.array([[900+12*i,430+14*j] for i in range(12) for j in range(10)])
        # An independent small foreground blob does not explain the visual mask.
        small = np.array([[1.4,y,z] for y in np.linspace(-.032,.032,7) for z in np.linspace(0,.09,6)])
        uv = np.vstack(([[960+4*i,485+8*j] for i in range(7) for j in range(6)],pixels))
        data = measure((None,np.vstack((small,chair)),uv,uv),mask)
        self.assertNotIn("raw_m",data)
        data = measure((None,np.vstack(([1.4,0,.1],chair)),np.vstack(([790,440],pixels)),
                        np.vstack(([760,440],pixels))),mask)
        self.assertEqual(data["status"],"NEARER_PROJECTION")

    def test_chair_review_is_evidence_only(self):
        import cv2
        from as2_agent.skills.chair_review81 import review
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = root/"chair_failure.npz"
            cv2.imwrite(str(name.with_suffix(".jpg")),np.full((1080,1920,3),110,np.uint8))
            points = np.array([[2.,y,z] for y in np.linspace(-.10,.10,8)
                               for z in np.linspace(-.1,.15,6)])
            uv = np.array([[940+5*i,427+10*j] for i in range(8) for j in range(6)])
            np.savez(name,seq=28,box=[890,380,1050,510],mask=np.ones((130,160),np.uint8),
                     xyz=points,uv=uv,alt=uv)
            model = Mock()
            model.reply.return_value = "CHAIR"
            data = review(name,root/"overlay.jpg",model)
            self.assertEqual(data["verdict"],"CHAIR")
            self.assertEqual(data["seq"],28)
            self.assertTrue((root/"overlay.jpg").exists())
            images = model.reply.call_args.kwargs["images"]
            self.assertEqual(len(images),2)
            self.assertFalse(np.array_equal(np.asarray(images[0]),np.asarray(images[1])))
            for answer,expected in (("BACKGROUND","BACKGROUND"),("CHAIR and drive","UNCERTAIN")):
                model.reply.return_value = answer
                result = review(name,root/"overlay.jpg",model)
                self.assertEqual(result["verdict"],expected)
                self.assertEqual(result["depth"],data["depth"])
            model.reply.side_effect = RuntimeError("no CUDA")
            self.assertEqual(review(name,root/"overlay.jpg",model)["verdict"],"UNAVAILABLE")

    def test_recover_no_depth(self):
        self.m = Mission(settings(),"approach","chair")
        rotated = False
        for _ in range(140):
            self.chair(depth=False)
            self.assertEqual(self.guard.last[0],0.)
            rotated |= bool(self.guard.last[2])
            if self.m.outcome:
                break
        self.assertTrue(rotated)
        self.assertEqual(self.m.outcome,"RANGE_UNRESOLVED")
        self.assertEqual(self.m.result()["approach_m"],0.)
        self.assertEqual(self.row["mission78"]["depth"]["status"],"NO_CLOUD")
        self.assertIsNone(self.m.centered_photo["range_m"])
        self.assertIn("map_check",self.row["mission78"])

    def side_approach(self,box=(0,340,34,594),score=.42,distance=2.6,extra=(),hole=False,obstacle=None):
        from depth43 import TL,ROT
        chair = [[1.95-self.xy[0],a,h] for a in np.linspace(-.08,.08,7) for h in np.linspace(-.1,.2,8)]
        points = np.array(chair+list(extra))
        if distance:
            a = np.deg2rad(np.arange(.5,89,.5))
            if hole:
                a = a[(a<np.deg2rad(47))|(a>np.deg2rad(56))]
            rays = np.array([[distance*np.cos(t),distance*np.sin(t),s*distance]
                             for t in a for s in (-.09,-.04,.04,.09)])
            points = np.vstack((points,rays+TL))
        mask = np.zeros((1080,1920),np.uint8)
        mask[265:780,820:1140] = 1
        pm = np.zeros_like(mask)
        l,t,r,b = box
        pm[t:b,l:r] = 1
        return self.feed([dict(box=[820,265,1140,780],confidence=.89)],people=1,
            masks=[mask],points=(points-TL)@ROT["CAD_Z90"],pedestrians=[(None,pm)],
            person_info=[dict(box=list(box),confidence=score)],obstacle=obstacle)

    def test_unrelated_boxes_do_not_control_approach_at_any_confidence(self):
        self.m = Mission(settings(),"approach","chair")
        for _ in range(15):
            self.chair()
        for score in (.2999,.30,.60,.6999,.70,.99):
            p = self.side_approach(score=score,hole=True)
            self.assertGreater(self.guard.last[0],0.,score)
            self.assertEqual(self.row["mission78"]["people"],[])
            q = p["proof57"]
            self.assertEqual(q["obstacle_source"],"LIDAR")
            self.assertFalse({"weak","sectors","people","copies"} & q["mission80"].keys())

    def test_weak_observation_preserves_measured_conflicts_and_count(self):
        from as2_agent.navigation.proof57 import mission_clear
        q = dict(task=1,seq=3,stamp=300000000,detectors=1)
        evidence = q["mission80"] = dict(task=1,seq=3,stamp=300000000,mode="station",people=[])
        for rows,ok in (([[0,.105,2.43,1.57]],True),([[0,.105,.85,0.]],False),
                        ([[0,.25]],True),([],False),([[0,float("nan")]],False),
                        ([[0,.30]],False),([[0,.20,1.]],False)):
            evidence["weak"] = rows
            self.assertEqual(mission_clear(q,[.12,0.,0.]),ok,rows)

    def test_approach_requires_current_lidar_evidence(self):
        self.m = Mission(settings(),"approach","chair")
        for _ in range(15):
            p = self.side_approach()
        self.assertGreater(self.guard.last[0],0.)
        q = p["proof57"]
        self.assertTrue(verified(p,auto_search=True))
        q["mission80"]["lidar85"]["stamp"] -= 1
        self.assertFalse(verified(p,auto_search=True))
        self.assertIn("plan",self.row["mission78"])

    def test_clear_route_ignores_central_and_side_boxes_without_depth(self):
        self.m = Mission(settings(),"approach","chair")
        for _ in range(16):
            self.chair()
        for params in (dict(distance=None),dict(hole=True),dict(score=.92),
                       dict(box=(850,320,1050,690)),dict(obstacle=[.65,.61])):
            self.side_approach(**params)
            self.assertGreater(self.guard.last[0],0.,params)
        self.chair(configure=self.front_lidar)
        self.assertGreater(self.guard.last[0],0.)
        self.chair(obstacle=self.in_front(.54))
        self.assertLessEqual(self.guard.last[0],0.)

    def test_side_check_uses_actual_curve_and_all_bins(self):
        from as2_agent.navigation.proof57 import mission_clear
        for side in (1,-1):
            scans = [[i*100000000,1.35,12] for i in (1,2,3)]
            sector = dict(side=side,lo=15,hi=60,confidence=.42,scans=scans)
            evidence = dict(task=1,seq=3,stamp=300000000,mode="approach",range_m=2.,standoff=1.10,
                            people=[],copies=[],sectors=[sector])
            q = dict(task=1,seq=3,stamp=300000000,detectors=1,mission80=evidence,kind="APPROACH",reach=.56)
            self.assertTrue(mission_clear(q,[.12,0.,0.]))
            self.assertFalse(mission_clear(q,[.12,0.,side*.18]))
            self.assertTrue(mission_clear(q,[.12,0.,-side*.18]))
            scans[1][2] = 0
            self.assertFalse(mission_clear(q,[.12,0.,0.]))

    def test_side_clearance_does_not_require_a_straight_route_first(self):
        from tests_visual85 import People
        from depth43 import TL
        from types import SimpleNamespace
        p = People()
        for i in range(1,4):
            p.body = np.array([[1.11*np.cos(a),1.11*np.sin(a),h]
                               for a in np.deg2rad(np.arange(.5,90,.5)) for h in (-.1,.1)])+TL
            p.rows = [dict(box=[422,284,668,556],id=None,status="SPARSE",confidence=.42)]
            r = dict(t_s=i*.1,seq=i,task=1,stamp_ns=i*100000000,detector_count=1,
                     mission78=dict(stage="APPROACH"))
            p.update(r,np.zeros(3),SimpleNamespace(hits=[]))
        self.assertTrue(p.clearance(r,{},[.12,0.,-.18],"approach",2.))
        self.assertFalse(p.clearance(r,{},[.12,0.,0.],"approach",2.))

    def test_side_needs_lower_and_upper_rays_inside_body_height(self):
        from as2_agent.skills.side84 import profile
        from depth43 import TL
        from types import SimpleNamespace
        scene = SimpleNamespace(hits=[])
        for upper,covered in ((.33,True),(.75,False),(-.1,False)):
            xyz = np.array([[2*np.cos(a),2*np.sin(a),2*slope]
                            for a in np.deg2rad(np.arange(60.2,62.9,.4)) for slope in (-.12,upper)])+TL
            _,counts = profile(xyz,scene)
            self.assertEqual(bool(counts[50]>=3),covered)

    def test_side_inner_obstacle_and_visual_crossing_override_far_rays(self):
        from as2_agent.skills.side84 import SideReview
        from depth43 import TL
        from types import SimpleNamespace
        check = SideReview()
        body = np.array([[2*np.cos(a),2*np.sin(a),h] for a in np.deg2rad(np.arange(0,90,.5))
                         for h in [-.1,.1]])+TL
        for i in range(1,6):
            stamp = i*100000000
            points = np.array([[620,590,50,300,1]]) if i==5 else np.empty((0,5))
            check.update(dict(stamp_ns=stamp),body,SimpleNamespace(hits=[]),np.zeros(3),points)
            row = dict(box=[420,200,560,600] if i==4 else [185,200,295,600],confidence=.54,id=1)
            allowed = check.check(row,stamp,[.12,0.,0.])
            if i==3:
                self.assertTrue(allowed)
            elif i==4:
                self.assertEqual(row["review"],"SIDE_INWARD")
            elif i==5:
                self.assertIsNone(allowed)

    def test_mission_hud_distinguishes_object_and_candidate(self):
        from as2_agent.skills.mission_ui84 import draw_boxes, GREEN, RED
        from ui6 import VIEW_TOP,VIEW_W
        from as2_agent.navigation.field56 import cue
        person = dict(id=None,box=[421,280,668,556],confidence=.42,status="SPARSE",review="SIDE_NEAR")
        job = dict(target="pillar_front/potted plant",kind="approach",stage="APPROACH",scans=0,
                   best=dict(box=[911,326,994,519],confidence=.797),confirmed=True,people=[person])
        image = np.zeros((720,1280,3),np.uint8)
        diag = dict(phase="PERSON_UNCERTAIN")
        draw_boxes(image,job,diag)
        for x,color in ((421,RED),(911,GREEN)):
            self.assertEqual(tuple(image[VIEW_TOP+210,round(x*VIEW_W/1920)]),color)
        row = dict(mission78=job,seek57=diag,follow6=dict(why="PERSON_UNCERTAIN"))
        self.assertIn("P1",cue(row,{})[1])

    def test_side_person_and_crossing(self):
        from depth43 import TL,ROT
        self.m = Mission(settings(),"approach","chair")
        def feed_person(y,score=.84,configure=None):
            chair = [[1.85-self.xy[0],a,h] for a in np.linspace(-.08,.08,7) for h in np.linspace(-.1,.2,8)]
            person = [[1.5-self.xy[0],a,h] for a in np.linspace(y-.14,y+.14,16)
                      for h in np.linspace(-.15,.6,25)]
            mask = np.zeros((1080,1920),np.uint8)
            mask[265:780,820:1140] = 1
            pm = np.zeros_like(mask)
            pm[160:800,260:800] = 1
            return self.feed([dict(box=[820,265,1140,780],confidence=.89)],people=1,
                masks=[mask],points=(np.array(chair+person)-TL)@ROT["CAD_Z90"],pedestrians=[(5,pm)],
                person_info=[dict(box=[260,160,800,800],confidence=score)],configure=configure)
        for _ in range(20):
            p = feed_person(1.)
        self.assertGreater(self.guard.last[0],0.,self.row['seek57'])
        self.assertEqual(p["proof57"]["detectors"],1)
        # Neither a visual box nor an unconfirmed patch creates a mapped obstacle.
        p=feed_person(.81,.21,configure=self.front_lidar)
        self.assertGreater(self.guard.last[0],0.)
        p["proof57"]["mission80"]["seq"] -= 1
        self.assertFalse(verified(p,auto_search=True))

    def test_duplicate_person_masks_do_not_interrupt_motion(self):
        from depth43 import TL,ROT
        self.m = Mission(settings(),"approach","chair")
        pm = np.zeros((1080,1920),np.uint8)
        pm[160:800,260:800] = 1
        def feed_copy(other):
            chair = [[1.85-self.xy[0],a,h] for a in np.linspace(-.08,.08,7) for h in np.linspace(-.1,.2,8)]
            person = [[1.5-self.xy[0],a,h] for a in np.linspace(.86,1.14,16)
                      for h in np.linspace(-.15,.6,25)]
            mask = np.zeros_like(pm)
            mask[265:780,820:1140] = 1
            return self.feed([dict(box=[820,265,1140,780],confidence=.89)],people=2,
                masks=[mask],points=(np.array(chair+person)-TL)@ROT["CAD_Z90"],
                pedestrians=[(None,other),(5,pm)])
        for _ in range(18):
            p = feed_copy(pm.copy())
        self.assertGreater(self.guard.last[0],0.,self.row["mission78"]["people"])
        self.assertEqual(p["proof57"]["detectors"],2)
        self.assertNotIn("copies",p["proof57"]["mission80"])
        different = pm.copy()
        different[620:] = 0
        different[:270] = 0
        feed_copy(different)
        self.assertGreater(self.guard.last[0],0.)
        missing = pm.copy()
        missing[360:500,470:670] = 0
        feed_copy(missing)
        self.assertGreater(self.guard.last[0],0.)
        self.assertEqual(self.row["mission78"]["people"],[])

    def test_edge_box_does_not_convert_unrelated_returns_to_obstacles(self):
        from depth43 import TL,ROT
        self.m = Mission(settings(),"approach","chair")
        def feed_edge(y,extra=(),obstacle=None):
            chair = [[1.85-self.xy[0],a,h] for a in np.linspace(-.08,.08,7) for h in np.linspace(-.1,.2,8)]
            side = [[1.8-self.xy[0],a,h] for a in np.linspace(y-.08,y+.08,14)
                    for h in np.linspace(-.1,.45,18)] if y else []
            mask = np.zeros((1080,1920),np.uint8)
            mask[265:780,820:1140] = 1
            pm = np.zeros_like(mask)
            pm[140:810,:505] = 1
            raw = (np.array(chair+side+list(extra))-TL)@ROT["CAD_Z90"]
            return self.feed([dict(box=[820,265,1140,780],confidence=.89)],people=1,
                             masks=[mask],points=raw,pedestrians=[(7,pm)],obstacle=obstacle)
        for _ in range(15):
            feed_edge(None)
        self.assertGreater(self.guard.last[0],0.)
        feed_edge(1.75,extra=[(.46,.51,.12)])
        self.assertGreater(self.guard.last[0],0.)
        feed_edge(1.56,obstacle=[.7,.65])
        self.assertGreater(self.guard.last[0],0.)
        feed_edge(None,obstacle=[.60,0.])
        self.assertLessEqual(self.guard.last[0],0.)

    def test_right_edge_needs_current_track(self):
        from depth43 import TL,ROT,project_pair
        from tests_visual85 import People
        side = np.array([[1.8,a,h] for a in np.linspace(-1.83,-1.67,14)
                         for h in np.linspace(-.1,.45,18)])
        raw = (side-TL)@ROT["CAD_Z90"]
        mask = np.zeros((1080,1920),np.uint8)
        mask[140:810,1415:] = 1
        people = People()
        people.observe(project_pair(raw),[(8,mask),(None,mask)],raw)
        self.assertEqual(people.rows[0]["edge_side"],-1)
        self.assertNotEqual(people.rows[1]["status"],"OK")

    def test_continuous_approach_with_long_interruption(self):
        self.m = Mission(settings(),"approach","chair")
        for _ in range(23):
            p = self.chair(distance=2.95)
        self.assertEqual(p["action57"],"APPROACH")
        self.assertGreater(self.guard.last[0],.12)
        p["proof57"]["mission80"]["range_m"] = 1.12
        self.assertFalse(verified(p,auto_search=True))
        for _ in range(190):
            self.chair(distance=2.95,obstacle=self.in_front(.39))
            self.assertFalse(any(self.guard.last))
        speeds = []
        for _ in range(160):
            self.chair(distance=2.95)
            speeds.append(self.guard.last[0])
            if self.m.outcome:
                break
        self.assertEqual(self.m.outcome,"ARRIVED",self.row["seek57"])
        self.assertGreater(max(speeds),.20)
        self.assertLessEqual(max(speeds),.30)
        self.assertLess([v for v in speeds if v][-1],.17)
        self.assertAlmostEqual(self.m.final["range_m"],1.50,delta=.05)
        self.assertIsNone(self.guard.walk57)

    def test_side_track_needs_current_history_and_near_pixel_match(self):
        from as2_agent.skills.side84 import SideReview
        from depth43 import TL
        from as2_agent.navigation.proof57 import side_review_reason
        from types import SimpleNamespace
        review = SideReview()
        xyz = np.array([[2*np.cos(a),2*np.sin(a),h] for a in np.deg2rad(np.arange(0,90,.5))
                        for h in (-.1,.1)])+TL
        for i in range(1,5):
            ts = i*100000000
            # A nose echo lies in the LiDAR sector but projects outside the chair box.
            pts = np.array([[382,42,103]]) if i<4 else np.array([[500,250,100]])
            review.update(dict(stamp_ns=ts),xyz,SimpleNamespace(hits=[]),np.zeros(3),pts)
            row = dict(box=[423,285,635,533],id=2,confidence=.74,status="SPARSE")
            result = review.check(row,ts,[.12,0.,0.])
            self.assertEqual(bool(result),i==3,row)
            if i==3:
                result["bearings"][0][0] -= 1
                self.assertEqual(side_review_reason(result,ts,[.12,0.,0.]),"SIDE_HISTORY")

    def recovery_scan(self,row,world):
        from as2_agent.navigation.recovery57 import observe
        row.update(side63=self.guard.side63,back57=self.guard.reverse57,trail58=self.guard.retrace58)
        strip = np.array([[.30,-.32,-.40],[-.55,0.,-.40]])
        world.diag["plane"] = [0.,0.,-.40]
        row["strips57"] = observe(world,strip,defer_rear=True,sides=True)
        row["path"]["map47"].update(
            rear=[[x,y] for x in range(-13,-7) for y in range(-5,6)],
            rear_brake63=[[x,y] for x in (-15,-14) for y in range(-5,6)],
            side63=[[x,-y] for x in range(-8,9) for y in range(5,8)])

    def test_mapped_mission_reverse(self):
        self.m = Mission(settings(),"approach","chair")
        self.guard.reverse57 = self.guard.retrace58 = True
        for _ in range(25):
            p = self.chair(obstacle=[.40,0.],configure=self.recovery_scan)
            if self.guard.last[0]<0:
                break
        self.assertLess(self.guard.last[0],0.,(self.row["seek57"],self.row.get("rear58"),p))
        self.assertEqual(p["proof57"]["mission80"]["mode"],"backup")
        p["proof57"]["trail58"] = None
        self.assertFalse(verified(p,auto_search=True))
        self.feed()
        self.assertFalse(any(self.guard.last))

    def test_approach_retreat_then_replan(self):
        self.m = Mission(settings(),"approach","chair")
        self.guard.reverse57 = self.guard.retrace58 = self.guard.side63 = True
        samples = []
        for i in range(55):
            self.chair(obstacle=[.40,0.] if i<35 else None,configure=self.recovery_scan)
            samples.append(self.xy[0])
        self.assertAlmostEqual(min(samples),-.20,delta=.01)
        self.assertGreater(self.guard.last[0],0.)
        self.assertNotIn("rear58",self.row)

    def test_approach_no_mapped_rear(self):
        self.m = Mission(settings(),"approach","chair")
        self.guard.reverse57 = self.guard.retrace58 = self.guard.side63 = True
        def empty(row,world):
            from path6 import MID
            self.recovery_scan(row,world)
            world.floor[:MID] = False
            row["map17"]["floor"] = [v for v in row["map17"]["floor"] if v[0]>0]
            row["path"]["map47"].pop("rear")
            row["path"]["map47"].pop("rear_brake63")
        for _ in range(18):
            self.chair(obstacle=[.40,0.],configure=empty)
            self.assertEqual(self.guard.last[:2],(0.,0.))
        self.assertEqual(self.row["rear58"]["reason"],"NO_MAP_SUPPORT")

    def test_mission_side_step(self):
        self.m = Mission(settings(),"approach","chair")
        self.guard.side63 = True
        for _ in range(4):
            self.chair(configure=self.recovery_scan)
        self.yaw = .04
        flank = rot(self.yaw)@np.array([.40,.25])
        for _ in range(20):
            p = self.chair(obstacle=flank,configure=self.recovery_scan)
            if self.guard.last[1]:
                break
        self.assertLess(self.guard.last[1],0.,(self.row["seek57"],self.row["mission78"].get("plan"),p))
        self.assertNotIn("rear58",self.row)
        p["proof57"]["strip"]["sign"] = 1
        self.assertFalse(verified(p,auto_search=True))
        def occupied(row,world):
            self.recovery_scan(row,world)
            row["strips57"]["right"]["raw_ok58"] = False
        self.chair(obstacle=flank,configure=occupied)
        self.assertFalse(any(self.guard.last))

    def test_approach(self):
        self.m = Mission(settings(),"approach","chair")
        for _ in range(110):
            self.chair()
            if self.m.outcome:
                break
        self.assertEqual(self.m.outcome,"ARRIVED",(self.m.result(),self.row.get("seek57")))
        self.assertAlmostEqual(1.85-self.xy[0],1.50,delta=.05)
        self.assertIn("target_odom_m",self.m.result())
        self.assertAlmostEqual(self.m.result()["dock_odom_m"][0],.75,delta=.04)
        self.assertAlmostEqual(self.m.result()["approach_m"],self.xy[0],delta=.02)
        with tempfile.TemporaryDirectory() as tmp:
            self.m.save_samples(Path(tmp))
            with np.load(Path(tmp)/"chair_ok.npz") as d:
                self.assertEqual(len(d["xyz"]),56)
                self.assertEqual(len(d["uv"]),len(d["xyz"]))
            self.assertEqual((Path(tmp)/"chair_ok.jpg").read_bytes(),b"jpg")
        self.assertFalse(any(self.guard.last))

    def test_chair_route_around_obstacle(self):
        from depth43 import TL,ROT,project_pair
        self.m = Mission(settings(),"approach","chair")
        goal = np.array([2.65,.10])
        max_side = 0.
        curved = False
        for _ in range(320):
            x,y = (goal-self.xy)@rot(self.yaw)
            chair = np.array([[x,k,z] for k in np.linspace(y-.11,y+.11,11)
                              for z in np.linspace(-.12,.32,14)])
            raw = (chair-TL)@ROT["CAD_Z90"]
            _,_,uv,alt = project_pair(raw)
            l,t = (np.vstack((uv,alt)).min(0)-6).clip(0)
            r,b = np.minimum(np.vstack((uv,alt)).max(0)+7,[1919,1079])
            mask = np.zeros((1080,1920),np.uint8)
            mask[t:b,l:r] = 1
            box = dict(box=list(map(int,(l,t,r,b))),confidence=.85)
            self.feed([box],masks=[mask],points=raw,obstacle=[1.2,0.])
            max_side = max(max_side,abs(self.xy[1]))
            curved |= bool(self.guard.last[0] and self.guard.last[2])
            if self.m.outcome:
                break
        self.assertTrue(curved)
        self.assertGreater(max_side,.25)
        self.assertEqual(self.m.outcome,"ARRIVED",self.m.result())
        self.assertAlmostEqual(np.linalg.norm(goal-self.xy),1.50,delta=.065)
        np.testing.assert_allclose(self.m.goal.target,goal,atol=.02)
        self.assertFalse(any(self.guard.last))

    def test_centered_photo_survives_lidar_hold_then_loss(self):
        self.m = Mission(settings(),"approach","chair")
        self.xy[0] = .29  # 1.56 m from chair, outside the photo band
        for _ in range(14):
            self.chair(obstacle=self.in_front(.39))
        self.assertGreater(self.row["mission78"]["lidar85"]["confirmed_cells"],0)
        self.assertFalse(any(self.guard.last))
        last = self.i
        self.feed()
        self.assertTrue(self.m.high_resolution)
        for _ in range(11):
            self.feed()
            self.assertFalse(any(self.guard.last))
        result = self.m.result()
        self.assertEqual(result["outcome"],"OBJECT_LOST")
        self.assertIsNone(result["final"])
        self.assertEqual(result["centered_photo"]["seq"],last)
        self.assertAlmostEqual(result["centered_photo"]["range_m"],1.56,delta=.01)
        with tempfile.TemporaryDirectory() as tmp:
            self.m.save_samples(Path(tmp))
            self.assertEqual((Path(tmp)/"approach_photo.jpg").read_bytes(),b"jpg")

    def test_missing_feedback_does_not_credit_turn_drift(self):
        self.m = Mission(settings(),"approach","chair")
        for _ in range(12):
            self.chair()
        self.assertFalse(any(self.guard.last))
        self.xy[1] += .06
        self.chair()
        self.assertEqual(self.m.result()["approach_m"],0.)
        self.assertAlmostEqual(self.m.result()["odom_net_m"],.06,delta=.002)

    def test_one_measurement_never_authorizes_a_view_leg(self):
        from depth43 import TL,ROT
        self.m = Mission(settings(),"approach","chair")
        for _ in range(10):
            self.chair(depth=False)
        self.chair()
        mask = np.zeros((1080,1920),np.uint8)
        mask[265:780,760:1160] = 1
        for _ in range(100):
            self.feed([dict(box=[760,265,1160,780],confidence=.83)],masks=[mask],
                      points=(np.array([[1.85,0,.1]])-TL)@ROT["CAD_Z90"])
            self.assertIsNone(self.m.bypass)
            if self.m.outcome:
                break
        self.assertEqual(self.m.outcome,"RANGE_UNRESOLVED")

    def test_checked_viewpoint_does_not_count_as_approach(self):
        from depth43 import TL,ROT,project_pair
        self.m = Mission(settings(),"approach","chair")
        for _ in range(15):
            self.chair()
        mask = np.zeros((1080,1920),np.uint8)
        mask[265:780,760:1160] = 1
        moved = False
        for _ in range(130):
            # Project the fixed point anew as the robot changes viewpoint.
            point = (np.array([1.85,0.])-self.xy)@rot(self.yaw)
            cloud = (np.array([[*point,.1]])-TL)@ROT["CAD_Z90"]
            u = int(project_pair(cloud)[2][0,0])
            self.feed([dict(box=[u-200,265,u+200,780],confidence=.83)],
                      masks=[np.roll(mask,u-960,axis=1)],points=cloud)
            moved |= bool(self.guard.last[0])
            if self.m.outcome:
                break
        self.assertTrue(moved)
        self.assertLess(self.m.result()["approach_m"],.04)
        self.assertLess(self.xy[0],.21)
        self.assertEqual(self.m.outcome,"RANGE_UNRESOLVED")

    def test_last_run_left_chair_moves_toward_center_with_people_in_view(self):
        self.m = Mission(settings(),"find","chair")
        for _ in range(20):
            self.feed(people=3)
        for box,confidence in (([528,433,620,523],.6083),([529,434,619,523],.6462)):
            self.feed([dict(box=box,confidence=confidence)],people=3)
        self.assertIsNone(self.m.outcome)
        for x in range(529,913,12):
            self.feed([dict(box=[x,434,x+90,523],confidence=.68),
                       dict(box=[1320,410,1660,900],confidence=.98)],people=3)
            self.assertEqual(self.guard.last[0],0.)
            if x == 685:
                self.assertGreater(self.guard.last[2],0.)
        for _ in range(6):
            self.feed([dict(box=[915,434,1005,523],confidence=.68)],people=3)
        self.assertEqual(self.m.outcome,"FOUND",self.m.result())
        self.assertLessEqual(abs(self.m.final["offset_px"]),48.)
        self.assertGreater(self.m.final["seq"],self.m.first_hit["seq"])
        self.assertEqual(self.m.result()["approach_m"],0.)

    def test_chair_approach_blocked_and_lost(self):
        self.m = Mission(settings(),"approach","chair")
        for _ in range(22):
            self.chair(obstacle=[.65,0.])
            # The lattice can pivot to look for a way around, never drive into the box.
            self.assertEqual(self.guard.last[:2],(0.,0.))
        self.assertNotEqual(self.yaw,0.)
        self.assertEqual(self.m.result()["approach_m"],0.)
        for _ in range(12):
            self.feed()
            self.assertFalse(any(self.guard.last))
        self.assertEqual(self.m.outcome,"OBJECT_LOST")
        self.assertIsNone(self.m.final)

    def test_no_blind_approach(self):
        self.m = Mission(settings(),"approach","chair")
        for _ in range(15):
            self.chair(depth=False)
            self.assertFalse(any(self.guard.last))
        for _ in range(8):
            self.chair(obstacle=self.in_front(.39))
            self.assertFalse(any(self.guard.last))
        for _ in range(12):
            self.chair()
        self.assertGreater(self.guard.last[0],0.)
        self.chair(depth=False)
        self.assertFalse(any(self.guard.last))
        self.feed([dict(box=[120,280,450,770],confidence=.99)])
        self.assertFalse(any(self.guard.last))
        self.assertIsNone(self.m.outcome)

    def test_photo_and_approach_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Mock()
            a = Agent(model,tmp,"as2",allow_motion=True)
            a.run_mission = Mock(return_value={"status":"mock"})
            cmd = "帮我找到一把椅子并走到椅子面前"
            model.reply.side_effect = ['{"tool":"active_find","target":"椅子"}',
                                       '{"tool":"active_approach","target":"椅子"}']
            a.ask(cmd)
            a.run_mission.assert_called_once_with(cmd,"approach","chair")
            model.reply.side_effect = ['{"tool":"photo"}','{"tool":"done","answer":"拍好了"}']
            a.video.frames = Mock(return_value=iter([(0.,np.zeros((40,50,3),np.uint8),
                                                     dict(received_at="now",seq=3),None)]))
            r = a.ask("拍一张照片")
            self.assertTrue((Path(tmp)/r["steps"][0]["result"]["image"]).is_file())
            a.video.frames.assert_called_once_with(1)
            a.run_mission.assert_called_once()
            model.reply.side_effect = ['{"tool":"photo"}']
            self.assertEqual(a.ask("别拍照")["status"],"stopped")
            self.assertEqual(model.reply.call_args.args[0][-1]["content"],"别拍照")
            a.video.frames.assert_called_once()
            with self.assertRaises(ValueError):
                parse_action('{"tool":"photo"}')

    def test_mission_failure_before_motion_distinct_from_stop_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch('as2_agent.agent.runner.ROOT',Path(tmp)), \
             patch.object(sys.stdin,"isatty",return_value=True):
            sport = dict(move_count=0,stop_count=0,sessions=0,low_requests=0,stop_wait_incomplete=False)
            report = dict(preview=False,sport=sport,capture=dict(problem="OutOfMemoryError",
                fault66=dict(seq=1,stack=[dict(function="crop_mask")])))
            def child(cmd,cwd):
                folder = Path(tmp)/"runs"/("AS2_R6_63_mission_"+cmd[cmd.index("--mission-id")+1])
                (folder/"report").mkdir(parents=True)
                (folder/"report/summary.json").write_text(json.dumps(report))
                return Mock(returncode=1)
            a = Agent(Mock(),tmp,"as2",allow_motion=True)
            with patch('as2_agent.agent.runner.subprocess.run',side_effect=child):
                with self.assertRaises(RuntimeError) as error:
                    a.run_mission("找绿植","find","potted plant")
                self.assertIn("显存不足",str(error.exception))
                self.assertIn("第 1 帧",str(error.exception))
                self.assertIn("未下发运动指令",str(error.exception))
                self.assertNotIn("遥控器",str(error.exception))
                for state in (dict(move_count=1),dict(stop_wait_incomplete=True),{}):
                    report["sport"] = dict(sport,**state) if state else {}
                    with self.assertRaisesRegex(RuntimeError,"遥控器"):
                        a.run_mission("找绿植","find","potted plant")

    def test_report_uses_centered_photo_without_claiming_arrival(self):
        with tempfile.TemporaryDirectory() as tmp, patch('as2_agent.agent.runner.ROOT',Path(tmp)), \
             patch.object(sys.stdin,"isatty",return_value=True):
            def child(cmd,cwd):
                folder = Path(tmp)/"runs"/("AS2_R6_63_mission_"+cmd[cmd.index("--mission-id")+1])
                (folder/"report").mkdir(parents=True)
                (folder/"mission.jpg").write_bytes(b"first")
                (folder/"approach_photo.jpg").write_bytes(b"latest")
                result = dict(kind="approach",target="椅子",outcome="OBJECT_LOST",scans=0,
                              leg_m=0.,first=dict(position="左侧",seconds=1.),final=None,
                              centered_photo=dict(seq=529,offset_px=5,range_m=1.459),odom_net_m=.415)
                (folder/"report/summary.json").write_text(json.dumps(dict(preview=False,mission78=result)))
                return Mock(returncode=0)
            a = Agent(Mock(),tmp,"as2",allow_motion=True)
            with patch('as2_agent.agent.runner.subprocess.run',side_effect=child) as run:
                r = a.run_mission("走到椅子面前拍照","approach","chair")
            run.assert_called_once()
            self.assertEqual(r["status"],"stopped")
            self.assertIn("1.46",r["answer"])
            result = r["steps"][0]["result"]
            self.assertEqual((a.out/result["image"]).read_bytes(),b"latest")
            self.assertEqual((a.out/result["first_image"]).read_bytes(),b"first")

    def test_range_review_does_not_restart_motion(self):
        with tempfile.TemporaryDirectory() as tmp, patch('as2_agent.agent.runner.ROOT',Path(tmp)), \
             patch.object(sys.stdin,"isatty",return_value=True):
            def child(cmd,cwd):
                folder = Path(tmp)/"runs"/("AS2_R6_63_mission_"+cmd[cmd.index("--mission-id")+1])
                (folder/"report").mkdir(parents=True)
                (folder/"chair_failure_retry.npz").touch()
                (folder/"mission.jpg").write_bytes(b"first")
                result = dict(kind="approach",target="椅子",outcome="RANGE_UNRESOLVED",scans=0,
                              leg_m=0.,first=dict(position="中间",seconds=1.),final=None)
                (folder/"report/summary.json").write_text(json.dumps(dict(preview=False,mission78=result)))
                return Mock(returncode=0)
            a = Agent(Mock(),tmp,"as2",allow_motion=True)
            a.model.reply.return_value = '{"tool":"active_approach","target":"椅子"}'
            with patch('as2_agent.agent.runner.subprocess.run',side_effect=child) as run, \
                 patch('as2_agent.skills.chair_review81.review',return_value=dict(seq=34,verdict="CHAIR",image="review.jpg")) as review:
                r = a.ask("帮我找到一把椅子并走到椅子面前")
            run.assert_called_once()
            review.assert_called_once()
            self.assertEqual(r["status"],"stopped")
            self.assertEqual(r["steps"][0]["result"]["outcome"],"RANGE_UNRESOLVED")
            self.assertIn("第 34 帧",r["answer"])
            self.assertIn("review.jpg",(a.out/"index.html").read_text())

    def test_completed_mission_reports_centered_frame(self):
        outcome = "ARRIVED"
        with tempfile.TemporaryDirectory() as tmp, patch('as2_agent.agent.runner.ROOT',Path(tmp)), \
             patch.object(sys.stdin,"isatty",return_value=True):
            def child(cmd,cwd):
                self.assertEqual(cmd[cmd.index("--mission")+1],"approach")
                from as2_agent.app.preview50 import parse
                with patch.object(sys,"argv",cmd[1:]), patch.dict(os.environ,DISPLAY=":0"):
                    args = parse()
                self.assertTrue(args.allow_reverse and args.rear_trail and args.allow_sidestep)
                self.assertEqual(args.max_forward,.30)
                folder = Path(tmp)/"runs"/("AS2_R6_63_mission_"+cmd[cmd.index("--mission-id")+1])
                (folder/"report").mkdir(parents=True)
                (folder/"mission.jpg").write_bytes(b"first")
                (folder/"centered.jpg").write_bytes(b"centered")
                result = dict(kind="approach",target="椅子",outcome=outcome,scans=0,leg_m=0.,approach_m=.8,
                              first=dict(position="左侧",seconds=1.),final=dict(offset_px=5.,range_m=1.12,
                              range_source="DIRECT" if outcome=="ARRIVED" else "MAP_ONLY"))
                (folder/"report/summary.json").write_text(json.dumps(dict(preview=False,mission78=result)))
                return Mock(returncode=0)
            a = Agent(Mock(),tmp,"as2",allow_motion=True)
            a.model.reply.return_value = '{"tool":"active_approach","target":"椅子"}'
            with patch('as2_agent.agent.runner.subprocess.run',side_effect=child):
                r = a.ask("帮我找到一把椅子并走到椅子面前")
            self.assertEqual(r["status"],"done")
            self.assertIn("1.12",r["answer"])
            self.assertEqual((a.out/r["steps"][0]["result"]["image"]).read_bytes(),b"centered")
            self.assertIn("centered_001.jpg",(a.out/"index.html").read_text())
            outcome = "PHOTO_ONLY"
            with patch('as2_agent.agent.runner.subprocess.run',side_effect=child):
                r = a.ask("帮我找到一把椅子并走到椅子面前")
            self.assertEqual(r["status"],"stopped")
            self.assertIn("未确认到达",r["answer"])
            self.assertIn("里程计推算",r["answer"])
            self.assertEqual((a.out/r["steps"][0]["result"]["image"]).read_bytes(),b"centered")

    def test_obstacle_bypass(self):
        for _ in range(500):
            self.feed(obstacle=[.75,0.])
            if self.m.outcome or self.xy[0] > .8:
                break
        self.assertGreater(self.xy[0],.75,self.m.result())
        self.assertGreater(abs(self.xy[1]),.25)


if __name__ == "__main__":
    unittest.main()
