"""Local-only agent tests. No downloaded weights, network or AS2 needed."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from as2_agent.agent.runner import Agent, parse_action, parse_args
from as2_agent.agent.vision import VideoTools


class AgentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "trace.avi"
        video = cv2.VideoWriter(str(self.source), cv2.VideoWriter_fourcc(*"MJPG"), 2, (100, 60))
        self.assertTrue(video.isOpened())
        for i in range(6):
            video.write(np.full((60, 100, 3), 30*i, np.uint8))
        video.release()
        self.model = Mock()
        self.model.describe.return_value = "室内走廊"
        self.agent = Agent(self.model, self.root / "report", self.source, interval=1, samples=5)
        self.agent.video.detect = lambda im: (
            [{"label":"chair", "confidence":0.85, "box":[6,10,26,30]}] if im.mean() >= 40 else []
        )

    def test_patrol_default_is_for_station_motion_or_preview_only(self):
        from as2_agent.agent import runner as agent77
        parent=self.root/"reports"/"mapping99"
        atlas=parent/"cleaned"
        atlas.mkdir(parents=True)
        with patch.object(agent77,"ROOT",self.root):
            self.assertIsNone(parse_args(["--allow-motion"]).lab_atlas)
            (parent/"default_patrol.txt").write_text("cleaned\n")
            for mode in ["--allow-motion","--motion-preview"]:
                args=parse_args([mode])
                self.assertEqual(args.lab_atlas,atlas)
                self.assertEqual(args.allow_motion,mode=="--allow-motion")
            self.assertIsNone(parse_args([]).lab_atlas)
            self.assertIsNone(parse_args(["--source","latest"]).lab_atlas)
            custom=parse_args(["--allow-motion","--lab-atlas",str(parent/"other")])
            self.assertEqual(custom.lab_atlas,parent/"other")
            (parent/"default_patrol.txt").write_text("../unexpected")
            with self.assertRaises(ValueError):
                parse_args(["--allow-motion"])

    def test_readonly_landmark_selection(self):
        self.agent.video.detect = lambda im: [
            dict(label="potted plant",box=[5,10,22,44],confidence=.95),
            dict(label="potted plant",box=[73,10,91,44],confidence=.85)]
        self.model.reply.side_effect = ["0","2"]
        result = self.agent.call("find","柱子前的绿植")
        self.assertEqual((result["sampled"],result["position"]),(2,"右侧"))

    def test_open_item_blind_review_and_readonly_report(self):
        frame = np.zeros((360,640,3),np.uint8)
        frame[60:265,240:385,2] = 220
        self.agent.video.frames = lambda n: iter([(0.,frame.copy(),{},None)])
        self.agent.video.detect = lambda im: []
        self.model.reply.side_effect = ["1 红色箱子","0","1 红色圆柱形灭火器","1"]
        self.assertEqual(self.agent.call("find","红色灭火器")["hit_frames"],0)
        self.assertNotIn("灭火器",str(self.model.reply.call_args_list[0].args))
        self.assertIn("红色灭火器",str(self.model.reply.call_args_list[1].args))
        result = self.agent.call("find","红色灭火器")
        self.assertEqual(result["max_in_one_frame"],{"红色灭火器":1})
        rows = json.loads((self.agent.out/result["details"]).read_text())
        self.assertEqual(rows[0]["objects"][0]["verified_by"],"QWEN")
        self.model.reply.side_effect = ["1 红色物品","2"]
        with self.assertRaises(ValueError):
            self.agent.call("find","红色灭火器")

    def test_open_item_unlabelled_outline_and_person_exclusion(self):
        from as2_agent.skills.target82 import observations
        frame = np.zeros((360,640,3),np.uint8)
        frame[60:265,240:385] = (30,30,210)
        people = [(2,(frame[:,:,2]>0).astype(np.uint8))]
        self.assertTrue(observations("open/工具箱",frame,[],[],[])[0])
        for item in ("open/红色灭火器","open/工具箱"):
            self.assertFalse(observations(item,frame,[],[],people)[0])

    def test_readonly_color_and_category(self):
        frame = np.zeros((360,640,3),np.uint8)
        frame[100:250,220:350] = (0,0,230)
        mask = (frame[:,:,2]>0).astype(np.uint8)
        self.agent.video.frames = lambda n: iter([(0.,frame.copy(),{},None)])
        self.agent.video.detect = lambda im: [dict(label="backpack",box=[220,100,350,250],
                                                   confidence=.87,_mask=mask)]
        for target,hits in (("红色物品",1),("红色背包",1),("红色消防栓",0),("蓝色背包",0)):
            self.assertEqual(self.agent.video.scan("find",target)["hit_frames"],hits)

    def test_actions_are_closed(self):
        for bad in ('{"tool":"run","cmd":"echo"}', '{"tool":"find"}', '{"tool":"find","target":2}',
                    '{"tool":"observe","source":"/etc/passwd"}', '{"tool":"observe","tool":"maps"}',
                    '{"tool":"follow_preview","target":"--live"}', '{"tool":"done","answer":null}'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_action(bad)

    def test_no_success_without_tool_evidence(self):
        self.model.reply.return_value = '{"tool":"done","answer":"已查询地图并完成仿真"}'
        record = self.agent.ask("查一下实验室地图有多少格，然后运行跟随仿真")
        self.assertEqual(record["status"], "stopped")
        self.assertNotIn("已查询", record["answer"])
        self.assertEqual(record["steps"], [])

    def test_retry_missing_tool_without_repeating_completed_work(self):
        self.model.reply.side_effect = ['{"tool":"maps"}',
                                        '{"tool":"done","answer":"已查询地图并完成仿真"}',
                                        '{"tool":"simulate"}',
                                        '{"tool":"done","answer":"两步完成"}']
        with patch.object(self.agent, "call", return_value={"ok":True}) as call:
            result = self.agent.ask("查看地图，然后运行仿真")
        self.assertEqual([c.kwargs["tool"] for c in call.call_args_list], ["maps","simulate"])
        self.assertEqual(result["status"], "done")

    def test_conditional_skip(self):
        self.model.reply.side_effect = ['{"tool":"observe"}','{"tool":"done","answer":"未检出人"}']
        result = self.agent.ask("观察画面，如果有人再巡检")
        self.assertEqual(result["status"], "done")
        self.assertEqual(len(result["steps"]),1)

    def test_feedback_loop_and_memory(self):
        self.model.reply.side_effect = ['{"tool":"observe"}', '{"tool":"find","target":"椅子"}',
                                        '{"tool":"done","answer":"画面左侧发现椅子"}',
                                        '{"tool":"done","answer":"刚才找的是椅子"}']
        result = self.agent.ask("先观察再找椅子")
        self.assertEqual(result["status"], "done")
        self.assertEqual(len(result["steps"]), 2)
        self.assertEqual(result["steps"][0]["result"]["scene"], "室内走廊")
        self.assertEqual(self.model.describe.call_args.args[0].shape, (60,100,3))
        hit = result["steps"][1]["result"]
        self.assertEqual(hit["first_s"], 1.)
        self.assertEqual(hit["position"], "左侧")
        self.assertTrue((self.agent.out / hit["image"]).is_file())
        self.assertIn("first_s", str(self.model.reply.call_args_list[2]))
        self.agent.ask("我刚才找了什么")
        self.assertIn("先观察再找椅子", str(self.model.reply.call_args))
        self.assertIn("first_s",str(self.model.reply.call_args))
        self.assertIn("0.85",str(self.model.reply.call_args))
        self.assertEqual(len(list(self.agent.out.glob("turn*.json"))), 2)

    def test_observe_uses_raw_frame_only(self):
        self.agent.video.detect = lambda frame: [dict(label="chair",confidence=.8,box=[6,10,26,30])]
        self.agent.call("observe")
        self.assertEqual(self.model.describe.call_args.args[0].max(), 0)
        self.agent.call("patrol")
        self.model.describe.assert_called_once()

    def test_action_prefill_and_retry_after_intermediate_steps(self):
        self.model.reply.side_effect = ["格式错误", '{"tool":"observe"}', "格式错误",
                                        '{"tool":"patrol","target":"人"}',
                                        '{"tool":"done","answer":"抽样未检出人"}']
        result = self.agent.ask("先观察再巡检")
        self.assertEqual(result["status"], "done")
        self.assertEqual([s["action"]["tool"] for s in result["steps"]], ["observe", "patrol"])
        self.assertEqual(self.model.reply.call_args.kwargs["prefix"], '{"tool":"')
        self.assertIn("巡检", str(self.model.reply.call_args))

    def test_patrol(self):
        r = self.agent.video.scan("patrol", "chair")
        self.assertEqual((r["sampled"], r["hit_frames"]), (3,2))
        self.assertEqual(r["first_s"], 1.)
        self.assertEqual(len(list(self.agent.out.glob("*.jpg"))), 3)
        r = self.agent.video.scan("find", "水瓶")
        self.assertEqual(r["hit_frames"], 0)
        self.assertNotIn("first_s", r)
        with self.assertRaises(ValueError):
            self.agent.video.scan("find", "蓝色防静电腕带")

    def test_local_report_is_grounded_and_escapes_text(self):
        self.model.reply.side_effect = ['{"tool":"patrol","target":"chair"}',
                                        '{"tool":"done","answer":"<script>bad()</script>"}']
        self.agent.ask("录像巡检 <img src=x>")
        page = (self.agent.out / "index.html").read_text()
        self.assertNotIn("<script>",page)
        self.assertNotIn("<img src=x>",page)
        self.assertIn("01_patrol_002.jpg",page)
        self.assertIn("椅子",page)
        self.assertIn("85%",page)

    def test_still_image(self):
        p = self.root / "frame.jpg"
        cv2.imwrite(str(p), np.zeros((40,50,3),np.uint8))
        camera = VideoTools(p, self.agent.out, 1, 2)
        camera.detect = self.agent.video.detect
        self.assertEqual(camera.scan("observe")["sampled"], 1)
        with self.assertRaises(ValueError):
            camera.scan("patrol")

    def test_device_default_and_explicit_offline(self):
        self.assertEqual(parse_args([]).source, "as2")
        self.assertEqual(parse_args(["--source","latest"]).source, "latest")
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            parse_args(["--interface","../invalid"])
        self.model.reply.side_effect = ['{"tool":"observe"}','{"tool":"done","answer":"观察完成"}']
        r = self.agent.ask("观察画面")
        self.assertIn("离线", r["answer"])

    def test_device_offline_is_error_not_replay(self):
        with patch("host43.nic", return_value={"carrier":0}), patch("host43.record") as capture, \
             patch("cv2.VideoCapture") as file:
            agent = Agent(self.model, self.root / "as2", "as2")
            self.model.reply.return_value = '{"tool":"observe"}'
            result = agent.ask("先观察画面，再找椅子")
            self.assertEqual(result["status"], "stopped")
            self.assertIn("enp129s0",result["answer"])
            self.model.describe.assert_not_called()
            capture.assert_not_called()
            file.assert_not_called()

    def test_device_reuses_one_capture_but_requests_new_pairs(self):
        import link43
        def capture(args, dest, tap):
            self.assertEqual(args.mode, "observe")
            fds = {role:link43.allocate(role) for role in ("camera","lidar")}
            try:
                seq = 0
                while not tap.done:
                    seq += 1
                    now = time.monotonic()
                    frame = np.full((1080,1920,3),min(255,seq*10),np.uint8)
                    jpg = cv2.imencode(".jpg", frame)[1].tobytes()
                    link43.put(fds["lidar"],"lidar",seq,now,now,seq,b"cloud")
                    link43.put(fds["camera"],"camera",seq,time.monotonic(),now,0,jpg)
                    tap.poll(fds, now, now+3)
                    time.sleep(.01)
                return dict(finished=True)
            finally:
                for fd in fds.values():
                    os.close(fd)
        agent = Agent(self.model, self.root / "as2", "as2", interval=.1, samples=2)
        agent.video.detect = Mock(return_value=[dict(label="chair",confidence=.8,box=[6,10,26,30])])
        self.model.reply.side_effect = ['{"tool":"observe"}','{"tool":"find","target":"椅子"}',
                                        '{"tool":"patrol","target":"人"}','{"tool":"done","answer":"完成"}']
        with patch("host43.nic", return_value={"carrier":1}), patch("host43.record",side_effect=capture) as rec:
            r = agent.ask("先观察画面，再找椅子，最后巡检有没有人")
        rec.assert_called_once()
        self.assertEqual(r["status"],"done")
        self.assertEqual(r["steps"][-1]["result"]["sampled"],2)
        rows = [row for s in r["steps"] for row in json.loads((agent.out / s["result"]["details"]).read_text())]
        self.assertEqual(len({row["seq"] for row in rows}),4)
        self.assertGreaterEqual(rows[-1]["seconds"],.1)
        self.assertIn("实机", (agent.out/"index.html").read_text())
        self.assertIn(rows[0]["received_at"], (agent.out/"index.html").read_text())
        self.assertIn("实机", r["answer"])

    def test_no_live_frames_after_worker_error(self):
        agent = Agent(self.model, self.root / "as2","as2")
        self.model.reply.return_value = '{"tool":"observe"}'
        with patch("host43.nic",return_value={"carrier":1}), \
             patch("host43.record",return_value=dict(finished=False,problem="EARLY_EXIT")):
            r = agent.ask("观察画面")
        self.assertEqual(r["status"], "stopped")
        self.assertIn("EARLY_EXIT",r["answer"])
        self.model.describe.assert_not_called()

    def test_old_pair_and_repeated_cloud_are_rejected(self):
        from concurrent.futures import Future
        from as2_agent.agent.capture import Capture
        cap = Capture("enp129s0", 0, self.root)
        now = time.monotonic()
        cap.stamp = 3
        future = Future()
        cap.pending = (now-.1, future)
        with patch("link43.latest", side_effect=[
            (5, now-.15, now-.15, 4, b"old", b"c"),
            (6, now, now, 3, b"repeat", b"c"),
            (7, now, now, 5, b"new", b"c")]):
            cap.poll({},now-1,now+1)
            cap.poll({},now-1,now+1)
            self.assertFalse(future.done())
            cap.poll({},now-1,now+1)
        self.assertEqual(future.result(timeout=.01)[0][4], b"new")

    def test_depth_requires_matching_person_mask_and_lidar_support(self):
        from as2_agent.agent.vision import person_ranges
        from tests39 import cloud39
        mask = np.zeros((1080,1920),np.uint8)
        mask[210:838,855:1065] = 1
        people = [dict(label="person",_mask=mask), dict(label="person",_mask=np.roll(mask,400,axis=1))]
        with patch("link43.xyz", return_value=cloud39(2.35,n=0)) as decode:
            person_ranges(people, b"cdr", 500)
        decode.assert_called_once_with(b"cdr",500)
        self.assertEqual(people[0]["depth"],"OK")
        self.assertGreater(people[0]["range_m"],2)
        self.assertNotIn("range_m",people[1])
        self.assertNotIn("_mask",json.dumps(people))

    def test_interrupted_patrol_retains_partial_evidence(self):
        agent = Agent(self.model,self.root / "as2","as2")
        self.model.reply.return_value = '{"tool":"patrol","target":"人"}'
        agent.video.detect = lambda im: []
        def partial(*args):
            yield 0., np.zeros((60,100,3),np.uint8), {"received_at":"t0","lidar_ns":1}, b""
            raise RuntimeError("连接中断")
        with patch.object(agent.video.capture, "frames", side_effect=partial):
            r = agent.ask("巡检有没有人")
        self.assertEqual(r["status"], "stopped")
        self.assertIn("连接中断", r["answer"])
        self.assertTrue((agent.out / "01_patrol_000.jpg").exists())
        self.assertIn("t0",(agent.out / "index.html").read_text())

    def test_current_question_requires_new_observation(self):
        agent = Agent(self.model,self.root / "as2","as2")
        self.model.reply.return_value = '{"tool":"done","answer":"我看见你了"}'
        agent.history.append("上一帧看见一个人")
        r = agent.ask("你现在能看见我吗")
        self.assertEqual(r["status"],"stopped")
        self.assertNotIn("看见你了",r["answer"])

    def test_weak_detection_is_saved_and_search_continues(self):
        def detect(im):
            return [dict(label="chair", confidence=.81 if im.mean() > 100 else .47, box=[0,10,20,30])]
        self.agent.video.detect = detect
        result = self.agent.video.scan("find", "椅子")
        self.assertEqual(result["first_s"], 2.)
        self.assertEqual(result["hit_frames"], 1)
        self.assertEqual(result["review_frames"], {"椅子": 2})
        rows = json.loads((self.agent.out / result["details"]).read_text())
        self.assertTrue((self.agent.out / rows[0]["image"]).exists())
        self.assertEqual(rows[0]["review"][0]["label"], "chair")

    def test_local_selection_checks_candidate_id_without_cloud(self):
        from as2_agent.agent.local_qwen import LocalSelector
        from types import SimpleNamespace
        person = SimpleNamespace(tid=3, box=(4,6,56,64))
        frame = np.zeros((80,100,3),np.uint8)
        selector = LocalSelector(self.model)
        with patch("requests.post", side_effect=AssertionError("unexpected cloud call")):
            self.model.reply.return_value = '{"status":"select","target_id":3}'
            self.assertEqual(selector.choose("跟随绿衣服的人",frame,[person]), ("select",3))
            self.model.reply.return_value = '{"status":"select","target_id":4}'
            with self.assertRaises(ValueError):
                selector.recover("跟随绿衣服的人",frame,{3:frame})

    def test_local_preview_cli_is_read_only(self):
        from as2_agent.app.preview50 import parse
        with patch.object(sys.stdin,"isatty",return_value=True), patch.dict(os.environ,DASHSCOPE_API_KEY=""):
            with patch.object(sys,"argv",["as2","--preview","--local-qwen","--command","跟随白衣服的人"]):
                opts = parse()
            self.assertTrue(opts.local_qwen)
            self.assertFalse(opts.live)
            with patch.object(sys,"argv",["as2","--live","--local-qwen"]), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    parse()

    @patch('as2_agent.agent.runner.subprocess.run')
    def test_enabled_preview_has_fixed_flags(self, run):
        self.agent.allow_preview = True
        self.agent.call("follow_preview", "跟随穿绿色上衣的人")
        self.assertEqual(run.call_args.args[0], ["bash", "follow.sh", "--preview", "--local-qwen",
                                                 "--command", "跟随穿绿色上衣的人"])
        self.model.unload.assert_called_once()

    @patch('as2_agent.agent.runner.subprocess.run')
    def test_default_never_starts_preview_or_motion(self, run):
        self.model.reply.side_effect = ['{"tool":"follow_preview","target":"白衣服的人"}',
                                        '{"tool":"done","answer":"未连接设备"}']
        result = self.agent.ask("跟随白衣服的人")
        run.assert_not_called()
        self.assertIn("error", result["steps"][0]["result"])
        system = self.model.reply.call_args.args[0][0]["content"]
        self.assertNotIn("follow_preview",system)
        self.assertIn("simulate",system)
        self.assertNotIn("预演权限",system)

    @patch('as2_agent.agent.runner.subprocess.run')
    def test_no_loop_or_unknown_dispatch(self, run):
        self.model.reply.return_value = '{"tool":"execute","command":"shutdown"}'
        self.assertEqual(self.agent.ask("测试")["status"], "stopped")
        self.assertLessEqual(self.model.reply.call_count, 3)
        run.assert_not_called()
        self.model.reply.return_value = '{"tool":"observe"}'
        self.assertEqual(self.agent.ask("观察")["status"], "stopped")
        self.assertEqual(len(list(self.agent.out.glob("*.jpg"))), 1)


if __name__ == "__main__":
    unittest.main()
