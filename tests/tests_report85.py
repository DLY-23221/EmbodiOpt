"""Offline journal and report checks using only synthetic data."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from as2_agent.inspection.report85 import Journal


class Audit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "测试任务"
        self.zones = ["CART", "ROBOT", "EXT-A", "EXT-B", "EXT-C", "MEETING"]

    def open(self):
        return Journal(self.folder, self.zones, "底图 <v1>")

    def test_daily_csv_incremental_separate_sessions_and_shanghai_midnight(self):
        daily=self.folder.parent/"daily"
        first=Journal(self.folder,["ROBOT"],"v",daily_dir=daily)
        first.record("ROBOT",dict(status="MISMATCH",count=2,frame_counts=[2,2,2]),
                     captured_at="2026-12-27T15:59:59Z")
        path=daily/"2026-12-27.csv"
        self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
        result=first.finish("COMPLETE")
        self.assertEqual(result["daily_csv"],[str(path)])
        Journal(self.folder,["ROBOT"],"v",daily_dir=daily).finish("COMPLETE")
        self.assertFalse((self.folder/"report.pdf").exists())
        self.assertNotIn("report.pdf",(self.folder/"index.html").read_text())
        self.assertIn('href="../daily/2026-12-27.csv"',(self.folder/"index.html").read_text())
        second=Journal(self.folder.parent/"another",["ROBOT","MEETING"],"v",daily_dir=daily,room_check="light")
        second.record("ROBOT",dict(status="UNKNOWN",count=None,frame_counts=[2,2,3],reason="视角不一致,复查"),
                      captured_at="2026-12-27T23:59:59+08:00")
        second.record("MEETING",dict(status="OK",light="ON"),captured_at="2026-12-27T16:00:00Z")
        with path.open(encoding="utf-8-sig",newline="") as f:
            header,a,b=csv.reader(f)
        self.assertEqual(header,["检查时间","检查人","检查项目","检查情况"])
        self.assertEqual(a[:3],["2026-12-27 23:59:59","笨笨（宇树 AS2）","机器人数量"])
        self.assertIn("实见 2 台，登记 3 台，少 1 台",a[3])
        self.assertIn("2、2、3",b[3])
        self.assertIn("待复核",b[3])
        self.assertIn("视角不一致,复查",b[3])
        self.assertNotIn("UNKNOWN",b[3])
        self.assertIn("会议室照明,开灯",(daily/"2026-12-28.csv").read_text())
        second.finish("COMPLETE")
        self.assertIn("2、2、3",(second.folder/"index.html").read_text())

    def test_count_format_does_not_confuse_unobserved_with_no_robots(self):
        from as2_agent.inspection.report85 import inventory_text
        self.assertIn("实见 0 台",inventory_text("ROBOT",dict(status="MISMATCH",count=0)))
        self.assertIn("未取得有效观测",inventory_text("ROBOT",dict(status="UNKNOWN",count=None)))
        detail=inventory_text("ROBOT",dict(count=3,status="OK",raw_counts=[3,4,4],frame_counts=[3,3,3]))
        self.assertIn("3、4、4",detail)
        self.assertIn("3、3、3",detail)

    def test_blank_does_not_claim_measurements(self):
        journal = self.open()
        data = journal.finish("PARTIAL",export_pdf=True)
        self.assertEqual(json.loads((self.folder / "result.json").read_text()), data)
        self.assertEqual(data["completed"], [])
        self.assertEqual([data["zones"][z]["expected"] for z in self.zones], [2, 3, 1, 1, 1, None])
        for row in data["zones"].values():
            self.assertIsNone(row["count"])
            self.assertEqual(row["status"], "UNKNOWN")
            self.assertEqual(row["evidence"], [])
        self.assertEqual(data["zones"]["MEETING"]["people"], "UNKNOWN")
        self.assertTrue(data["started_at"].endswith("+08:00"))
        self.assertTrue(data["ended_at"].endswith("+08:00"))
        html = (self.folder / "index.html").read_text()
        self.assertIn("未检查", html)
        self.assertIn("笨笨（宇树 AS2）", html)
        self.assertIn("&lt;v1&gt;", html)
        self.assertNotIn("https://", html)
        self.assertTrue((self.folder / "report.pdf").read_bytes().startswith(b"%PDF-"))

    def test_cart_count_and_uncertain_range_are_distinct(self):
        j=self.open()
        pending=dict(box=[10,10,205,220],depth="FOREGROUND",visual_ok=True,
                     cart_returns=dict(hits=90,supported=True))
        frame=dict(visual_covered=True,boxes=[],pending=[pending])
        j.record("CART", dict(count=2,status="OK",count_source="STATIONARY_CART",
                              candidate_count=2,frames=[frame]), station="CART-C")
        row=j.finish("PARTIAL")["zones"]["CART"]
        self.assertEqual(row["count_source"],"STATIONARY_CART")
        self.assertEqual(row["candidate_count"],2)
        html=(self.folder/"index.html").read_text()
        self.assertIn("最近层待核实",html)
        self.assertNotIn("待确认候选",html)

    def test_robot_report_distinguishes_range_from_count(self):
        j=self.open()
        box=dict(box=[120,80,210,340],depth="OK",range_m=2.836,visual_ok=True)
        pending=dict(box=[300,90,390,450],depth="FOREGROUND",visual_ok=True)
        frame=dict(visual_covered=True,boxes=[box],pending=[pending])
        j.record("ROBOT",dict(status="OK",count=3,count_source="STATIONARY_ROBOT",
                              frames=[frame]),station="ROBOT-C")
        row=j.finish("PARTIAL")["zones"]["ROBOT"]
        self.assertEqual(row["count_source"],"STATIONARY_ROBOT")
        self.assertIn("2.84 米 / 最近层待核实",(self.folder/"index.html").read_text())

    def test_room_estimate_distinct_from_switch_and_no_person_boxes(self):
        j=self.open()
        j.record("MEETING",dict(status="OK",people="NOT_SEEN",door="CLOSED",
                                 light="ON",light_source="AMBIENT_ESTIMATE",
                                 frames=[dict(boxes=[dict(box=[12,34,56,78])])],
                                 room_samples=[dict(interior_visible=True,brightness=dict(median=160),
                                                    people_evidence=dict(yolo=0,qwen=1,local_review="EMPTY_SEAT"))]))
        row=j.finish("PARTIAL")["zones"]["MEETING"]
        self.assertEqual(row["light_source"],"AMBIENT_ESTIMATE")
        self.assertNotIn("frames",row)
        html=(self.folder/"index.html").read_text()
        self.assertIn("推测开灯",html)
        self.assertIn("局部复核为空椅或衣物",html)
        self.assertIn("160",html)
        self.assertNotIn("12, 34, 56, 78",html)

    def test_closed_glass_estimate_does_not_claim_vacancy(self):
        j=self.open()
        j.record("MEETING",dict(status="UNKNOWN",people="UNKNOWN",door="CLOSED",door_source="LIDAR",
                                light="ON",light_source="GLASS_CALIBRATED",
                                room_samples=[dict(interior_visible=False,door="CLOSED",brightness=dict(median=182))]))
        row=j.finish("PARTIAL")["zones"]["MEETING"]
        self.assertEqual(row["status"],"UNKNOWN")
        html=(self.folder/"index.html").read_text()
        for phrase in ("推测开灯","关门对照估计","雷达判断门已关闭","门打开后再核实"):
            self.assertIn(phrase,html)
        self.assertNotIn("未见人",html)

    def test_torn_write_resume_partial_and_cancel(self):
        j = self.open()
        j.record("CART", dict(count=2, status="OK"), station="CART-C")
        log = self.folder / "events.jsonl"
        prefix = log.read_bytes()
        self.assertIn(b"CART-C", prefix)
        with log.open("ab") as f:
            f.write(b'{"zone":"ROBOT","reason":"\xe6')
        resumed = self.open()
        self.assertEqual(resumed.completed, {"CART"})
        resumed.record("ROBOT", dict(status="UNREACHED", count=0, reason="通道堵塞"))
        first = resumed.finish("PARTIAL")
        self.assertIsNone(first["zones"]["ROBOT"]["count"])
        self.assertEqual(first["completed"], ["CART"])
        with self.assertRaises(ValueError):
            Journal(self.folder, self.zones, "新底图")
        with self.assertRaises(ValueError):
            Journal(self.folder, ["CART"], "底图 <v1>")
        again = self.open()
        again.record("ROBOT", dict(count=2, status="UNKNOWN", reason="有遮挡"))
        last = again.finish("CANCELLED")
        self.assertEqual(last["started_at"], first["started_at"])
        self.assertEqual(last["completed"], ["CART", "ROBOT"])
        self.assertEqual(last["zones"]["CART"]["count"], 2)
        self.assertEqual(last["status"], "CANCELLED")
        self.assertTrue(log.read_bytes().startswith(prefix))
        self.assertTrue(all(json.loads(line) for line in log.read_bytes().splitlines()))
        sealed = self.open()
        self.assertEqual(sealed.finish("CANCELLED"), last)
        with self.assertRaises(RuntimeError):
            again.record("MEETING", {})
        self.assertIn("至少 2 台", (self.folder / "index.html").read_text())

    def test_explicit_reopen_after_cancel_preserves_history(self):
        j = self.open()
        j.record("CART", dict(status="OK", count=2))
        j.record("ROBOT", dict(status="UNREACHED", reason="CANCELLED"))
        j.finish("CANCELLED")
        reopened = self.open()
        self.assertEqual(reopened.completed, {"CART"})
        reopened.record("ROBOT", dict(status="OK", count=3))
        data = reopened.finish("PARTIAL")
        self.assertEqual(data["completed"], ["CART", "ROBOT"])
        self.assertIn("CANCELLED", (self.folder / "events.jsonl").read_text())

    def test_manual_sensor_stamp_and_private_frame_fields(self):
        j = Journal(self.folder, ["CART"], "v1")
        j.record("CART", dict(status="OK", count=2, visit=dict(mode="人工指定区域"),
                             frames=[dict(covered=True, image="PRIVATE", boxes=[])]),
                 sensor_time=123456, captured_at="2026-12-24T12:01:03.123+08:00")
        data = j.finish("COMPLETE")
        row = data["zones"]["CART"]
        self.assertEqual(row["evidence"][0]["sensor_time"], 123456)
        self.assertEqual(row["visit"]["mode"], "人工指定区域")
        self.assertNotIn("PRIVATE", (self.folder / "events.jsonl").read_text())
        self.assertIn("人工指定区域", (self.folder / "index.html").read_text())

    def test_station_images_redacted_and_never_added_as_counts(self):
        frame = np.indices((120, 240)).sum(axis=0) % 2 * 255
        bgr = np.repeat(frame[:, :, None], 3, axis=2).astype("uint8")
        j = self.open()
        j.record("CART", dict(status="OK", count=2, model="local"),
                 station="CART-C", image=bgr, pose=[1, 2, 3], captured_at="2026-01-01T19:02:03Z",
                 evidence=[dict(station="CART-L", image=bgr, sensor_time=4.5)])
        self.assertEqual(bgr.std(), 127.5)
        data = self.open().finish("PARTIAL")
        row = data["zones"]["CART"]
        self.assertEqual(row["count"], 2)
        self.assertEqual(data["route"], ["CART-C", "CART-L"])
        a, b = row["evidence"]
        self.assertEqual(a["captured_at"], "2026-01-02T03:02:03+08:00")
        self.assertEqual(a["pose"], [1, 2, 3])
        self.assertEqual(b["sensor_time"], 4.5)
        self.assertNotEqual(a["image"], b["image"])
        html = (self.folder / "index.html").read_text()
        for item in (a, b):
            self.assertIn(item["image"], html)
            self.assertLess(cv2.imread(str(self.folder / item["image"])).std(), 5)
        self.assertEqual(len(list((self.folder / "evidence").iterdir())), 2)

    def test_extinguishers_require_all_three_locations(self):
        j = self.open()
        for z in ("EXT-A","EXT-B"):
            j.record(z,dict(status="OK",count=1))
        partial=j.finish("PARTIAL")
        self.assertIsNone(partial["extinguishers"]["count"])
        self.assertEqual(partial["extinguishers"]["expected"],3)
        j.record("EXT-C",dict(status="OK",count=1))
        self.assertEqual(j.finish("COMPLETE")["extinguishers"]["count"],3)
        self.assertIn("应有 3 具",(self.folder/"index.html").read_text())

    def test_visual_extinguisher_count_does_not_claim_map_positions(self):
        j=self.open()
        for z in ("EXT-A","EXT-B","EXT-C"):
            j.record(z,dict(status="OK",count=1,count_source="VISUAL_INVENTORY"))
        summary=j.finish("COMPLETE")["extinguishers"]
        self.assertEqual(summary["count"],3)
        self.assertEqual(summary["note"],"各点画面均确认 1 具")
        self.assertNotIn("距离待复核",(self.folder/"index.html").read_text())

    def test_quantity_and_unresolved_ranges_reported_separately(self):
        j=self.open()
        for z in ("EXT-A","EXT-B","EXT-C"):
            j.record(z,dict(status="OK",count=1,visit=dict(manual=True),
                            count_source="STATIONARY_EXT-A" if z=="EXT-A" else "VISUAL_EXT"))
        result=j.finish("COMPLETE")["extinguishers"]
        self.assertEqual(result["count"],3)
        self.assertEqual(result["unverified"],[])
        self.assertEqual(result["range_unresolved"],["EXT-B","EXT-C"])
        html=(self.folder/"index.html").read_text()
        self.assertIn("距离待复核",html)
        self.assertIn("盘点数量 3 具",html)
        self.assertEqual(html.count("视觉计数符合"),2)

    def test_extinguisher_placement_room_and_pdf(self):
        j = self.open()
        j.record("EXT-A", dict(status="MISMATCH", count=2))
        j.record("EXT-B", dict(status="MISMATCH", count=0))
        j.record("EXT-C", dict(status="OK", count=1))
        j.record("MEETING", dict(status="UNKNOWN", people="NOT_SEEN", light="UNKNOWN",
                                 reason="<script>逆光</script>"))
        data = j.finish("PARTIAL",export_pdf=True)
        self.assertEqual(data["mismatches"], 2)
        self.assertEqual(data["extinguishers"]["count"], 3)
        html = (self.folder / "index.html").read_text()
        self.assertNotIn("<script>", html)
        for label in ["总数符合，位置异常", "未见人", "会议室照明", "逆光"]:
            self.assertIn(label, html)
        if shutil.which("pdftotext"):
            pdf = subprocess.check_output(["pdftotext", str(self.folder / "report.pdf"), "-"])
            for label in ["总数符合，位置异常", "未见人", "会议室照明", "逆光"]:
                self.assertIn(label, "".join(pdf.decode().split()))

    def test_no_sample_metadata_does_not_create_a_visit_photo_or_a_count(self):
        j = self.open()
        j.record("CART", dict(status="OK", count=2, frames=None))
        j.record("ROBOT", dict(status="UNREACHED", reason="无路线"))
        data = j.finish("PARTIAL")
        self.assertIsNone(data["zones"]["CART"]["count"])
        self.assertEqual(data["zones"]["ROBOT"]["evidence"], [])
        self.assertEqual(data["route"], ["CART"])

    def test_empty_and_inconsistent_samples_cannot_pass(self):
        j = self.open()
        j.record("CART", dict(status="OK", count=None))
        j.record("ROBOT", dict(status="OK", count=3, frames=[]))
        j.record("MEETING", dict(status="OK", people="PRESENT", light="OFF", samples=0))
        data = j.finish("PARTIAL")
        for z in self.zones:
            self.assertEqual(data["zones"][z]["status"], "UNKNOWN")
            self.assertIsNone(data["zones"][z]["count"])
        self.assertEqual(data["zones"]["MEETING"]["light"], "UNKNOWN")
        self.assertIsNone(data["extinguishers"]["count"])


if __name__ == "__main__":
    unittest.main()
