"""Hardware-free checks for the R6.62 pipeline and retreat geometry."""

import sys, unittest, time, os, threading, io, json
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base.parent / "core"), str(base.parent)]
import cv2
import numpy as np
import link43
import tests58
from as2_agent.navigation import maps57
from as2_agent.app import pipeline62
from as2_agent.navigation.boundary62 import classify, weak_pending, approach
from as2_agent.navigation.grid50 import Scene, N, rot, Map
from as2_agent.navigation.recovery57 import linear_exit, straight
from as2_agent.app.drive56 import verified
from as2_agent.navigation.field56 import cue


def data(pending=False, **kwargs):
    d = dict(
        decision="PENDING" if pending else "CONFIRMED",
        count=3 if pending else 10,
        points=801,
        kind42="BULK",
        sign=1,
        centre_mm=[380, -416, 590],
        cells=[[7, -4], [8, -4], [9, -5], [10, -5], [11, -5], [12, -5]],
        body_votes48=[[7, -4, 2], [8, -4, 1]],
    )
    d.update(kwargs)
    scan = [[0, 0, 0, 350, -200, 220, 500, 526, i, -4, 17] for i in (7, 7, 8)]
    return dict(
        path=dict(
            registered=True,
            near18_truncated=False,
            near18_total=3,
            near18=scan,
            evidence19=dict(clusters=[d]),
        )
    )


def scene():
    s = Scene(np.zeros((N, N), bool), np.ones((N, N), bool), yaw=0.8, rear=True)
    s.exit57 = True
    s.pose62 = np.zeros(3)
    s.live_grid62 = dict(occ=[], weak=[], drops=[])
    s.hits = np.array([[0.345, -0.213]]) @ rot(s.yaw).T
    k = tuple(s.cells(s.hits)[0])
    s.sources62 = {k: ([(0.35, -0.25, 0)], False, 0.5)}
    return s, k


class Geometry(unittest.TestCase):
    def test_station_rear_requires_recent_floor_in_same_atlas(self):
        from as2_agent.following.trail58 import stopped_floor,atlas_rear
        from as2_agent.navigation.grid50 import M
        from path6 import MID
        live=Scene(np.zeros((N,N),bool),np.ones((N,N),bool))
        live.history63=np.ones((2*MID+1,2*MID+1),bool)
        live.observed63=np.zeros_like(live.history63)
        live.revoked70=np.zeros_like(live.occ)
        live.floor_times85=np.full_like(live.occ,16.,float)
        pose=np.array([1.,.8,-1.134])
        odom=np.array([-3.,2.,.9])
        old=stopped_floor(live,pose,odom,20.,100000000000,"lab")
        live.history63[:]=False
        route=SimpleNamespace(distance=np.ones((160,160)),lo=np.array([-80,-80]),
                              fine_grid=(np.zeros((400,400),np.int8),np.array([-200,-200])))
        def check(stamp=177000000000,revision="lab",prev=old,here=pose):
            return atlas_rear(live,route,here,odom,stamp,revision,prev)
        self.assertTrue(check()["supported"])
        self.assertEqual(check()["known"],79)
        self.assertFalse(check(prev=None)["supported"])
        self.assertFalse(check(revision="other")["supported"])
        self.assertFalse(check(stamp=188000000000)["supported"])
        self.assertFalse(check(stamp=95000000000)["supported"])
        self.assertFalse(check(here=pose+[.4,0,0])["supported"])
        live.revoked70[M-10,M]=True
        self.assertFalse(check()["supported"])
        live.revoked70[:]=False
        route.fine_grid[0][:]=-1
        self.assertFalse(check()["supported"])
        route.fine_grid[0][:]=0
        route.distance[:]=0
        self.assertFalse(check()["supported"])
        self.assertFalse(live.history63.any())

    def test_rear_after_turn_checks_registration_corridor_and_stopped_odom(self):
        from as2_agent.following.trail58 import atlas_rear,stopped_floor
        from path6 import MID
        live=Scene(np.zeros((N,N),bool),np.ones((N,N),bool))
        live.history63=np.ones((2*MID+1,2*MID+1),bool)
        live.revoked70=np.zeros_like(live.occ)
        live.floor_times85=np.full(live.occ.shape,16.)
        old=stopped_floor(live,[0.,.24,0.],[0.,0.,0.],20.,100000000000,"lab")
        live.history63[:]=False
        old["start_odom"]=[0.,0.,0.]
        route=SimpleNamespace(distance=np.ones((160,160)),lo=np.array([-80,-80]),
                              fine_grid=(np.zeros((400,400),np.int8),np.array([-200,-200])))
        def check(stamp=177000000000):
            return atlas_rear(live,route,np.array([.15,-.04,-.54]),np.array([.15,-.04,-.54]),
                              stamp,"lab",old)
        self.assertTrue(check()["supported"])
        self.assertAlmostEqual(check()["alignment_m"],.24)
        route.fine_grid[0][175:195,223:236]=1
        self.assertFalse(check()["supported"])
        route.fine_grid[0][:]=0
        self.assertFalse(check(191000000000)["supported"])
        old["start_odom"]=[.21,0.,0.]
        self.assertFalse(check()["supported"])
        old["start_odom"]=[0.,0.,0.]
        old["pose"]=[0.,.50,0.]
        self.assertFalse(check()["supported"])

    def test_short_rear_uses_its_own_complete_measured_strip(self):
        from as2_agent.following.trail58 import Trail,atlas_rear
        from functools import partial
        from path6 import MID
        live=Scene(np.zeros((N,N),bool),np.ones((N,N),bool))
        live.history63=np.zeros((2*MID+1,2*MID+1),bool)
        live.revoked70=np.zeros_like(live.occ)
        live.live_grid62=dict(weak=[],occ=[],drops=[])
        old=dict(revision="lab",host=time.monotonic(),stamp=1,pose=[0.,0.,0.],odom=[0.,0.,0.],
                 samples=[[x*.05,y*.05,1.] for x in range(-10,-7) for y in range(-5,6)])
        route=SimpleNamespace(distance=np.ones((160,160)),lo=np.array([-80,-80]),
                              fine_grid=(np.zeros((400,400),np.int8),np.array([-200,-200])))
        live.rear_floor85=partial(atlas_rear,live,route,np.zeros(3),np.zeros(3),10,"lab",old,epoch=1,adaptive=True)
        row=dict(task=1,seq=5,back57=True,trail58=True,gap_ms=21,stamp_ns=10,
                 mission78=dict(kind="station"),strips57=dict(rear=dict(clear=False,raw_ok58=True,stamp58=10,points=0)),
                 path=dict(map47=dict(epoch=1),registered=True,scan_ns=10,
                           odom30=[0.,0.,0.],evidence19=dict(clusters=[])))
        self.assertTrue(Trail().check(row,live,None),row["rear58"])
        self.assertEqual(row["rear58"]["required_m"],.12)
        self.assertEqual(row["rear58"]["floor_source85"],"ATLAS_RECENT")
        live.live_grid62["drops"]=[[-9,0]]
        self.assertFalse(Trail().check(row,live,None))
        live.live_grid62["drops"]=[]
        old["revision"]="other"
        self.assertFalse(Trail().check(row,live,None))

    def test_atlas_support_cannot_override_a_current_return(self):
        from as2_agent.following.trail58 import Trail
        from path6 import MID
        s=Scene(np.zeros((N,N),bool),np.ones((N,N),bool))
        s.history63=np.zeros((2*MID+1,2*MID+1),bool)
        s.live_grid62=dict(weak=[],occ=[],drops=[])
        s.departure85="BACKUP"
        from as2_agent.following.trail58 import REAR,OUTSIDE,BRAKE_ROWS
        s.rear_floor85=dict(supported=True,known=79,stamp=10,epoch=1,
                            measured=np.vstack((REAR[OUTSIDE],BRAKE_ROWS)))
        rear=dict(clear=False,raw_ok58=True,stamp58=10,points=0)
        row=dict(task=1,seq=5,back57=True,trail58=True,gap_ms=21,stamp_ns=10,
                 mission78=dict(kind="station"),strips57=dict(rear=rear),
                 path=dict(map47=dict(epoch=1),registered=True,scan_ns=10,
                           odom30=[0.,0.,0.],evidence19=dict(clusters=[])))
        def accepted():
            return Trail().check(row,s,None)
        self.assertTrue(accepted())
        self.assertEqual(row["rear58"]["floor_source85"],"ATLAS_RECENT")
        del s.departure85
        self.assertTrue(accepted())
        rear["raw_ok58"]=False
        self.assertFalse(accepted())
        rear["raw_ok58"]=True
        for key in ("occ","weak","drops"):
            s.live_grid62[key]=[[-10,0]]
            self.assertFalse(accepted())
            s.live_grid62[key]=[]
        row["mission78"]["kind"]="approach"
        self.assertFalse(accepted())
        row["mission78"]["kind"]="station"
        s.rear_floor85["stamp"]=9
        self.assertFalse(accepted())

    def test_small_votes(self):
        self.assertEqual(classify(data()), {(7, -4), (8, -4)})
        for kw in [
            dict(kind42="WALL"),
            dict(sign=-1),
            dict(count=9),
            dict(points=99),
            dict(protect=True),
            dict(body_votes48=[[7, -4, 11], [8, -4, 1]]),
            dict(body_votes48=[]),
        ]:
            self.assertFalse(classify(data(**kw)))
        r = data()
        r["path"]["evidence19"]["clusters"].extend(
            data(kind42="WALL")["path"]["evidence19"]["clusters"]
        )
        self.assertFalse(classify(r))

    def test_fresh_pending_is_not_confirmation(self):
        self.assertFalse(classify(data(True)))
        self.assertFalse(weak_pending(data(True, sign=-1)))
        self.assertFalse(weak_pending(data(True, cells=[[7, -4], [7, -1]])))
        self.assertTrue(weak_pending(data(True)))
        r = data(True)
        r["path"]["near18"][0][-1] = 5
        self.assertFalse(weak_pending(r))
        r = data()
        r["path"]["near18_truncated"] = True
        self.assertFalse(classify(r))

    def test_soft_only(self):
        s, _ = scene()
        before = s.occ.copy()
        cost = s.cost.copy()
        approach(s, data(True))
        np.testing.assert_equal(s.occ, before)
        self.assertTrue((s.cost > cost).any())
        self.assertEqual(s.flank62, -1)

    def test_quantization(self):
        s, k = scene()
        leg = straight(s, -0.22)
        self.assertTrue(linear_exit(s, leg))
        s.sources62[k][0].append((0.38, -0.20, 0))
        self.assertFalse(linear_exit(s, leg))
        s.sources62 = {}
        self.assertFalse(linear_exit(s, leg))

    def test_no_turn_no_advance(self):
        s, k = scene()
        s.review62 = {k}
        s.sources62[k] = ([(0.35, -0.20, 0)], True, 0.4)
        self.assertTrue(linear_exit(s, straight(s, -0.22)))
        self.assertFalse(linear_exit(s, straight(s, 0.05)))
        path = straight(s, -0.22)
        path[-1, 2] += 0.01
        self.assertFalse(linear_exit(s, path))
        for x, y, soft, age in [
            (0.35, -0.2, True, 0),
            (0.35, -0.2, False, 0.4),
            (0.35, -0.1, True, 0.4),
            (-0.35, -0.2, True, 0.4),
        ]:
            s.sources62[k] = ([(x, y, 0)], soft, age)
            self.assertFalse(linear_exit(s, straight(s, -0.22)))

    def test_direct_veto(self):
        for key in ("weak", "occ", "drops"):
            for cell in ([7, -4], [-12, 3]):
                s, k = scene()
                s.live_grid62[key] = [cell]
                self.assertFalse(linear_exit(s, straight(s, -0.22)))
        s, k = scene()
        s.rear = False
        self.assertFalse(linear_exit(s, straight(s, -0.22)))

    def test_votes_and_hard_override(self):
        point = np.array([[0.35, -0.2]])
        empty = np.empty((0, 2))
        for mode in ("clear", "hard", "gap", "pending", "guard", "mixed"):
            m = Map()
            for i in range(5):
                hits = point if not i or (mode == "mixed" and i == 2) else empty
                s = m.update(
                    np.zeros(3),
                    1 + 0.1 * i,
                    hits,
                    point,
                    np.vstack(
                        [point + [0.0, -0.05], point if mode == "pending" else hits]
                    ),
                    i == 0,
                    bulk=hits,
                    other=empty,
                    fringe62=np.full(len(hits), mode != "hard" and i == 0, bool),
                    consecutive62=mode != "gap" or i != 3,
                    review62=point if mode == "pending" else None,
                    guard=point if mode == "guard" else empty,
                )
            self.assertEqual(
                bool(s.occ[tuple(s.cells(point)[0])]), mode != "clear", mode
            )
            self.assertEqual(bool(s.review62), mode == "pending", mode)

    def test_stop_display(self):
        r = dict(
            follow6=dict(why="PATH_BLOCKED"),
            nav50=dict(
                attempt60=dict(phase="SWEEP_VETO"), edge62=dict(exit="OCCUPIED")
            ),
        )
        self.assertEqual(cue(r, {"why": "WAIT_FRESH"})[0], "EXIT / OCCUPIED")
        self.assertEqual(cue(r, {"fault35": "STATE_ERROR"})[0], "FAULT / Q SAVE")

    def test_segment_feedback_and_retry(self):
        # Front guard projection, a new obstacle before first motion, then a clear reverse.
        h = tests58.Checks58()
        h.setUp()
        h.warm()
        original = maps57.integrate
        n = 0

        def margin(s, r):
            original(s, r)
            s.hits = np.array([[0.345, -0.213]]) @ rot(s.yaw).T
            x = s.pose62[0]
            src = (x + 0.35, -0.20 if n == 1 else -0.25, 0.0)
            s.sources62 = {tuple(s.cells(s.hits)[0]): ([src], False, 0.0)}

        x = 0.0
        plans = []
        seen_backup = False
        with patch.object(maps57, "integrate", margin):
            for n in range(90):
                p = h.feed(x, run=True, blocked=False)
                a = h.r["nav50"]
                plans.append(a["mode"])
                if n == 1:
                    self.assertFalse(p["valid"])
                if p.get("cmd", [0])[0] < 0:
                    self.assertTrue(verified(p))
                x += min(0, h.guard.last[0]) * 0.1
                if plans[-1] == "BACKUP":
                    seen_backup = True
                if seen_backup and plans[-1] == "PREPARE_BACKUP":
                    break
        self.assertEqual(plans[-1], "PREPARE_BACKUP", plans)
        self.assertTrue(-0.21 < x < -0.16, (x, plans))
        for _ in range(90):
            h.feed(x, run=True, blocked=False)
            mode = h.r["nav50"]["mode"]
            x += min(0, h.guard.last[0]) * 0.1
            if mode == "DRIVE":
                break
        self.assertEqual(mode, "DRIVE")


class Pipeline(unittest.TestCase):
    def test_dense_station_parallel_review_preserves_history_and_grid(self):
        from strict32 import Strict32
        from concurrent.futures import ThreadPoolExecutor
        rng=np.random.default_rng(171)
        y=rng.integers(-250,1050,16882)
        h=rng.integers(200,710,len(y))
        x=np.rint(705+.55*y+rng.normal(0,19,len(y)))
        p=np.column_stack((x,y,h-320,h,np.ones(len(y)))).astype(np.int32)
        rays=dict(laser_xyz=p[:,:3].astype(np.float32)*.001,
                  ring=(h//10).astype(np.uint16),intensity=np.full(len(y),15),
                  protected=np.zeros(len(y),bool))
        baseline,live=[Strict32(filter_body=True,corner_review=True) for _ in range(2)]
        with ThreadPoolExecutor(1) as pool,patch.object(pool,"submit",wraps=pool.submit) as submit:
            live.front_pool=pool
            for i in [*range(1,12),13]:
                a,b=[obj.scan(p,i,i*.1,i*100_000_000,(0,0,0),[0,0,-.32],
                              rays=rays,pose=[0,0,0]) for obj in (baseline,live)]
                np.testing.assert_array_equal(a[0],b[0])
                np.testing.assert_array_equal(a[1],b[1])
                self.assertEqual(a[2],b[2])
                if i==13:
                    self.assertFalse(b[2]["confirmed"])
            self.assertEqual(submit.call_count,12)

    def test_station_does_not_take_old_pair_during_newer_decode(self):
        fds,jpg=self.pair()
        decoding=threading.Event()
        release=threading.Event()
        decode=cv2.imdecode
        def gated(*args):
            if hold.is_set():
                decoding.set()
                release.wait(2.)
            return decode(*args)
        hold=threading.Event()
        with patch.object(cv2,"imdecode",gated):
            w=pipeline62.Latest(fds,lambda *a:a,station=True)
            self.addCleanup(w.close)
            self.addCleanup(release.set)
            for seq in (1,2):
                link43.put(fds["lidar"],"lidar",seq,seq,seq,seq*1000,b"laser")
                link43.put(fds["camera"],"camera",seq,seq+.02,seq,seq*1000,jpg)
                if seq==1:
                    self.assertTrue(w.wait_ready(2.))
                    hold.set()
            self.assertTrue(decoding.wait(2.))
            self.assertIsNone(w.take())
            release.set()
            item=self.take(w)
            self.assertEqual(item[0][0],2)
            self.assertEqual(item[2].result(),(b"laser",2000,2,2))
            self.assertEqual(w.overwritten,1)

    def test_dense_near_audit_uses_exact_log_subset(self):
        from as2_agent.perception.echoes63 import log_near
        rows=np.zeros((16882,11),np.int64)
        rows[2200::3,3:5]=[360,-210]
        self.assertEqual(log_near(dict(near18=rows)),log_near(dict(near18=rows.tolist())))

    def pair(self):
        fds = {k: link43.allocate(k) for k in ("camera", "lidar")}
        for fd in fds.values():
            self.addCleanup(os.close, fd)
        jpg = cv2.imencode(".jpg", np.zeros((32, 48, 3), np.uint8))[1].tobytes()
        return fds, jpg

    def take(self, p):
        end = time.monotonic() + 3
        while time.monotonic() < end:
            a = p.take()
            if a:
                return a
            time.sleep(0.002)
        self.fail("pair not returned")

    def test_delivery(self):
        from as2_agent.diagnostics.audit62 import feedback_intervals

        q = [
            dict(t=0.02, event="MOVE", cmd=[-0.05, 0, 0], code=0, seq=11),
            dict(t=0.12, event="MOVE", cmd=[-0.05, 0, 0], code=0, seq=12),
            dict(t=0.20, event="STOP"),
        ]
        states = [
            dict(t=i * 0.05, heading=0, position=[-0.0025 * i, 0]) for i in range(5)
        ]
        self.assertEqual(feedback_intervals(q, states)[0]["net_back_m"], 0.01)
        self.assertIsNone(feedback_intervals(q, [])[0]["net_back_m"])
        for x in q:
            x["code"] = 1
        self.assertFalse(feedback_intervals(q, states))

    def test_live_options_offline(self):
        from as2_agent.app import preview50
        from as2_agent.app import panel56

        flags = "--auto-follow --auto-low --auto-search --search-step --allow-reverse --rear-trail".split()
        argv = [
            "preview50.py",
            "--live",
            *flags,
            "--front-gap",
            "0.50",
            "--width",
            "720",
            "跟随穿深色上衣的人",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.dict(os.environ, {"DISPLAY": ":0", "DASHSCOPE_API_KEY": "stub"}),
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(panel56.subprocess, "Popen") as start,
        ):
            a = preview50.parse()
            panel56.start(a, base, "follow")
            cmd = start.call_args.args[0]
            self.assertTrue(set(flags).issubset(cmd))
            self.assertEqual(float(cmd[cmd.index("--max-forward")+1]), .90)
            self.assertEqual(a.distance, 0.86)
            self.assertEqual(a.seconds, 0.0)
            self.assertNotIn("DASHSCOPE_API_KEY", start.call_args.kwargs["env"])

    def test_prefetch_and_binding(self):
        fds, jpg = self.pair()
        started = threading.Event()

        def prep(*a):
            started.set()
            return a

        w = pipeline62.Latest(fds, prep)
        self.addCleanup(w.close)
        link43.put(fds["lidar"], "lidar", 1, 1, 1, 1000, b"scan")
        self.assertTrue(started.wait(2))
        self.assertIsNone(w.take())
        link43.put(fds["camera"], "camera", 1, 1.025, 1, 1000, jpg)
        self.assertTrue(w.wait_ready(2.))
        a = self.take(w)
        self.assertFalse(w.wait_ready(.001))
        self.assertEqual(a[2].result(), (b"scan", 1000, 1, 1))
        self.assertEqual(a[1].shape, (32, 48, 3))
        self.assertEqual(w.paired, 1)

    def test_detector_ahead_rechecks_size_and_drops_superseded_images(self):
        fds, jpg = self.pair()
        ready = threading.Event()
        calls = []
        def infer(frame, size):
            calls.append((frame, size))
            ready.set()
            return frame, size
        w = pipeline62.Latest(fds, lambda *a: a, detect=infer, size=lambda: 512)
        self.addCleanup(w.close)
        for seq in (1, 2):
            ready.clear()
            link43.put(fds["lidar"], "lidar", seq, seq, seq, seq*1000, b"scan")
            link43.put(fds["camera"], "camera", seq, seq+.025, seq, seq*1000, jpg)
            self.assertTrue(ready.wait(2))
        a = self.take(w)
        self.assertEqual(w.overwritten, 1)
        self.assertEqual(a[0][0], 2)
        self.assertIs(a[1], calls[1][0])
        self.assertIs(w.prediction(a[5], a[1], 512)[0], a[1])
        self.assertEqual(len(calls), 2)
        self.assertEqual(w.prediction(a[5], a[1], 640)[1], 640)
        self.assertEqual(len(calls), 3)

    def test_mixed_scan_is_rejected(self):
        fds, jpg = self.pair()
        ev = threading.Event()
        w = pipeline62.Latest(fds, lambda *a: ev.set())
        self.addCleanup(w.close)
        link43.put(fds["lidar"], "lidar", 1, 1, 1, 1000, b"A")
        self.assertTrue(ev.wait(2))
        link43.put(fds["lidar"], "lidar", 1, 1, 1, 1000, b"B")
        link43.put(fds["camera"], "camera", 1, 1.025, 1, 1000, jpg)
        with self.assertRaisesRegex(ValueError, "MIXED_SCAN62"):
            self.take(w)

    def test_background_order(self):
        b = pipeline62.Background(SimpleNamespace(finish=lambda: None))
        f = io.StringIO()
        for i in range(100):
            b.log(f, dict(seq=i))
        b.close()
        self.assertLessEqual(b.peak, 24)
        self.assertEqual(
            [json.loads(q)["seq"] for q in f.getvalue().splitlines()], list(range(100))
        )

    def test_isolated_match(self):
        x = np.random.default_rng(6).integers(-34, 35, (155, 2)).astype(float)
        rec = {}
        expected = maps57.match60(x, x, rec)
        with pipeline62.isolated() as pool:
            self.assertNotEqual(os.getpid(), pool.submit(os.getpid).result(timeout=10))
            out, stats = pool.submit(pipeline62.fit, x, x).result(timeout=10)
        self.assertIn("elapsed_ms62", stats)
        self.assertIsNotNone(expected)
        self.assertAlmostEqual(stats["score"], rec["score"], places=5)
        for a, b in zip(out, expected):
            np.testing.assert_allclose(a, b, atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
