"""Read-only station registration in the initial camera pose's odometry frame."""
import hashlib
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from as2_agent.navigation.grid50 import wrap
from as2_agent.navigation.maps57 import match60
from place47 import CELL, features, rot, transform, unpack


def support(tree, tf, cells):
    distances, ids = tree.query(transform(cells, tf))
    good = distances <= 1.7
    distinct = len(np.unique(ids[good]))
    return good, (good.mean() >= .70 and distinct >= .50 * len(cells)
                  and np.median(distances) <= 1.)


def register_views(fixed, views, check=None, *, diagnostic_poses=None):
    """Run the existing global search + rigid 2D ICP once on unique cells.

    Check each direction separately so a dense wall cannot outvote a bad view.
    Only matched cells can establish the required 2D spread.
    """
    info = dict(count=len(views), sizes=[len(v) for v in views])
    if len(views) < 2 or min(map(len, views)) < 12:
        return None, dict(info, reason="NEED_VIEW")
    joint = np.unique(np.vstack(views), axis=0)
    info["features"] = len(joint)
    try:
        tf = (match60(fixed, joint, info) if diagnostic_poses is None else
              match60(fixed, joint, info,diagnostic_poses=diagnostic_poses))
        if tf is None:
            return None, info
        tree = cKDTree(fixed)
        checks = [support(tree, tf, cells) for cells in views]
        info["ratios"] = [round(float(mask.mean()), 3) for mask, _ in checks]
        if check is not None:
            checks.append(support(tree, tf, check))
            info["latest_ratio"] = round(float(checks[-1][0].mean()), 3)
        if not all(ok for _, ok in checks):
            return None, dict(info, reason="VIEW_CONFLICT")
        matched = joint[support(tree, tf, joint)[0]]
        if np.linalg.eigvalsh(np.cov(matched.T))[0] < 9:
            return None, dict(info, reason="LINEAR_GEOMETRY")
        return tf, info
    except (np.linalg.LinAlgError, ValueError, cv2.error):
        return None, dict(info, reason="FIT_ERROR")


def relative(odom, origin):
    shift = (odom[:2] - origin[:2]) @ rot(origin[2]) / CELL
    return shift, wrap(odom[2] - origin[2])


class MultiView:
    """Use completed stationary views across verified turns, never across runs."""

    def __init__(self, path, revision):
        rows = unpack(path)
        if hashlib.sha256(rows.tobytes()).hexdigest() != revision:
            raise ValueError("示教底图版本不一致，请重新定位。")
        self.fixed = features(rows)
        self.tree = cKDTree(self.fixed)
        self.views = []
        self.turned = False
        self.pending = None
        self.last_hint = None
        self.interrupt()

    def interrupt(self):
        # A worker can finish amid a turn. Never consume its old result.
        if self.pending is not None:
            self.pending.cancel()
        self.pending = None
        self.window = []
        self.previous = self.verified = None
        self.info = dict(reason="WAIT_STILL", count=len(self.views))
        self.next_try = 0

    def hint(self, stamp):
        reason = self.info["reason"]
        if reason in ("CHECK_AGAIN", "VERIFIED", "MATCH"):
            return
        if self.last_hint is not None and stamp - self.last_hint < 6_000_000_000:
            return
        self.last_hint = stamp
        why = {
            "NEED_VIEW": "需要另一个方向的观测",
            "TOO_FEW_FEATURES": "稳定特征不足",
            "LINEAR_GEOMETRY": "特征主要沿一条直线分布",
            "AMBIGUOUS_POSE": "底图有多个相似位置",
            "VIEW_CONFLICT": "不同方向与底图不一致",
            "LOW_SCORE": "现有视角与底图吻合度不足",
        }.get(reason, "尚未确认联合定位")
        print(f"已保留 {len(self.views)} 个方向。{why}。周围留空时可缓慢原地转向另一侧的墙角或门框，"
              "与已采方向错开约 30°，停稳约 3 秒。", flush=True)

    def record(self, yaw, cells):
        # Keep the initial view, and count nearby headings only once.
        for i, (angle, _) in enumerate(self.views):
            delta = abs(wrap(yaw - angle))
            if delta < math.radians(20):
                if delta > math.radians(3) or (i == 0 and self.turned):
                    return cells  # Validate this scan without replacing the saved angle.
                self.views[i] = (angle, cells)
                return None
        self.views.append((yaw, cells))
        return None

    def update(self, g, origin, pool, diag):
        odom = np.array(g.diag["odom30"], float)
        stamp = g.diag["scan_ns"]
        if origin is not None and abs(wrap(odom[2] - origin[2])) > math.radians(5):
            self.turned = True
        pts = np.asarray(getattr(g, "place_features", ())).reshape(-1, 2)
        pts = pts[(abs(pts) < 48).all(axis=1)]
        if self.window:
            t, start, _ = self.window[0]
            if (not 0 < stamp - self.window[-1][0] <= 350_000_000 or stamp - t > 1_500_000_000
                    or math.dist(start[:2], odom[:2]) > .025 or abs(wrap(start[2] - odom[2])) > .025):
                self.interrupt()
        self.window.append((stamp, odom, pts.copy()))
        if origin is None:
            return None
        shift, yaw = relative(odom, origin)
        if self.pending is not None and self.pending.done():
            tf, self.info = self.pending.result()
            self.pending = None
            if not 0 < stamp - self.submitted <= 1_500_000_000:
                tf = None
                self.info["reason"] = "STALE_MATCH"
            if tf is not None:
                old = self.previous
                if (old is not None and np.linalg.norm(old[:2]-tf[:2]) <= 2
                        and abs(wrap(old[2]-tf[2])) <= math.radians(4)):
                    self.verified = tf
                    self.verified_at = self.submitted
                    self.info["reason"] = "VERIFIED"
                else:
                    self.verified = None
                    self.info["reason"] = "CHECK_AGAIN"
            else:
                self.verified = None
                self.next_try = stamp + 1_000_000_000
                self.hint(stamp)
            self.previous = tf
        if len(self.window) >= 5:
            samples = []
            for _, pose, scan in self.window:
                diff, angle = relative(pose, origin)
                xy = np.rint(scan @ rot(angle).T + diff).astype(np.int32)
                samples.append(np.unique(xy, axis=0))
            self.window.clear()
            cells, votes = np.unique(np.vstack(samples), axis=0, return_counts=True)
            cells = cells[votes >= 3]
            if len(cells) < 12:
                self.interrupt()
                self.info = dict(count=len(self.views), reason="TOO_FEW_FEATURES")
                self.hint(stamp)
            else:
                check = self.record(yaw, cells)
                if self.verified is not None and not support(self.tree, self.verified, cells)[1]:
                    self.interrupt()
                    self.info = dict(reason="VIEW_CONFLICT", count=len(self.views))
                # Store compact evidence for replay; no images or floor data.
                diag["station_view85"] = dict(yaw=round(yaw, 5), cells=cells.tolist())
                if len(self.views) < 2:
                    self.info = dict(count=1, reason="NEED_VIEW")
                    if self.turned or len(cells) < 36 or np.linalg.eigvalsh(np.cov(cells.T))[0] < 9:
                        self.hint(stamp)
                elif self.pending is None and stamp >= self.next_try:
                    views = [v for _, v in self.views]
                    self.pending = pool.submit(register_views, self.fixed, views, check)
                    self.submitted = stamp
                    if self.previous is None:
                        self.info = dict(reason="MATCHING", count=len(views))
        diag["multi_view85"] = self.info.copy()
        if self.verified is None or stamp - self.verified_at > 1_500_000_000:
            return None
        tf = self.verified
        xy = (shift @ rot(tf[2]).T + tf[:2]) * CELL
        return [*xy.tolist(), wrap(yaw + tf[2])]
