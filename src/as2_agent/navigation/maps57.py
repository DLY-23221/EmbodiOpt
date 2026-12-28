"""Build a single planning snapshot from the environment map and aligned archive."""

from pathlib import Path
import numpy as np
import math, cv2, zipfile, hashlib, time
from place47 import image_points
from scipy.spatial import cKDTree
from place47 import Place, valid, features, unpack, similar, rot, CELL
from as2_agent.navigation.grid50 import D, inside, distances
from as2_agent.mapping.archive74 import boundary76
from as2_agent.mapping.atlas76 import fragments, compose, register


MATCH_MIN_SCORE = 0.60
MATCH_SCORE_GAP = 0.08


def _map_pose(loc,yaw):
    return [*(loc * CELL).tolist(), math.remainder(yaw,math.tau)]


def score60(tree,live,yaw,shift):
    """Score a fixed pose in grid cells with the same tests used after ICP."""
    dist,idx=tree.query(live @ rot(yaw).T + shift)
    ok=dist<=1.7
    if ok.mean()<0.70 or len(np.unique(idx[ok]))<0.50*len(live):
        return None
    return float(np.exp(-0.5*dist**2).mean())


def match60(fixed, live, record, *, diagnostic_poses=None, template_limit=110):
    """No shared odom origin assumed. Reject ambiguous/low-structure matches."""
    if min(len(fixed), len(live)) < 36:
        record.update(reason="TOO_FEW_FEATURES")
        return None
    if min(np.linalg.eigvalsh(np.cov(live.T))) < 9:
        record.update(reason="LINEAR_GEOMETRY")
        return None
    dst, lo = image_points(fixed)
    pad = template_limit // 2 + 5
    dst = np.pad(dst, pad)
    dst = cv2.GaussianBlur(dst, (5, 5), 0.85)
    options = []
    center = live.mean(axis=0)
    for deg in range(-180, 180, 5):
        a = math.radians(deg)
        q = (live - center) @ rot(a).T
        tmp, l = image_points(q)
        if max(tmp.shape) > template_limit:
            continue
        tmp = cv2.GaussianBlur(np.pad(tmp, 2), (5, 5), 0.85)
        scores = cv2.matchTemplate(dst, tmp, cv2.TM_CCORR_NORMED)
        for _ in range(2):
            _, value, _, (j, i) = cv2.minMaxLoc(scores)
            origin = (np.array([i, j]) + lo - pad - l + 2) * 2
            options.append((value, a, origin))
            scores[max(0, i - 5) : i + 6, max(0, j - 5) : j + 6] = 0
    if not options:
        record.update(reason="EXTENT")
        return None
    tree = cKDTree(fixed)
    results = []
    for quality, yaw, origin in sorted(options, key=lambda p: -p[0])[:24]:
        if quality < 0.36:
            continue
        shift = origin - center @ rot(yaw).T
        for _ in range(8):
            x = live @ rot(yaw).T + shift
            dist, idx = tree.query(x)
            ok = dist <= 3.0
            if ok.sum() < 30:
                break
            a = live[ok].astype(float)
            b = fixed[idx[ok]].astype(float)
            u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
            if np.linalg.det(u @ vt) < 0:
                u[:, -1] *= -1
            mat = u @ vt
            yaw = math.atan2(mat[0, 1], mat[0, 0])
            shift = b.mean(0) - a.mean(0) @ mat
        score = score60(tree,live,yaw,shift)
        if score is None:
            continue
        results.append((score, np.array([*shift, yaw])))
    results.sort(key=lambda p: -p[0])
    if diagnostic_poses is not None:
        diagnostic_poses.extend(results)
    record.update(
        correlation=round(float(max(u[0] for u in options)), 4),
        poses=len(results),
        score=round(results[0][0], 5) if results else 0.0,
    )
    if not results or results[0][0] < MATCH_MIN_SCORE:
        record.update(reason="LOW_SCORE")
        return None
    score, tf = results[0]
    if any(score - s < MATCH_SCORE_GAP and not similar(tf, f) for s, f in results[1:]):
        record.update(reason="AMBIGUOUS_POSE")
        return None
    record.update(reason="MATCH")
    return tf


def winner60(matches):
    # Retain the same separation threshold used to disambiguate poses.
    rank = sorted(matches, key=lambda v: -v[3])
    if not rank or (len(rank) > 1 and rank[0][3] - rank[1][3] < 0.08):
        return None
    return rank[0][:3]


class Catalogue(Place):
    # A startup fragment cannot become an unmatchable permanent base.
    min_seed_features = 36

    def __init__(self, base, name, run):
        self.base57 = Path(base)
        self.explicit = name
        self.footprint_check = None
        self.run57 = run
        self.published = None
        self.proof70 = None
        self.conflicts70 = 0
        self.source = None
        self.hyp = None
        self.trials = 0
        self.audit60 = []
        self.last60 = {}
        self.cache60 = {}
        self.next_catalogue63 = 0.
        self.deferred63 = 0
        self.local_epoch = None
        self.previous74 = None
        self.joins74 = []
        self.registration76 = []
        self.anchor76 = self.support76 = self.known76 = None
        self.anchor_tree76 = None
        self.history76 = self.history_hyp76 = None
        self.inconsistent76 = None
        self.disputed76 = None
        self.pending_history76 = None
        self.cursor76 = 0
        super().__init__(self.base57 / "as2_shared", name or run, run)
        self.fragments76 = list(fragments(self.folder)) if name else []

    def record76(self, reason, **data):
        self.registration76.append(dict(epoch=self.local_epoch, sample=self.count,
                                        reason=reason, **data))
        del self.registration76[:-256]

    def history_match(self, live, audit):
        # One extra candidate at most, on the archive worker. No fragment is
        # published to the planner, including when it matches twice.
        if (not self.fragments76 or self.history76 or self.anchor76 is not None
                or self.disputed76 is not None):
            return
        prior = self.history_hyp76
        self.history_hyp76 = None
        if prior:
            path = prior[0]
        else:
            path = self.fragments76[self.cursor76 % len(self.fragments76)]
            self.cursor76 += 1
        rec = dict(file=str(path.relative_to(self.base57)), history76=True)
        audit["candidates"].append(rec)
        try:
            rows = unpack(path)
            sig = hashlib.sha256(rows.tobytes()).hexdigest()
            points = features(rows)
            rec["features"] = len(points)
            tf = self.fit76(points, live, rec)
        except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile, cv2.error, np.linalg.LinAlgError):
            rec.update(reason="INVALID_MAP")
            return
        if tf is None:
            return
        if prior and prior[2] == sig and similar(prior[1], tf) and self.count == prior[3]+15:
            self.history76 = dict(file=path.name, digest=sig, transform=tf.tolist())
            self.record76("HISTORY_LOCATED",file=path.name)
        else:
            self.history_hyp76 = (path,tf,sig,self.count)

    def fit76(self, landmarks, live, rec):
        if getattr(self, "matcher62", None) is None:
            return match60(landmarks, live, rec)
        from as2_agent.app.pipeline62 import fit
        self.matching62 = True
        try:
            tf, stats = self.matcher62.submit(fit, landmarks, live).result()
            rec.update(stats)
            return tf
        finally:
            self.matching62 = False

    def finish(self):
        if self.epoch is None:
            return
        details = {}
        tf = self.anchor76
        # A pending disagreement is not permission to append a whole run.
        if self.conflicts70 or self.inconsistent76 is not None or self.disputed76 is not None:
            self.tf = tf = None
        if self.history76:
            details["history76"] = self.history76
            if (self.tf is None and tf is None and self.old is not None
                    and not self.conflicts70 and self.inconsistent76 is None and self.disputed76 is None):
                # A local match cannot establish the fragment's global origin.
                # Require a second, independent registration to the named base.
                path = self.folder / self.history76["file"]
                try:
                    rows = unpack(path)
                    if hashlib.sha256(rows.tobytes()).hexdigest() == self.history76["digest"]:
                        link, info = register(self.old, rows)
                        self.history76["base"] = info
                        if link is not None:
                            tf = compose(np.asarray(self.history76["transform"]), link)
                except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile, cv2.error, np.linalg.LinAlgError):
                    self.history76["base"] = dict(reason="INVALID_MAP")
        if tf is not None and self.tf is None:
            details["archive_only76"] = True
        super().finish(archive_tf=tf,details=details)
        self.anchor76 = self.support76 = self.known76 = None
        self.anchor_tree76 = None
        self.history76 = self.history_hyp76 = None
        self.inconsistent76 = None
        self.disputed76 = self.pending_history76 = None

    def candidates(self):
        roots = [
            self.base57 / "as2_shared",
            self.base57 / "as2",
            *sorted(self.base57.glob("as2_nav*")),
            *sorted(self.base57.glob("as2_shadow*")),
        ]
        seen = set()
        for base in roots:
            for path in sorted(base.glob("*/current.npz")):
                k = path.parent.name
                if not valid(k) or k in seen or (self.explicit and k != self.explicit):
                    continue
                seen.add(k)
                yield path

    def add(self, g):
        info = g.diag.get("map47")
        if not info:
            return
        if self.local_epoch != info["epoch"] or self.epoch is None:
            join = False
            if self.epoch is not None:
                decision = boundary76(self.previous74,g.diag,info["epoch"]-self.local_epoch)
                self.joins74.append(dict(decision,previous=self.local_epoch,epoch=info["epoch"]))
                join = decision["joined"]
            # Never publish the previous epoch's floor, pose proof or match
            # hypothesis. Only the ongoing archive's observations may survive.
            self.proof70 = None
            self.hyp = self.published = self.source = self.prior = None
            self.last60 = {}
            if self.epoch is not None and not join:
                self.finish()
                self.folder = self.base57 / "as2_shared" / (self.explicit or self.run57)
                self.name = self.folder.name
                self.folder.mkdir(parents=True, exist_ok=True)
                self.base = self.folder / "current.npz"
                self.load_prior()
            if not join:
                self.conflicts70 = 0
            self.tf = None
            self.history_hyp76 = None
            self.pending_history76 = None
            if join:
                self.status = "LOCATING" if self.old is not None else "NEW"
            self.local_epoch = info["epoch"]
        self.previous74 = {key:g.diag.get(key) for key in
                           ("state_t","scan_ns","odom30","registered","short31","evidence19")}
        # Route named and automatic registration through the same matcher.
        old = self.old
        try:
            if getattr(self, "tf", None) is None:
                self.old = None
            super().add(g,archive_epoch=self.epoch)
        finally:
            self.old = old
        if self.count == 1 and old is not None:
            self.status = "LOCATING"
        if self.tf is None and self.count % 15 == 0 and not self.invalid:
            self.locate76(g)
        elif self.pending_history76 is not None:
            # Do not chain two template searches in one sensor interval.
            live, audit = self.pending_history76
            self.pending_history76 = None
            self.history_match(live,audit)
            if self.history76:
                self.status = audit["result"] = "HISTORY_LOCAL"
        self.refresh76(g)

    def locate76(self, g):
        # Live broad searches compete for CPU with perception. Keep collecting
        # the current map above, and never defer a second alignment observation.
        broad = getattr(self, "matcher62", None) is not None and not self.explicit
        if broad and self.hyp is None and time.monotonic() < self.next_catalogue63:
            self.deferred63 += 1
            return
        # Never overwrite an old map on a single transform, or on ambiguous scenes.
        origin = self.origin
        shift = (
            (np.asarray(g.diag["odom30"][:2]) - origin[:2]) @ rot(origin[2]) / CELL
        )
        live = features(self.table)
        live = live[(abs(live - shift) < 48).all(axis=1)]
        info60 = dict(
            epoch=self.local_epoch, sample=self.count, features=len(live), candidates=[]
        )
        self.audit60.append(info60)
        if len(self.audit60) > 512:
            del self.audit60[0]
        if len(live) < 36:
            self.hyp = None
            if self.anchor76 is None:
                self.status = "TOO_FEW_LIVE_FEATURES"
            info60["result"] = "TOO_FEW_LIVE_FEATURES"
            self.last60 = info60
            return
        matches = []
        hashes = set()
        for path in self.candidates():
            rec = dict(file=str(path.relative_to(self.base57)))
            info60["candidates"].append(rec)
            try:
                ts = path.stat().st_mtime_ns
                if path not in self.cache60 or self.cache60[path][0] != ts:
                    rows = unpack(path)
                    sig = hashlib.sha256(rows.tobytes()).digest()
                    if len(self.cache60) >= 48:
                        self.cache60.clear()
                    self.cache60[path] = (ts, rows, sig, features(rows))
                _, rows, sig, landmarks = self.cache60[path]
                if sig in hashes:
                    rec.update(reason="IDENTICAL_COPY")
                    continue
                hashes.add(sig)
                self.trials += 1
                rec.update(features=len(landmarks))
                tf = self.fit76(landmarks,live,rec)
                if tf is not None and self.footprint_check is not None:
                    # A stationary pair can repeat the same alias. Validate
                    # the dog at this scan, not the archive's odometry origin.
                    loc = shift @ rot(tf[2]).T + tf[:2]
                    pose = _map_pose(loc,tf[2]+g.diag["odom30"][2]-origin[2])
                    rec["pose_m_rad"] = pose
                    if not self.footprint_check(pose):
                        rec["reason"] = "FOOTPRINT_BLOCKED"
                        continue
            except (
                OSError,
                ValueError,
                KeyError,
                EOFError,
                zipfile.BadZipFile,
                cv2.error,
                np.linalg.LinAlgError,
            ) as exc:
                rec.update(reason="INVALID_MAP", error=type(exc).__name__)
                continue
            if tf is not None:
                matches.append((path, tf, rows, rec["score"]))
        if broad:
            self.next_catalogue63 = time.monotonic() + 8.
        best = winner60(matches)
        if best is None:
            self.status = "AMBIGUOUS_MAP" if matches else "NEW"
            if self.anchor76 is not None:
                self.status = "EXTENDING"
            elif not matches and self.old is not None:
                if self.fragments76 and not self.history76:
                    self.pending_history76 = live, info60
                self.status = "HISTORY_LOCAL" if self.history76 else "LOCATING"
            self.hyp = None
            info60["result"] = (
                "AMBIGUOUS_MAP"
                if matches
                else ("NO_MATCH" if info60["candidates"] else "NO_ARCHIVE")
            )
            self.last60 = info60
            return
        path, tf, rows = best
        reference = self.anchor76 if self.anchor76 is not None else self.disputed76
        if reference is not None and not similar(reference,tf):
            self.hyp = None
            info60["result"] = "INCONSISTENT_POSE"
            self.last60 = info60
            self.record76("INCONSISTENT_POSE")
            if self.inconsistent76 is not None and similar(self.inconsistent76,tf):
                self.forget_alignment()
            else:
                self.inconsistent76 = tf
            return
        self.inconsistent76 = None
        info60["best"] = str(path.relative_to(self.base57))
        self.status = "LOCATING"
        if (
            self.hyp
            and self.hyp[0] == path
            and self.hyp[2] == hashlib.sha256(rows.tobytes()).digest()
            and similar(self.hyp[1], tf)
        ):
            new = self.base57 / "as2_shared" / path.parent.name
            new.mkdir(parents=True, exist_ok=True)
            old_partial = self.folder / f"{self.run}_{self.epoch}_partial.npz"
            self.folder = new
            self.name = new.name
            self.base = new / "current.npz"
            self.old = rows
            self.tf = tf
            self.disputed76 = None
            self.known76 = cKDTree(rows[(rows[:,2:]>=3).any(axis=1),:2])
            self.history76 = self.history_hyp76 = None
            self.record76("ALIGNED",transform=tf.tolist())
            self.source = str(path.relative_to(self.base57))
            self.prior = (
                self.origin.copy(),
                tf.copy(),
                cKDTree(features(rows)),
                self.local_epoch,
            )
            # Two concordant fits of accumulated landmarks anchor only
            # the archive. Live ground still needs a fresh scan below.
            if self.anchor76 is None:
                self.anchor76 = tf.copy()
                self.anchor_tree76 = self.prior[2]
                self.support76 = shift
            self.status = "ALIGNED"
            old_partial.unlink(missing_ok=True)
        self.hyp = path, tf, hashlib.sha256(rows.tobytes()).digest()
        info60["result"] = self.status
        self.last60 = info60

    def refresh76(self, g):
        if self.tf is not None and (self.published is None or self.count % 60 == 0):
            from place47 import merge
            # Rebuild from the original base and the session delta. Never
            # add the same observations twice, including at final commit.
            old = merge(self.old, self.table, self.tf)
            # Publish immutable spatial indices to the planner. Recheck alignment periodically.
            obstacles = (old[:, 4] > 0) | (old[:, 3] > old[:, 2])
            # Keep only repeated, uncontradicted floor inside the measured
            # footprint. Erode in the archive worker, outside the control loop.
            floor = old[(old[:, 2] >= 5) & (old[:, 3] == 0) & (old[:, 4] == 0), :2]
            inside_floor = cKDTree(floor).query_ball_point(floor, 1.42, return_length=True) == 9
            trees = tuple(
                cKDTree(old[mask, :2])
                for mask in (obstacles, (~obstacles) & (old[:, 2] >= 3),
                             (old[:, 2] == 0) & (old[:, 3] >= 10) & (old[:, 4] >= 10))
            ) + (cKDTree(floor[inside_floor]),)
            # Only obstacles already present in the base can become static.
            # A transient hit in this run must still expire in the local map.
            base = self.old
            fixed = (base[:, 2] == 0) & (base[:, 3] >= 10) & (base[:, 4] >= 10)
            static = base[fixed, :2]
            static = static[np.isfinite(trees[2].query(static, distance_upper_bound=.5)[0])]
            trees = trees[:2] + (cKDTree(static), trees[3])
            self.published = (
                self.local_epoch,
                self.origin.copy(),
                self.tf.copy(),
                trees,
                self.name,
            )
        if (self.tf is not None or self.anchor76 is not None) and self.count % 5 == 0:
            # Accumulated points can hide pose drift. Check the *current*
            # independent two-height returns against the fixed landmarks.
            pts = getattr(g, "place_features", np.empty((0, 2)))
            pts = pts[(np.abs(pts) < 48).all(axis=1)]
            if len(pts) >= 36 and g.diag.get("registered"):
                x, y, yaw = g.diag["odom30"]
                shift = (np.array([x,y])-self.origin[:2]) @ rot(self.origin[2]) / CELL
                frame = self.tf if self.tf is not None else self.anchor76
                loc = shift @ rot(frame[2]).T + frame[:2]
                query = pts @ rot(frame[2]+yaw-self.origin[2]).T + loc
                tree = self.prior[2] if self.prior else self.anchor_tree76
                dist = tree.query(query)[0]
                good = dist <= 1.7
                self.proof70 = None
                if (self.tf is not None and good.mean() >= .70 and np.median(dist) <= 1.
                        and np.linalg.eigvalsh(np.cov(pts[good].T))[0] >= 9):
                    self.proof70 = (self.published, g.diag.get("scan_ns"), int(good.sum()))
                    self.anchor76 = self.tf.copy()
                    self.anchor_tree76 = tree
                    self.support76 = shift
                    self.conflicts70 = 0
                else:
                    known = self.known76.query(query,distance_upper_bound=1.7)[0] <= 1.7
                    moved = self.support76 is not None and np.linalg.norm(shift-self.support76) >= 2.
                    # Unknown territory does not contradict the last registration.
                    # Only the archive transform survives. Never lend it to motion.
                    outside = moved and known.mean() < .5
                    conflict = (good.mean() < .35 and not outside)
                    self.conflicts70 = self.conflicts70+1 if conflict else 0
                    if outside and self.anchor76 is not None:
                        self.suspend76("EXTENDING",known.mean(),good.mean())
                    elif self.conflicts70 >= 2:
                        if moved and self.conflicts70 < 5:
                            self.suspend76("CHECKING",known.mean(),good.mean())
                        else:
                            self.forget_alignment()
                            return
        if self.tf is not None and self.count % 60 == 0:
            from place47 import transform

            shift = (
                (np.asarray(g.diag["odom30"][:2]) - self.origin[:2])
                @ rot(self.origin[2])
                / CELL
            )
            live = features(self.table)
            live = live[(abs(live - shift) < 36).all(axis=1)]
            if len(live) >= 36:
                d = self.prior[2].query(transform(live, self.tf))[0]
                if (d <= 1.7).mean() < 0.70:
                    if self.anchor76 is not None and self.proof70 is None:
                        self.suspend76("CHECKING",None,float((d<=1.7).mean()))
                    elif self.proof70 is None:
                        self.forget_alignment()

    def suspend76(self, status, known, fraction):
        if self.tf is not None or self.status != status:
            self.record76(status, coverage=known, inliers=fraction)
        self.proof70 = self.tf = self.prior = self.published = None
        self.source = None
        self.status = status
        self.last60 = dict(result=status,sample=self.count,epoch=self.local_epoch)

    def forget_alignment(self):
        self.record76("DRIFT")
        if self.anchor76 is not None:
            # Repeated layouts must not rebase the entire archive onto an
            # incompatible pose two checks later. Only the original frame can recover.
            self.disputed76 = self.anchor76
        self.anchor76 = self.support76 = self.known76 = None
        self.anchor_tree76 = self.inconsistent76 = None
        self.history76 = self.history_hyp76 = None
        self.proof70 = self.tf = self.prior = self.published = None
        self.match = self.source = self.hyp = None
        self.conflicts70 = 0
        self.status = "LOCATING"
        self.last60 = dict(result="DRIFT", sample=self.count, epoch=self.local_epoch)

    def hints(self, g, *, compact=False):
        pub = self.published
        if not pub or not g or (g.diag.get("map47") or {}).get("epoch") != pub[0]:
            return {}
        ep, origin, tf, trees, name = pub
        x, y, a = g.diag["odom30"]
        pt = (np.array([x, y]) - origin[:2]) @ rot(origin[2]) / CELL
        loc = pt @ rot(tf[2]).T + tf[:2]
        pose = _map_pose(loc,tf[2]+a-origin[2])
        if self.footprint_check is not None and not self.footprint_check(pose):
            return {}
        result = dict(name=name, epoch=ep)
        keys = ("walls", "floor")
        proof = self.proof70
        stamp = g.diag.get("scan_ns")
        if (proof and proof[0] is pub and stamp and proof[1] and
                0 <= stamp - proof[1] <= 1500000000 and g.diag.get("registered")
                and not g.diag["map47"].get("reset")):
            result["registration70"] = dict(scan_ns=stamp, verified_ns=proof[1], matches=proof[2])
            keys += ("static70", "ground70")
            # Inspection telemetry only. A fragment or automatic selection
            # cannot establish the coordinate frame of the taught stations.
            hyp = self.hyp
            if (self.explicit == name == "lab" and self.status == "ALIGNED"
                    and self.source == "as2_shared/lab/current.npz"
                    and self.local_epoch == ep and ep and self.tf is not None
                    and self.history76 is None and self.inconsistent76 is None
                    and self.disputed76 is None and not self.conflicts70
                    and proof[2] >= 26 and proof[1] > 0 and self.proof70 is proof
                    and self.published is pub and math.isfinite(a) and np.isfinite(loc).all()):
                result["pose85"] = dict(site=name, pose=pose,
                                        epoch=ep, verified_ns=proof[1], scan_ns=stamp)
                if hyp and hyp[0] == self.base:
                    result["revision85"] = hyp[2].hex()
        if self.footprint_check is not None and "pose85" not in result:
            return {}
        for key, tree in zip(keys, trees):
            uv = tree.data[tree.query_ball_point(loc, 58.0)]
            local = (uv - loc) @ rot(tf[2] + a - origin[2])
            if key == "ground70":
                # Inverse sampling prevents holes when rotating a solid floor.
                base = np.rint(loc)
                patch = np.zeros((121, 121), np.uint8)
                patch[tuple(((uv-base).astype(int)+60).T)] = 1
                matrix = np.column_stack((rot(tf[2]+a-origin[2]), loc-base+60))
                matrix[:, 2] -= matrix[:, :2] @ [58,58]
                cells = np.argwhere(cv2.warpAffine(patch.T, matrix, (117,117),
                                    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP).T)-58
            else:
                cells = np.rint(local).astype(int)
            result[key] = cells if compact else cells.tolist()
        return result


def publish_ground(s, row, audit, trusted=None):
    """Project the same map revision into the base frame, once per scan."""
    from path6 import MID, N

    d, g = row["path"], row["map17"]
    m = d["map47"]
    def mask(cells):
        ij = np.asarray(cells, int).reshape(-1, 2) + MID
        out = np.zeros((N, N), bool)
        out[tuple(ij[((ij >= 0) & (ij < N)).all(axis=1)].T)] = True
        return out

    if not hasattr(s, "observed63"):
        s.occupied63 = mask(g.get("occ", []))
        s.warning63 = mask(g.get("weak", [])) | mask(g.get("drops", []))
        s.observed63 = mask(g.get("floor50", g.get("floor", [])))
    s.live_grid62 = g
    blocked = s.occupied63 | s.warning63 | s.body_mask(s.occ)
    if trusted is not None:
        veto = blocked | s.body_mask(getattr(s, "revoked70", np.zeros_like(s.occ)))
        prior = mask(trusted["ground70"]) & ~veto
        # A previous visit alone cannot certify the blind rear. Only fill
        # holes close to ground actually traversed/observed in this session.
        supported = cv2.dilate(s.history63.astype(np.uint8), np.ones((5,5), np.uint8))
        prior[:MID] &= supported[:MID].astype(bool)
        audit["added_ground70"] = int((prior & ~s.history63 & ~s.observed63).sum())
        audit["added_rear70"] = int((prior & ~s.history63)[:MID].sum())
        s.history63 |= prior
    legacy = "floor50" not in g
    if not d.get("registered") or m.get("reset") or not m.get("epoch"):
        s.history63.fill(False)
        legacy = False
    s.history63 &= ~blocked
    # Keep exact current returns. Do not round-trip the live scan via odometry.
    s.floor63[:] = (s.observed63 | s.history63) & ~blocked
    if legacy:
        # Compact records only carry directional evidence. A legacy rear
        # strip cannot certify a sidestep or be written back into the map.
        s.floor63 |= mask(m.get("side63", [])) & ~blocked
        s.history63 |= (mask(m.get("rear", [])) | mask(m.get("rear_brake63", []))) & ~blocked
    s.floor63.flags.writeable = s.history63.flags.writeable = False
    # Compact, read-only display layer. Never used to restore map evidence.
    from base64 import b64encode
    row["history63"] = b64encode(np.packbits(s.history63)).decode("ascii")
    audit.update(epoch=m.get("epoch"), revision=row.get("seq"),
                 ground_cells=int(s.floor63.sum()), history_cells=int(s.history63.sum()),
                 rear_history=int(s.history63[MID-15:MID+1, MID-10:MID+11].sum()))


def integrate(s, row):
    d = row["path"]
    m = d["map47"]
    audit = row["usage57"] = dict(rear_supported=0, prior_walls=0, prior_floor=0)
    audit.update(
        current_occ=int(s.occ[1:-1, 1:-1].sum()),
        rear_history=len(m.get("rear", [])),
        prior_policy="OFF",
        prior_masked=0,
    )
    prior = row.get("place57") or {}
    if prior and (
        not d.get("registered")
        or m.get("reset")
        or prior.get("epoch") != m.get("epoch")
        or not m.get("epoch")
    ):
        audit["prior_policy"] = "POSE_MISMATCH"
        prior = {}
    if not prior:
        if hasattr(s, "history63"):
            publish_ground(s, row, audit)
        return
    from as2_agent.navigation.grid50 import rot

    R = rot(s.yaw).T

    def mask(raw):
        q = np.asarray(raw, float).reshape(-1, 2)
        if not np.isfinite(q).all():
            raise ValueError("invalid map cells")
        idx = s.cells((q * D) @ R)
        idx = idx[((idx >= 0) & (idx < len(s.cost))).all(axis=1)]
        out = np.zeros_like(s.occ)
        out[tuple(idx.T)] = True
        return out

    g = row["map17"]
    observed = mask(g.get("floor50", g.get("floor", [])))
    blocked = (
        s.occ
        | mask(g.get("occ", []))
        | mask(g.get("weak", []))
        | mask(g.get("drops", []))
    )
    walls = mask(prior.get("walls", []))
    oldfloor = mask(prior.get("floor", []))
    # A wall is a route preference. Suppress only its stale cost where
    # overlapping current clear floor is actually observed and supported.
    suppress = walls & observed & s.known & ~blocked
    useful = walls & ~suppress & ~blocked
    bonus = oldfloor & ~s.known & ~blocked & ~walls
    audit.update(
        prior_policy="SOFT_ONLY",
        prior_walls=int(useful.sum()),
        prior_floor=int(bonus.sum()),
        prior_masked=int(suppress.sum() + (oldfloor & ~bonus).sum()),
    )
    proof = prior.get("registration70") or {}
    stamp = d.get("scan_ns")
    trusted = (stamp and proof.get("scan_ns") == stamp and proof.get("matches", 0) >= 26
               and 0 <= stamp - proof.get("verified_ns", -2000000000) <= 1500000000
               and "ground70" in prior and "static70" in prior and "floor50" in g
               and hasattr(s, "history63"))
    if trusted:
        from path6 import MID
        # Fresh local floor wins over an obsolete static boundary. No archive
        # cells are written back into the online observation or vote buffers.
        fixed = mask(prior["static70"]) & ~observed & ~s.occ & ~mask(
            np.argwhere(s.history63) - MID)
        s.occ |= fixed
        s.static70 = s.body_mask(fixed)
        if hasattr(s, "occupied63"):
            s.occupied63 = s.occupied63 | s.static70
        audit.update(prior_policy="FUSED", static_cells70=int(fixed.sum()))
    if hasattr(s, "history63"):
        publish_ground(s, row, audit, prior if trusted else None)
    if trusted:
        terrain = mask(np.argwhere(s.floor63) - MID) & ~s.occ
        s.known |= distances(terrain) <= .23
        s.known[s.occ] = False
        s.refresh70()
        bonus &= ~s.known
    if useful.any():
        s.cost += np.maximum(0, 0.48 - distances(useful)) * 2.0
    s.cost[bonus] -= 0.25


def inventory(root):
    root = Path(root)
    paths = sorted(root.rglob("current.npz"))
    # Use the actual discovery order, without creating an output directory.
    from types import SimpleNamespace

    selected = set(Catalogue.candidates(SimpleNamespace(base57=root, explicit=None)))
    seen = set()
    files = []
    for path in paths:
        r = dict(path=str(path.relative_to(root)))
        files.append(r)
        try:
            rows = unpack(path)
            r["features"] = len(features(rows))
            key = hashlib.sha256(rows.tobytes()).digest()
            if path not in selected:
                r["state"] = "SKIPPED_PATH_OR_NAME"
            elif r["features"] < 36:
                r["state"] = "TOO_FEW_FEATURES"
            elif key in seen:
                r["state"] = "IDENTICAL_COPY"
            else:
                r["state"] = "CANDIDATE"
                seen.add(key)
        except (ValueError, OSError, EOFError, zipfile.BadZipFile, KeyError):
            r["state"] = "INVALID"
    return dict(
        total=len(paths),
        unique=len(seen),
        files=files,
        versions=sum(p.name != "current.npz" for p in root.rglob("*.npz")),
    )
