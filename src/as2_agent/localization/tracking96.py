"""Read-only atlas tracking. Global hypotheses never enter the drive or station map."""
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import uuid

import cv2
import numpy as np
from scipy.spatial import cKDTree

from as2_agent.localization import lidar86 as lidar
from as2_agent.localization import map86 as m


class Predictor:
    """Keep the odometry and map pose at the same measurement instant."""
    def __init__(self):
        self.fix = None

    def anchor(self, segment, t, odom, pose):
        self.fix = segment, t, np.array(odom,float), np.array(pose,float)

    def predict(self, segment, t, odom, age=1.5):
        if self.fix is None:
            return None
        old, ts, origin, pose = self.fix
        dt = t-ts
        delta = m.relative(odom,origin)
        if (old!=segment or not 0<=dt<=age or not np.isfinite(delta).all()
                or np.linalg.norm(delta[:2])>.12+1.6*dt or abs(delta[2])>.12+2.*dt):
            self.fix = None
            return None
        return m.compose(pose,delta)


# Limits for the atlas preview only. A dead-reckoned pose is never an anchor.
HOLD_S = 5.
HOLD_M = 1.
HOLD_RAD = .8
MAX_SKEW = .075


def aligned_state(rows, rx):
    """Use the host clock of the received scan, independent of inference latency."""
    from limits6 import check_state
    if not rows or not math.isfinite(rx):
        return None
    row = min(rows,key=lambda v:abs(v["t"]-rx))
    if abs(row["t"]-rx)>MAX_SKEW or check_state(row,max(rx,row["t"]))!="OK":
        return None
    pose = np.asarray([*row["position"][:2],row["heading"]],float)
    twist = np.asarray([*row["velocity"][:2],row["gyro"]],float)
    if pose.shape!=(3,) or twist.shape!=(3,) or not np.isfinite([pose,twist]).all():
        return None
    return row["t"],pose,twist


def archive_failure(root, revision, frames, report, *, local=False):
    if root is None:
        return
    name = ("local_" if local else "query_")+str(frames[-1]["seq"])
    dest = root/name
    try:
        dest.mkdir(mode=0o700)
        samples = []
        for i,frame in enumerate(frames):
            jpeg = frame["jpeg"]
            (dest/f"frame_{i}.jpg").write_bytes(jpeg)
            np.savez(dest/f"pair_{i}.npz",jpeg=np.frombuffer(jpeg,np.uint8),
                     raw=frame["points"],excluded=np.asarray(frame["excluded"],float).reshape(-1,4),
                     stamp_ns=frame["stamp_ns"],gap_ms=frame["gap_ms"])
            samples.append({k:v for k,v in frame.items() if k not in ("points","image","jpeg")})
        record = dict(report,revision=revision,observations=samples,candidate_only=True)
        path = dest/("local.json" if local else "relocalize.json")
        path.write_text(json.dumps(record,default=lambda v:v.tolist(),allow_nan=False,indent=2))
    except (OSError,ValueError,TypeError,AttributeError) as exc:
        print("定位诊断未完整写入",dest,exc,flush=True)


@lru_cache(maxsize=1)
def reference(folder, revision):
    refs = m.load(folder)
    meta = json.loads((folder/"survey.json").read_text())
    if meta["revision"]!=revision:
        raise ValueError("定位参考图已变化，请重新启动定位")
    return refs,meta


def locate_burst(folder, revision, archive, frames, zone):
    """Spawn-safe global registration. The capture process never waits for inference."""
    from as2_agent.localization import zone96
    refs,meta = reference(folder,revision)
    for frame in frames:
        frame["image"] = cv2.imdecode(np.frombuffer(frame["jpeg"],np.uint8),cv2.IMREAD_COLOR)
    if zone:
        fit,report = zone96.localize(folder,frames,meta,zone,atlas_retry_enabled=True)
    else:
        fit,report = m.estimate_frames(folder,frames,meta,refs)
        if fit is None:
            fit,report = zone96.global_retry(folder,frames,meta,report)
    reason = report.get("localization96",{}).get("reason")
    if fit is None:
        archive_failure(archive,revision,frames,dict(report,zone=zone))
    return fit,reason or (report.get("fusion92") or {}).get("reason","GLOBAL")


def correct_scan(local, revision, archive, frame, seed):
    info = dict(seed=seed)
    fit,reason = local.correct(frame["points"],frame["excluded"],seed,info)
    if fit is None:
        archive_failure(archive,revision,[frame],dict(info,reason=reason),local=True)
    return fit,reason


def same_scan_geometry(previous,points,info):
    """Bidirectional coverage and independent relative ICP. No map initialization."""
    if min(len(previous),len(points))<200:
        return False
    history=cKDTree(previous)
    overlap=min(float((history.query(points)[0]<.12).mean()),
                float((cKDTree(points).query(previous)[0]<.12).mean()))
    info["scan_overlap"]=round(overlap,4)
    if overlap<.60:
        return False
    residual=lidar.refine_scan(history,points,np.zeros(3))
    if residual is None:
        return False
    info["scan_delta"]=residual.round(5).tolist()
    return np.linalg.norm(residual[:2])<=.035 and abs(residual[2])<=.025


def stable_fit(index, points, seed, info=None, *, context=None,tracking=False,
               axis_anchor=None,axis_points=None):
    info = {} if info is None else info
    from as2_agent.mapping.survey87 import ViewHistory
    if len(points)<200 or index.tree.n<400:
        return None
    pose = index.refine_3d(points,seed)
    if pose is None or not m.close(pose,seed) or not index.height_ok(points,pose,info):
        return None
    if ViewHistory.distinct(index.tree,points,pose,info):
        return pose
    if axis_anchor is not None:
        # Only while stationary at the verified burst. Hold its weak coordinate,
        # update the perpendicular translation and yaw from the fresh scan.
        from as2_agent.localization import axis99
        deg,previous=axis_anchor
        weak=info.get("weak_axes_deg",[])
        # A unanimous fine-map burst can be distinctive on every axis. In
        # that case it is this scan, in map coordinates, that reveals the slide.
        current=axis99.single_axis(weak)
        if deg is None:
            deg=current
        if current is None or not all(axis99.aligned(deg,a) for a in weak):
            info["axis_reject"]="AXIS_CONFLICT"
            return None
        if info.get("shift_margin",0.)<=0 or info.get("support",0.)<.90:
            info["axis_reject"]="WEAK_SUPPORT"
            return None
        axis=axis99.unit(deg)
        constrained=pose.copy()
        held=(seed[:2]-pose[:2])@axis
        constrained[:2]+=axis*held
        delta=math.dist(seed[:2],pose[:2])
        applied=math.dist(seed[:2],constrained[:2])
        yaw=m.wrap(pose[2]-seed[2])
        info.update(seed_delta_m=round(delta,5),seed_delta_rad=round(yaw,5),
                    applied_m=round(applied,5),held_m=round(float(held),5))
        # Bound the actual correction. A larger discarded slide must still
        # pass the original pose envelope and a new map check at the held pose.
        if applied>.04 or abs(yaw)>.025:
            info["axis_reject"]="SEED_DELTA"
            return None
        relative=points if axis_points is None else axis_points
        info["relative_points"]=[len(previous),len(relative)]
        if not same_scan_geometry(previous,relative,info):
            info["axis_reject"]="SCAN_DELTA"
            return None
        final={}
        if not index.height_ok(points,constrained,final) or final.get("support",0.)<.90:
            info["axis_reject"]="HEIGHT_CONFLICT"
            return None
        if delta>.04:
            unique=ViewHistory.distinct(index.tree,points,constrained,final)
            info["held_margin"]=final.get("shift_margin")
            axes=final.get("weak_axes_deg",[])
            if not unique and (final.get("shift_margin",0.)<=0 or axis99.single_axis(axes) is None
                               or not all(axis99.aligned(deg,a) for a in axes)):
                info["axis_reject"]="HELD_CONFLICT"
                return None
        info["constrained_deg"]=deg
        return constrained
    # Current map registration and height support must pass independently.
    if context is not None:
        expected,relative,previous=context
        if not m.close(expected,pose):
            return None
        if not np.any(relative):
            # A repeated perspective can smooth sampling noise but cannot
            # resolve a tie or a stronger competing translation by itself.
            if (info.get("shift_margin",0.)<=0 or info.get("support",0.)<.90
                    or math.dist(expected[:2],pose[:2])>.04
                    or abs(m.wrap(expected[2]-pose[2]))>.025):
                return None
            info["recent_pair"]=True
        if not index.height_ok(previous,m.compose(pose,relative),{}):
            return None
        paired=np.vstack((points,m.world_points(previous,relative)))
        both={}
        distinct=ViewHistory.distinct(index.tree,paired,pose,both)
        info.update(multi_view=distinct,combined_margin=both.get("shift_margin"))
        if distinct:
            return pose
        if (tracking and info.get("recent_pair") and both.get("shift_margin",0.)>0
                and m.close(expected,seed)):
            # The two independent scans are already in the predicted body
            # frame. Check overlap both ways and measure residual motion.
            # This verifies an existing transform, never creates a global fix.
            if same_scan_geometry(previous,points,info) and index.height_ok(points,expected,{}):
                info["relative_icp"]=True
                return expected
    return None


# Only used to propose a search window in the read-only atlas. Never used
# by deskew, station registration or the drive feedback watchdog.
RECOVERY_GAP_S = .500
SEARCH_TTL_S = 10.


def feedback_gap(rows, start, end):
    """Maximum time between consecutive feedback samples on each clock."""
    samples = [v for v in rows if start<=v["t"]<=end]
    if not all("source_ns" in v for v in samples):
        return None
    if len(samples)<2 or samples[0]["t"]!=start or samples[-1]["t"]!=end:
        return None
    device = host = 0.
    for a,b in zip(samples,samples[1:]):
        dt = (b["source_ns"]-a["source_ns"])*1e-9
        elapsed = b["t"]-a["t"]
        if dt<=0 or elapsed<=0 or not math.isfinite(elapsed):
            return None
        host,device = max(host,elapsed),max(device,dt)
    return device,host


def gap_seed(rows, start, end, info):
    """A short dropout can suggest a pose but cannot certify continuity."""
    from limits6 import check_state
    gaps = feedback_gap(rows,start,end)
    if gaps is None:
        return False
    info.update(device_gap_ms=round(1000*gaps[0],3),host_gap_ms=round(1000*gaps[1],3))
    if max(gaps)>RECOVERY_GAP_S or end-start>1.:
        return False
    samples = [v for v in rows if start<=v["t"]<=end]
    for a,b in zip(samples,samples[1:]):
        dt = (b["source_ns"]-a["source_ns"])*1e-9
        if (abs(dt-(b["t"]-a["t"]))>.055 or check_state(a,a["t"])!="OK"
                or check_state(b,b["t"])!="OK"
                or math.dist(a["position"][:2],b["position"][:2])>.01+1.5*dt
                or abs(m.wrap(b["heading"]-a["heading"]))>.05+.8*dt):
            return False
    return True


def verify_scans(index, frames, seed, checks):
    """Register all three scans independently. Seed is in the last scan's frame."""
    from as2_agent.mapping import survey87
    if len(frames)!=3:
        return None
    last = frames[-1].get("odom")
    poses = []
    for frame in frames:
        offset = np.zeros(3) if last is None else m.relative(frame["odom"],last)
        data,info = {},{}
        survey87.scan(data,frame["points"],frame.get("excluded",()))
        fit = stable_fit(index,data["cloud"],m.compose(seed,offset),info)
        checks.append(info)
        if fit is None:
            return None
        info["pose"] = fit.tolist()
        poses.append(m.compose(fit,m.relative(np.zeros(3),offset)))
    return m.consensus(poses)


def recover_burst(index, revision, archive, frames, seed, source):
    checks = []
    fit = verify_scans(index,frames,seed,checks)
    if fit is None:
        archive_failure(archive,revision,frames,dict(reason="RECOVERY_FAILED",
                        recovery=source,seed=seed,checks=checks))
    return fit,source


class LocalMap:
    """Check the full voxel map, then nearby individual scans in sparsely surveyed areas."""
    def __init__(self, folder, meta):
        from as2_agent.localization import place91
        self.index = lidar.index_for(folder,meta,radius=lidar.EXT_RADIUS)
        self.samples = []
        self.routes = []
        if "fusion92" in meta:
            from as2_agent.mapping import fusion92
            from as2_agent.localization.zone96 import load_ref, scan_tree
            fusion92.verify_manifest(folder,meta)
            bank = place91.load(folder,meta)
            for seq,pose,view in zip(bank.seq,bank.poses,bank.views,strict=True):
                if seq<0:
                    raw = load_ref(folder,meta,int(seq),view["excluded"])
                    self.samples.append((int(seq),pose,view,scan_tree(raw)))
                elif len(view["cloud"])>=300:
                    self.routes.append((int(seq),pose,view,cKDTree(view["cloud"])))

    def correct(self, raw, boxes, seed, info=None):
        info = {} if info is None else info
        from as2_agent.mapping import fusion92
        from as2_agent.mapping import survey87
        data = {}
        survey87.scan(data,raw,boxes)
        points = data["cloud"]
        info.update(points=len(points),views=[],atlas={})
        fit = stable_fit(self.index,points,seed,info["atlas"])
        if fit is not None:
            return fit,"MAP_ICP"
        if len(points)<400:
            return None,"SPARSE"
        def cost(entry):
            rel = m.relative(seed,entry[1])
            return np.linalg.norm(rel[:2])+2*abs(rel[2])
        fixes = []
        for seq,origin,view,tree in sorted(self.samples,key=cost)[:3]:
            relative = m.relative(seed,origin)
            if abs(relative[2])>1.3 or np.linalg.norm(relative[:2])>4 or tree.n<400:
                continue
            item = dict(reference=seq)
            info["views"].append(item)
            tf = lidar.refine_scan(tree,points,relative)
            item["fit"] = tf
            if tf is not None and m.close(tf,relative) and fusion92.verify_wide(
                    view,points,tree,tf,item) is not None:
                fixes.append(m.compose(origin,tf))
        if not fixes:
            return self.route_fit(points,boxes,seed,sorted(self.routes,key=cost)[:4],info["views"])
        fit = fixes[0] if len(fixes)==1 else m.consensus(fixes)
        return fit,"VIEW_ICP" if fit is not None else "CONFLICT"

    @staticmethod
    def route_fit(points,boxes,seed,neighbors,log=None):
        """Transferred views have a narrower field. Require reciprocal overlap
        and two nearby observations that agree independently in atlas coordinates.
        """
        from as2_agent.localization import vision89
        fixes = []
        for seq,origin,view,tree in neighbors:
            rel = m.relative(seed,origin)
            if abs(rel[2])>.85 or np.linalg.norm(rel[:2])>2:
                continue
            tf = lidar.refine_scan(tree,points,rel)
            info = dict(reference=seq,fit=tf)
            if log is not None:
                log.append(info)
            if tf is None or not m.close(tf,rel):
                continue
            if (vision89.overlap(view["cloud"],points,tf,view["excluded"],info)
                    and vision89.overlap(points,view["cloud"],m.relative(np.zeros(3),tf),boxes,info)
                    and all(hit["support"]>=.60 for hit in info["overlap"])):
                fixes.append(m.compose(origin,tf))
        if len(fixes)<2:
            return None,"LOW_SUPPORT"
        pose = m.consensus(fixes)
        return pose,"ROUTE_ICP" if pose is not None else "CONFLICT"


class Online:
    """One outstanding job across both workers. Never reuse a fix after a discontinuity."""
    def __init__(self, folder, zone, pool, *, archive=None):
        from as2_agent.localization import zone96
        self.folder,self.zone,self.pool = folder,zone,pool
        m.load(folder)
        self.archive = archive
        self.global_pool = pool
        self.travel = self.turn = 0.
        self.last_rejection = None
        self.counts = dict(attempts=0,matches=0,no_match=0,discarded=0,corrections=0,misses=0)
        self.meta = json.loads((folder/"survey.json").read_text())
        if zone and ("fusion92" not in self.meta or not zone96.semantic_ids(self.meta,zone)):
            raise ValueError("该地图没有此区域的定位参考。")
        self.local = LocalMap(folder,self.meta)
        self.hint = None
        self.shifted = False
        self.counts.update(recovery_attempts=0,recovered=0,recovery_failed=0)
        self.predictor = Predictor()
        self.pending = self.previous = None
        self.last = {}
        self.frames = []
        self.generation = 0
        self.history = []
        self.canvas = None
        self.retry = self.next_fit = self.print_at = -math.inf

    def reset(self):
        self.hint = None
        self.shifted = False
        self.travel = self.turn = 0.
        self.last_rejection = None
        self.predictor.fix = None
        self.frames.clear()
        self.previous = None
        self.generation += 1
        self.retry = self.next_fit = -math.inf

    def interrupt(self, *, t=None, odom=None, short=False):
        # Repeated watchdog notifications must neither erase nor refresh a
        # search hint. A hint is never used by predict() or shown as a pose.
        hint = None
        if self.predictor.fix is not None:
            _,ts,origin,pose = self.predictor.fix
            if short and 0<=t-ts<HOLD_S:
                seed = m.compose(pose,m.relative(odom,origin))
                if math.dist(seed[:2],pose[:2])<HOLD_M and abs(m.wrap(seed[2]-pose[2]))<HOLD_RAD:
                    hint = ("SHORT_GAP",ts,seed,odom.copy())
            elif self.previous is not None and self.previous[1]-ts<=1.5:
                hint = ("LAST_FIX",ts,pose.copy(),None)
        elif self.hint is not None:
            source,ts,pose,_ = self.hint
            if source=="LAST_FIX":
                hint = self.hint
        self.reset()
        self.hint = hint

    def stream_break(self, code):
        self.interrupt()
        self.history.clear()
        self.last = dict(phase=code,candidate_only=True,pose=None,revision=self.meta["revision"],
                         counts=self.counts.copy())

    def show(self):
        if self.canvas is None:
            root = self.folder.parent if "fusion92" in self.meta else self.folder
            rows = m.unpack(root/"current.npz")
            if not len(rows) or np.ptp(rows[:,:2],axis=0).max()>1600:
                return
            self.origin = rows[:,:2].max(0)+6.5
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"track.png"
                m.render(path,rows)
                img = cv2.imread(str(path))
            self.scale = 680/max(img.shape[:2])
            self.canvas = cv2.resize(img,None,fx=self.scale,fy=self.scale,
                                     interpolation=cv2.INTER_NEAREST)
        img = self.canvas.copy()
        pose = self.last["pose"]
        if pose is not None:
            center = ((self.origin-np.asarray(pose[:2])/m.CELL)[::-1]*3*self.scale)
            end = center - 28*np.array([math.sin(pose[2]),math.cos(pose[2])])
            color = (80,210,255) if self.last["phase"] in ("ODOMETRY","ODOM_HOLD") else (100,250,110)
            start = tuple(center.astype(int))
            cv2.circle(img,start,7,color,-1)
            cv2.arrowedLine(img,start,tuple(end.astype(int)),color,3,tipLength=.4)
        img = cv2.copyMakeBorder(img,36,0,0,0,cv2.BORDER_CONSTANT)
        label = self.last["phase"]
        if pose is not None and label!="MATCH":
            label = "MATCH / "+label if label not in ("ODOMETRY","ODOM_HOLD") else (
                f"{label}  {self.last['fix_age_s']:.1f}s  {self.last['path_m']:.2f}m")
        cv2.putText(img,"PREVIEW / "+label,(8,24),cv2.FONT_HERSHEY_SIMPLEX,
                    .56,(235,235,235),1,cv2.LINE_AA)
        cv2.imshow("AS2 - Atlas candidate",img)

    def feed(self,r,g,pair,feedback=()):
        from as2_agent.mapping.survey87 import survey_continuity
        for row in feedback:
            if not self.history or row["t"]>self.history[-1]["t"]:
                self.history.append(row)
        self.history = self.history[-160:]
        metrics = {}
        def publish(phase,pose=None,reason=None):
            if pose is not None:
                metrics.update(fix_age_s=round(t-self.predictor.fix[1],3),
                               path_m=round(self.travel,4),turn_rad=round(self.turn,4))
            self.last = r["tracking96"] = dict(phase=phase,candidate_only=True,reason=reason,
                pose=None if pose is None else pose.tolist(), revision=self.meta["revision"],
                counts=self.counts.copy(),**metrics)
            if (r["t_s"]>=self.print_at or phase in ("MATCH","NO_MATCH","RELOCATING","RECOVERED","RECOVERY_FAILED")
                    or "device_gap_ms" in metrics):
                self.print_at = r["t_s"]+1.
                xyz = [] if pose is None else np.round([*pose[:2],math.degrees(pose[2])],3).tolist()
                gap_note = (f"设备间隔 {metrics['device_gap_ms']} ms，电脑间隔 {metrics['host_gap_ms']} ms"
                            if "device_gap_ms" in metrics else "")
                print("只读定位",phase,reason or "",xyz,gap_note,flush=True)
            return phase

        diag = g.diag if g is not None else {}
        state = diag.get("map47") or {}
        segment,stamp = state.get("epoch"),diag.get("scan_ns")
        aligned = None
        if "survey_rx" in r:
            aligned = aligned_state(self.history,r["survey_rx"])
        elif diag.get("state_t") is not None and diag.get("odom30") is not None:
            # Legacy offline records without a host receive timestamp.
            aligned = diag["state_t"],np.asarray(diag["odom30"],float),g.twist
        if (not diag.get("registered") or segment is None or stamp is None or aligned is None
                or not np.isfinite(aligned[1]).all() or not np.isfinite(aligned[2]).all()):
            self.frames.clear()
            if self.pending and self.pending[1] in ("INIT","RECOVER") and self.generation==self.pending[2]:
                self.generation += 1
            startup = r.get("path",{}).get("status")
            if startup in ("WAIT_STILL_FLOOR","WAIT_STILL_REF"):
                return publish("WAIT_STATE",reason=startup)
            return publish("WAIT_STATE",reason="NO_ALIGNED_STATE" if aligned is None else "NO_MAP_STATE")
        t,odom,twist = aligned
        metrics.update(state_t=t,state_skew_ms=round(1000*(t-r.get("survey_rx",t)),3))
        if self.previous is not None:
            prior,ts,ns,origin = self.previous
            dt = t-ts
            delta = m.relative(odom,origin)
            if t==ts and np.array_equal(odom,origin) and 0<stamp-ns<=200000000:
                self.frames.clear()
                return publish("WAIT_STATE",reason="REPEATED_STATE")
            if (stamp<=ns or not 0<dt<=1. or stamp-ns>1e9 or abs(dt-(stamp-ns)*1e-9)>.15
                    or np.linalg.norm(delta[:2])>.12+1.6*dt or abs(delta[2])>.12+2.*dt):
                if dt>1. and stamp>ns and abs(dt-(stamp-ns)*1e-9)<=.15:
                    self.interrupt()
                else:
                    self.reset()
                return publish("RELOCATING",reason="ODOM_BREAK")
            # Detect a real loss of feedback even if the rolling grid has
            # not changed epoch yet. Never relax the shared motion checks.
            gaps = feedback_gap(self.history,ts,t) if self.history else None
            gap = gaps is not None and (gaps[0]>.12 or gaps[1]>.15)
            if prior!=segment or state.get("reset") or gap:
                link = survey_continuity(self.history,ts,t,origin,odom)
                self.frames.clear()
                if not link["ok"]:
                    short = gap and gap_seed(self.history,ts,t,metrics)
                    if gap:
                        self.interrupt(t=t,odom=odom,short=short)
                        if self.hint is not None:
                            metrics["recovery_source"] = self.hint[0]
                            self.previous = segment,t,stamp,odom
                            return publish("RECOVERING",reason=self.hint[0])
                    else:
                        self.reset()
                    return publish("RELOCATING",reason=link["reason"])
            if self.predictor.fix is not None or (self.pending and self.pending[2]==self.generation):
                self.travel += float(np.linalg.norm(delta[:2]))
                self.turn += abs(float(delta[2]))
        self.previous = segment,t,stamp,odom
        segment = self.generation
        still = np.linalg.norm(twist[:2])<.035 and abs(twist[2])<.045
        valid = pair is not None and pair[1] is not None and 0<=r.get("gap_ms",999)<=50
        if self.hint is not None:
            source,ts,seed,origin = self.hint
            ttl = 1. if source=="MOVED_QUERY" else SEARCH_TTL_S
            if not 0<=t-ts<=ttl:
                self.hint = None
                self.frames.clear()
            else:
                metrics["recovery_source"] = source
        moving_recovery = self.hint is not None and self.hint[3] is not None
        if (not still and not moving_recovery) or not valid:
            self.frames.clear()

        def sample():
            return dict(jpeg=bytes(pair[0] or b""),points=pair[1].copy(),
                        excluded=r.get("survey_boxes",[]),odom=odom,
                        seq=r.get("seq",stamp),stamp_ns=stamp,gap_ms=r["gap_ms"],
                        received=pair[2] if len(pair)>2 else None,rx=r.get("survey_rx"),**metrics)

        # Enforce the budget before consuming a delayed correction. Never let a
        # stale result resurrect a marker after the budget or generation changed.
        if self.predictor.fix is not None:
            age = t-self.predictor.fix[1]
            limit = ("STALE_FIX" if age>=HOLD_S else "ODOM_DISTANCE" if self.travel>=HOLD_M
                     else "ODOM_TURN" if self.turn>=HOLD_RAD else None)
            if limit:
                metrics.update(fix_age_s=round(age,3),path_m=round(self.travel,4),turn_rad=round(self.turn,4))
                self.reset()
                return publish("RELOCATING",reason=limit)
        if self.pending:
            job,kind,gen,ts,origin,travel,turn = self.pending
            if kind=="INIT" and gen==self.generation and (not still or
                    math.dist(odom[:2],origin[:2])>.05 or abs(m.wrap(odom[2]-origin[2]))>.05):
                self.shifted = True
            if job.done():
                self.pending = None
                if gen!=self.generation:
                    if kind=="INIT":
                        self.counts["discarded"] += 1
                else:
                    fit,reason = job.result()
                    if kind=="INIT":
                        # A delayed result for a different viewpoint can only
                        # seed a new scan check, never directly set the pose.
                        if self.shifted:
                            self.counts["discarded"] += 1
                            if (fit is not None and t-ts<=SEARCH_TTL_S+1e-9
                                    and self.travel<HOLD_M and self.turn<HOLD_RAD):
                                # The result has already passed the age check. Give
                                # the new three-scan check its own sampling window.
                                self.hint = ("MOVED_QUERY",t,m.compose(fit,m.relative(odom,origin)),odom)
                                return publish("RECOVERING",reason="MOVED_QUERY")
                            return publish("DISCARDED",reason=reason)
                        if fit is None:
                            self.counts["no_match"] += 1
                            self.last_rejection = reason
                            self.retry = t+.3
                            return publish("NO_MATCH",reason=reason)
                        self.travel = self.turn = 0.
                        self.counts["matches"] += 1
                        self.last_rejection = None
                        self.predictor.anchor(segment,t,odom,m.compose(fit,m.relative(odom,origin)))
                        self.zone = None
                        return publish("MATCH",self.predictor.predict(segment,t,odom),reason)
                    if kind=="RECOVER":
                        if fit is not None and t-ts<=1. and self.travel<HOLD_M and self.turn<HOLD_RAD:
                            self.predictor.anchor(segment,ts,origin,fit)
                            corrected = self.predictor.predict(segment,t,odom)
                            if corrected is not None:
                                self.counts["recovered"] += 1
                                self.zone = self.last_rejection = None
                                return publish("RECOVERED",corrected,reason)
                        self.counts["recovery_failed"] += 1
                        return publish("RECOVERY_FAILED",reason=reason if fit is None else "LATE_RECOVERY")
                    if reason=="CONFLICT":
                        self.reset()
                        return publish("RELOCATING",reason=reason)
                    if fit is not None and t-ts<=1.:
                        self.predictor.anchor(segment,ts,origin,fit)
                        self.travel -= travel
                        self.turn -= turn
                        self.last_rejection = None
                        corrected = self.predictor.predict(segment,t,odom)
                        if corrected is None:
                            self.reset()
                            return publish("RELOCATING",reason="ODOM_BREAK")
                        self.counts["corrections"] += 1
                        return publish(reason,corrected)
                    self.counts["misses"] += 1
                    self.last_rejection = reason if fit is None else "LATE_ICP"
        if self.predictor.fix is not None:
            pose = self.predictor.predict(segment,t,odom,age=HOLD_S)
            if pose is None:
                self.reset()
                return publish("RELOCATING",reason="ODOM_BREAK")
            if valid and self.pending is None and t>=self.next_fit:
                self.next_fit = t+.35
                job = self.pool.submit(correct_scan,self.local,self.meta["revision"],self.archive,sample(),pose)
                self.pending = job,"LOCAL",segment,t,odom,self.travel,self.turn
            phase = "ODOM_HOLD" if t-self.predictor.fix[1]>=1.5 else "ODOMETRY"
            return publish(phase,pose,self.last_rejection)
        if self.pending:
            if self.pending[2]!=self.generation:
                return publish("DISCARDING")
            if self.pending[1]=="RECOVER":
                return publish("RECOVERING")
            return publish("LOCATING_MOVED" if self.shifted else "LOCATING")
        if self.hint is not None:
            source,ts,seed,origin = self.hint
            if origin is None and not still:
                return publish("WAIT_STILL",reason=source)
            if not valid or not pair[0]:
                return publish("WAIT_PAIR",reason=source)
            if self.frames and (stamp-self.frames[-1]["stamp_ns"]>250000000 or
                    (origin is None and not m.close(self.frames[0]["odom"],odom))):
                self.frames.clear()
            self.frames.append(sample())
            if len(self.frames)<3:
                return publish("RECOVERING",reason=source)
            frames,self.frames = self.frames,[]
            self.hint = None
            self.counts["recovery_attempts"] += 1
            if origin is not None:
                delta = m.relative(odom,origin)
                if np.linalg.norm(delta[:2])>=HOLD_M or abs(delta[2])>=HOLD_RAD:
                    self.counts["recovery_failed"] += 1
                    return publish("RECOVERY_FAILED",reason="SEARCH_RANGE")
                seed = m.compose(seed,delta)
            self.travel = self.turn = 0.
            job = self.pool.submit(recover_burst,self.local.index,self.meta["revision"],
                                   self.archive,frames,seed,source)
            self.pending = job,"RECOVER",segment,t,odom,0.,0.
            return publish("RECOVERING",reason=source)
        if not still:
            return publish("WAIT_STILL")
        if not valid or not pair[0]:
            return publish("WAIT_PAIR")
        if t<self.retry:
            metrics["retry_s"] = round(self.retry-t,3)
            return publish("RETRY_DELAY",reason=self.last_rejection)
        if self.frames and not m.close(self.frames[0]["odom"],odom):
            self.frames.clear()
        self.frames.append(sample())
        if len(self.frames)==3:
            frames,self.frames = self.frames,[]
            self.shifted = False
            self.travel = self.turn = 0.
            job = self.global_pool.submit(locate_burst,self.folder,self.meta["revision"],
                                          self.archive,frames,self.zone)
            self.counts["attempts"] += 1
            self.pending = job,"INIT",self.generation,t,odom,0.,0.
            return publish("LOCATING")
        return publish("SAMPLING")


def run(args):
    folder = m.survey_folder(args).resolve()
    token = uuid.uuid4().hex
    print("只读连续定位",folder,"开始请停稳，看到 MATCH 或 RECOVERED 后可人工移动。失去定位时请停稳，Q 退出。",flush=True)
    cmd = ["bash","follow.sh","--preview","--mission","station","--station-mode","track",
           "--command","TRACK","--mission-id",token,"--map-name","lab","--leg-filter",
           "--corner-review","--width","720","--imgsz","640","--auto-search","--search-step",
           "--interface",args.interface,"--domain",str(args.domain)]
    with tempfile.TemporaryDirectory(prefix="as2-lab-",dir="/dev/shm") as tmp:
        env = dict(os.environ,AS2_LAB_SCRATCH=tmp,AS2_SURVEY_ID=token,
                   AS2_TRACK_FOLDER=str(folder),AS2_TRACK_ZONE=args.zone or "")
        return subprocess.run(cmd,cwd=m.ROOT,env=env).returncode
