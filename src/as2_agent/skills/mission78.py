"""Two local observation points. Only Search proposals enter Follow and Guard."""
import math
import re

import numpy as np

from as2_agent.agent.vision import REPORT_CONF
from as2_agent.skills.target82 import display_name, mission_label, parts, check_words, spatial, open_target, resolve_label
from as2_agent.skills.spatial83 import CandidateReview
from follow17 import zero
from identity43 import overlap
from depth43 import estimate, project_pair
from as2_agent.navigation.grid50 import rot
from as2_agent.skills.mission_route80 import TargetRoute
from as2_agent.inspection.visit_scan85 import VisitScan
from as2_agent.navigation.proof57 import mission_clear
from as2_agent.navigation.tune63 import BYPASS_SPEED
from as2_agent.navigation.lattice50 import corridor56
from as2_agent.navigation.recovery57 import Search, assess, straight, bypass_route, yaw_path
from as2_agent.skills.object79 import ObjectGoal, CENTER_PX, STANDOFF, PHOTO_MAX_M


def approach_hint(command):
    return bool(re.search(r"走到|走近|靠近|接近|走过去|移动到|前往|来到|去到|开到|"
                          r"(?<![找看听见搜])到.{1,12}(?:面前|跟前|旁边|前面)", "".join(command.split())))


def motion_hint(command):
    """Reserve explicit motion wording for review. This never selects a tool."""
    text = "".join(command.split())
    return approach_hint(text) or any(word in text for word in ("主动", "自主", "转身", "转一圈", "移动去", "走动", "绕一圈"))


def validate_motion(command, action, review=None):
    """Validate the proposed skill. Unfamiliar language can get a fresh semantic reading."""
    kind = {"active_find":"find", "active_patrol":"patrol","active_approach":"approach"}.get(action.get("tool"))
    # A separator is not evidence of another task. Check the actual nouns and actions.
    text = re.sub(r"[\s，,。；;、！!：:…]+","",command.lower())
    if not kind or len(command.splitlines()) != 1:
        raise ValueError("运动任务无效，未起步。")
    if (re.search(r"是否|能否|会不会|能不能|可不可以|吗|[?？]",text)
            and not re.search(r"请|帮|麻烦|给我|替我|劳驾",text)):
        raise ValueError("这句话可能是在询问能力，已保持静止。")
    if re.search(r"不|(?<!识)别|勿|禁止|无需|取消|停下|停止|原地|只看|只读|预演|测试|假如|如果|要是|除非|"
                 r"上次|刚才|之前|怎么|如何|为什么|录像|视频|画面里|照片里|"
                 r"跟随|后退|倒退|只拍|镜头里|仿真|例如|解释|命令|脚本|假设",
                 re.sub(r"能不能|可不可以","",text)):
        raise ValueError("本轮包含动作限制、条件或非现场内容，未启动运动。")
    if re.search(r"(?:然后|再|以及)(?:去找|找|转身|转一圈|巡)", text):
        raise ValueError("检测到多项独立动作，暂不能在一次运动中执行。")
    if approach_hint(text) and kind != "approach":
        raise ValueError("只搜索无法完成接近任务，未起步。")
    if kind == "find":
        matches = any(word in text for word in ("找", "寻", "搜")) and "巡" not in text
    elif kind == "approach":
        matches = approach_hint(text) and "巡" not in text
    else:
        matches = "巡" in text and not any(word in text for word in ("找", "寻", "搜"))
    label = mission_label(text,action)
    supported = check_words(text,label) or (kind=="patrol" and label=="person" and text in ("巡检","自主巡检","巡逻","自主巡逻"))
    if not supported:
        raise ValueError("无法将原话里的目标与模型选择的单一检测类别对应，未起步。")
    if not matches or re.search(r"是否|能否|吗|能不能|可不可以|[?？]|观察",text):
        if review is None or not review(command,kind,label):
            raise ValueError("没能确认你是否希望机器狗现在执行这个动作，已保持静止。")
    return kind, label


class Mission(Search):
    """Active search, optional checked relocation and one target approach."""
    def __init__(self, cfg, kind, label):
        if kind not in ("find", "patrol", "approach") or not label or resolve_label(label)!=label:
            raise ValueError("无效的搜索任务")
        super().__init__(cfg, step=True)
        self.kind, self.label = kind, label
        self.color,self.base = parts(label)
        self.person = self.base=="person"
        self.open_item = open_target(label)
        self.candidate_review = CandidateReview() if spatial(label) or self.open_item else None
        self.standoff = 1.40 if self.person else STANDOFF
        self.locked_person = None
        self.stage = "FIRST_SCAN"
        self.outcome = self.first_hit = self.jpeg = self.previous = None
        self.frames = self.hits = self.scans = self.ready = 0
        self.distance = 0.
        self.reason = None
        self.goal = ObjectGoal(self.standoff,self.base)
        self.obstacles = VisitScan()
        self.motion_scene = None
        self.route80 = TargetRoute(self.standoff,self.person)
        self.high_resolution = False
        self.samples80 = {}
        self.last_pose80 = None
        self.final = self.final_jpeg = None
        self.centered_photo = self.centered_jpeg = None
        self.photo_source = None
        self.odom_origin = self.odom_net_m = None

    def observe(self, r, boxes, jpeg, *, masks=(), points=None, pedestrians=(), person_info=()):
        self.frames += 1
        now = r["t_s"]
        self.motion_scene = None
        projected = project_pair(points) if points is not None and self.kind=="approach" else None
        if self.candidate_review and (not self.first_hit or self.open_item):
            index = self.candidate_review.select(r,jpeg,boxes,locked=bool(self.first_hit and self.kind!="patrol"))
            if self.candidate_review.status in ("ERROR","TIMEOUT"):
                self.outcome = "REFERENCE_UNRESOLVED"
                self.reason = self.candidate_review.status
        else:
            index = self.goal.select(boxes,self.locked_person)
        best = boxes[index] if index is not None else None
        if self.open_item and best:
            best = dict(best,category=display_name(self.label),verified_by="QWEN")
            best.pop("signature84",None)
        confirmed = False
        if best:
            self.hits += 1
            if self.previous:
                t, box = self.previous
                confirmed = 0 < now-t <= .35 and overlap(box,best["box"]) >= .35
                if self.person:
                    confirmed = confirmed and best.get("track_id")==self.previous_id
            if confirmed and self.first_hit is None:
                if self.person:
                    self.locked_person = best.get("track_id")
                x, _, right, _ = best["box"]
                self.first_hit = dict(best, seq=r["seq"], seconds=round(now,3),
                                      position=("左侧","中间","右侧")[min(2,int((x+right)/1280))])
                self.jpeg = jpeg
                if self.kind != "patrol":
                    self.stage = "CENTER_OBJECT"
                    self.bypass = None
                    self.pass_moving = False
        if self.first_hit and self.kind != "patrol":
            if self.goal.lock and now-self.goal.lock[0] > 1.:
                self.outcome = "OBJECT_LOST"
                best = None
            if self.goal.lock and not 0 < now-self.goal.lock[0] <= .35:
                self.goal.still = self.goal.ranges = 0
                self.bypass = None
            mask = masks[index] if best and len(masks) == len(boxes) else None
            person = None
            if best and self.person and projected is not None and mask is not None:
                # Only range the selected person. No other track can block travel.
                source=best.get("person_index")
                if (type(source) is int and 0<=source<len(pedestrians)
                        and pedestrians[source][0]==self.locked_person==best.get("track_id")):
                    depth,_,_=estimate(None,mask,projected39=projected)
                    person=dict(id=self.locked_person,status=depth["status"])
                    if depth["status"]=="OK":
                        person.update(x=depth["x_m"],y=depth["y_m"])
            self.goal.update(now,best,projected,mask,person)
            if self.kind=="approach" and self.goal.lock and not best and not self.outcome:
                # Retry the same lock at the recovery resolution during the loss grace period.
                self.high_resolution = True
            if self.kind=="approach" and best and abs(self.goal.offset)<=CENTER_PX:
                self.snapshot(r,jpeg,projected,mask,best["box"])
            self.current_jpeg = jpeg if best else None
        self.previous = (now,best["box"]) if best else None
        self.previous_id = best.get("track_id") if best else None
        r["mission78"] = dict(kind=self.kind, target=self.label, stage=self.stage,
                              best=best, confirmed=confirmed, scans=self.scans, range_m=self.goal.range_m,
                              people=[], obstacle_source="LIDAR",
                              candidates=[{k:v for k,v in b.items() if k!="signature84"}
                                          for b in boxes[:8]] if best is None else None,
                              depth=self.goal.depth if self.kind=="approach" else None)
        if self.candidate_review:
            detail = dict(item=display_name(self.label)) if self.open_item else dict(landmark="pillar",relation="in_front_of")
            r["mission78"]["reference"] = dict(**detail,
                status=self.candidate_review.status,requests=self.candidate_review.requests,
                error=getattr(self.candidate_review,"error",None))

    def snapshot(self,r,jpeg,projected,mask,box):
        # A bounded diagnostic sample stays in memory until the drive process stops.
        key = "ok" if self.goal.range_m is not None else "failure"
        if self.high_resolution:
            key += "_retry"
        if key in self.samples80 or projected is None or mask is None:
            return
        _,base,uv,alt = projected
        l,t,right,bottom = box
        inside = ((uv[:,0]>=l-80)&(uv[:,0]<=right+80)&(uv[:,1]>=t-50)&(uv[:,1]<=bottom+50))
        self.samples80[key] = (jpeg,dict(seq=r["seq"],stamp=r["stamp_ns"],box=box,
            mask=mask[t:bottom,l:right].astype(np.uint8),xyz=base[inside].astype(np.float32),
            uv=uv[inside],alt=alt[inside]))

    def save_samples(self,folder):
        if self.centered_jpeg and self.final is None:
            (folder/"approach_photo.jpg").write_bytes(self.centered_jpeg)
        for key,(jpeg,data) in self.samples80.items():
            name = ("chair_" if self.base=="chair" else "target_")+key
            (folder/(name+".jpg")).write_bytes(jpeg)
            np.savez_compressed(folder/(name+".npz"),**data)

    def station_step(self,r,g,s,diag,mode):
        cmd = [BYPASS_SPEED,0.,0.]
        if not self.obstacles.clearance(r,diag,cmd,mode):
            return None
        return self.pass_obstacle(r,g,s,diag)


    def aim_object(self,r,g,s,pose,diag):
        goal = self.goal
        self.last_pose80 = pose.copy()
        if goal.in_motion and goal.origin is not None and r.get("applied57",0.)>0:
            goal.travel += float(np.linalg.norm(pose[:2]-goal.origin))
        goal.in_motion = False
        diag["phase"] = "CHECK_OBJECT"
        if goal.current is None:
            goal.still = 0
            self.bypass = None
            self.route80.reset_leg()
            return None
        diag["offset_px"] = goal.offset
        note = r["mission78"]
        settled = (note["confirmed"] and bool(self.current_jpeg)
                   and abs(goal.offset)<=CENTER_PX and goal.current["confidence"]>=REPORT_CONF
                   and np.linalg.norm(g.twist[:2])<=.035 and abs(g.twist[2])<=.045)
        photo_m,source = None,None
        if self.kind == "approach":
            goal.locate(r["t_s"],pose)
            note["range_m"] = goal.range_m
            if goal.target is not None:
                note.update(target_odom_m=goal.target.tolist(),dock_odom_m=goal.dock.tolist(),epoch=self.epoch)
            if self.person:
                if goal.ranges>=2:
                    photo_m,source = goal.range_m,"DIRECT"
            else:
                photo_m,source = goal.photo_fix(r["t_s"],s,pose,note)
            limit = self.standoff+.055 if self.person else PHOTO_MAX_M
            ready = photo_m is not None and photo_m<=limit
            note.update(photo_source=source,photo_range_m=photo_m)
            # Preserve a still even if the live range cannot authorize travel.
            if settled and (source=="DIRECT" or self.centered_photo is None):
                self.centered_photo = dict(goal.current,seq=r["seq"],seconds=round(r["t_s"],3),
                                           offset_px=goal.offset,range_m=photo_m,range_source=source)
                self.centered_jpeg = self.current_jpeg
            if goal.ranges>=2:
                goal.start_bad = None
                self.high_resolution = False
                self.bypass = None
            if ready:
                self.bypass = None
                self.route80.reset_leg()
            elif goal.ranges>=2:
                if self.stage=="APPROACH" or abs(goal.offset)<=CENTER_PX:
                    goal.still = 0
                    self.stage = "APPROACH"
                    return self.route80.approach(r,g,s,pose,diag,goal,self.obstacles,scene=self.motion_scene)
            elif abs(goal.offset)<=CENTER_PX or goal.start_bad is not None:
                goal.still = 0
                return self.recover_range(r,g,s,pose,diag)
        if abs(goal.offset)>CENTER_PX:
            goal.still = 0
            self.bypass = None
            self.stage = diag["phase"] = "CENTER_OBJECT"
            speed = goal.turn()
            arc = yaw_path(s,speed*.55)
            if assess(self.motion_scene,arc) != "CLEAR":
                diag["phase"] = "TURN_BLOCKED"
                return None
            return "SCAN",[0.,0.,speed],arc
        self.bypass = None
        # Use a fresh, high-confidence photo only after turn and translation have settled.
        diag["phase"] = "SETTLE_OBJECT"
        if source!=self.photo_source:
            self.photo_source = source
            goal.still = 0
        if not settled:
            goal.still = 0
            return None
        goal.still += 1
        if goal.still >= 3:
            self.final = dict(goal.current, seq=r["seq"], seconds=round(r["t_s"],3),
                              offset_px=goal.offset,position="中间",range_m=photo_m,range_source=source)
            self.final_jpeg = self.current_jpeg
            self.outcome = "ARRIVED" if self.kind == "approach" else "FOUND"
            if self.kind=="approach" and not self.person and (
                    source=="MAP_ONLY" or photo_m<STANDOFF):
                self.outcome = "PHOTO_ONLY"
            diag["phase"] = self.outcome
        return None

    def recover_range(self,r,g,s,pose,diag):
        route,goal = self.route80,self.goal
        action = route.recover(r,g,self.motion_scene,pose,diag,goal)
        elapsed = r["t_s"]-goal.start_bad
        self.high_resolution = elapsed>=.5
        if elapsed>=3:
            r["mission78"]["map_check"] = goal.map_check(s,pose)
        if elapsed<5.5:
            return action
        # A new observation point needs independent live ground, a checked arc
        # and a previously located target well outside the entire short leg.
        if elapsed>=12:
            self.outcome = "RANGE_UNRESOLVED"
            return None
        can_view = (goal.confirmed_target is not None and goal.last_range
                    and r["mission78"]["map_check"]["status"] in ("MATCH","UNCONFIRMED")
                    and not self.person and np.linalg.norm(goal.confirmed_target-pose[:2])>self.standoff+.65
                    and r.get("strips57",{}).get("front",{}).get("clear")
                    and goal.depth.get("near_m",8)>STANDOFF+.45
                    and goal.depth["status"] in ("SPARSE","LOW_COVERAGE","NO_SHARED_POINTS"))
        if self.bypass is not None and not can_view:
            self.bypass = None
        if self.bypass is not None:
            return self.station_step(r,g,self.motion_scene,diag,"view")
        if can_view and not route.used_view:
            from as2_agent.navigation.lattice50 import dense
            scene = self.motion_scene
            for delta in (.26,-.26):
                angle = s.yaw+delta
                path = dense(np.array([[0.,0.,angle],[*(rot(angle)[:,0]*.36),angle]]))
                if assess(scene,yaw_path(scene,delta))=="CLEAR" and assess(scene,path)=="CLEAR":
                    self.bypass = (pose[:2].copy(),pose[2]+delta,.16,r["t_s"],r["seq"])
                    self.pass_moving = False
                    route.used_view = True
                    diag["phase"] = "PLAN_VIEW"
                    return None
        if elapsed>=7 and not route.used_view:
            self.outcome = "RANGE_UNRESOLVED"
        return None

    def inspect57(self, r, g, s):
        action=self.propose(r,g,s)
        if action and action[0]=="SCAN":
            if not self.obstacles.clearance(r,r["seek57"],action[1],"scan",reach=0.):
                return None
        return action

    def propose(self, r, g, s):
        diag = r["seek57"] = dict(phase=self.stage, state=r["state"])
        if self.outcome or (self.kind != "patrol" and self.previous and not self.first_hit):
            diag["phase"] = self.outcome or "CHECK_OBJECT"
            return None
        if (not g or s is None or not g.diag.get("registered") or not 0 <= r["gap_ms"] <= 50
                or r.get("state") != "LOST" or r.get("target_id") is not None):
            self.ready = 0
            if self.goal.lock:
                self.goal.still = self.goal.ranges = 0
                self.bypass = None
            diag["phase"] = "NO_MAP"
            return None
        pose = np.asarray(g.diag["odom30"],float)
        epoch = g.diag["map47"]["epoch"]
        if self.epoch is not None and (epoch != self.epoch or g.diag["map47"].get("reset")):
            self.outcome = "MAP_RESET"
            return None
        if self.odom_origin is None:
            self.odom_origin = pose[:2].copy()
        self.odom_net_m = round(float(np.linalg.norm(pose[:2]-self.odom_origin)),3)
        self.motion_scene=self.obstacles.bind(r,g,s)
        if self.motion_scene is None:
            diag["phase"]="LIDAR_UNAVAILABLE"
            return None
        self.ready += 1
        self.epoch = epoch
        if self.candidate_review and self.candidate_review.status=="REVIEW":
            diag["phase"] = "REFERENCE_REVIEW"
            return None
        if self.ready < 10:
            diag["phase"] = "BUILD_MAP"
            return None
        if self.goal.lock:
            return self.aim_object(r,g,s,pose,diag)
        s = self.motion_scene
        if self.stage == "MOVE":
            if self.bypass is None:
                self.outcome = "INTERRUPTED"
                return None
            self.distance = float(np.linalg.norm(pose[:2] - self.bypass[0]))
            action = self.station_step(r,g,s,diag,"station")
            if diag["phase"] == "BYPASS_COMPLETE":
                self.stage = "SECOND_SCAN"
                self.restart_sweep()
                self.done = False
            elif self.bypass is None:
                self.outcome = diag["phase"]
            return action
        action = super().inspect57(r,g,s)
        diag = r["seek57"]
        if diag["phase"] != "SCAN_DONE":
            if self.done:
                self.outcome = diag["phase"]
            return action
        # Search also signals done for implausible heading jumps.
        if self.extent[1]-self.extent[0] < math.tau-.02:
            self.outcome = "ODOM_JUMP"
            return None
        self.scans += 1
        if self.stage == "SECOND_SCAN":
            self.outcome = "COMPLETE"
            return None
        return self.plan_station(r,s,pose,diag)

    def plan_station(self,r,s,pose,diag):
        route = bypass_route(s, self.direction)
        if route is None and r.get("strips57",{}).get("front",{}).get("clear"):
            path = straight(s,.75)
            if (assess(s,path) == "CLEAR" and corridor56(s,path) >= .58
                    and not np.any(np.linalg.norm(s.hits-path[-1,:2],axis=1) < .53)):
                route = (0.,.75)
        if route is None:
            self.outcome = "NO_ROUTE"
            self.reason = "NO_CHECKED_PASSAGE"
            return None
        delta, length = route
        self.bypass = (pose[:2].copy(),pose[2]+delta,length,r["t_s"],r["seq"])
        self.pass_moving = self.done = False
        self.stage = diag["phase"] = "MOVE"
        return None

    def constrain(self, r, packet):
        """Only veto motion here. Every proposal still needs drive56.verified."""
        phase = r.get("seek57",{}).get("phase")
        action = packet.get("action57")
        if packet["valid"] and (action not in ("SCAN","BYPASS","APPROACH","BACKUP","SIDESTEP")
                                or packet.get("track") is not None
                                or (action in ("APPROACH","BACKUP","SIDESTEP") and
                                    (self.kind!="approach" or not self.goal.lock or self.stage!="APPROACH"))
                                or packet.get("proof57",{}).get("obstacle_source")!="LIDAR"
                                or not mission_clear(packet["proof57"],packet["cmd"])):
            self.outcome = "INVALID_ACTION"
        if self.outcome:
            zero(packet,self.outcome)
            if self.outcome in ("ARRIVED","FOUND","PHOTO_ONLY"):
                self.reason = None
        elif self.candidate_review and self.candidate_review.status=="REVIEW":
            zero(packet,"REFERENCE_REVIEW")
        elif self.kind != "patrol" and self.previous and not self.first_hit:
            zero(packet,"CHECK_OBJECT")
        elif self.goal.lock and phase not in ("CENTER_OBJECT","BYPASS","BYPASS_TURN","RANGE_RESCAN","ROUTE_TURN",
                                              "APPROACH","SIDESTEP","PREPARE_BACKUP","BACKUP"):
            self.reason = phase or packet["why"]
            if not phase:
                self.goal.still = self.goal.ranges = 0
                self.bypass = None
            zero(packet,self.reason)
        elif not packet["valid"]:
            self.reason = phase if packet["why"] == "LOST" else packet["why"]
        self.goal.in_motion = bool(packet["valid"] and packet["cmd"][0]>0 and
            packet["proof57"].get("mission80",{}).get("mode")=="approach")
        self.goal.origin = self.last_pose80[:2].copy() if self.goal.in_motion else None
        r["mission78"].update(outcome=self.outcome, stage=self.stage)

    def result(self):
        return dict(kind=self.kind, target=display_name(self.label), obstacle_source="LIDAR", outcome=self.outcome or "INCOMPLETE",
                    scans=self.scans, leg_m=round(self.distance,3), sampled=self.frames,
                    hit_frames=self.hits, first=self.first_hit, final=self.final,
                    centered_photo=self.centered_photo if self.final is None else None,
                    odom_net_m=self.odom_net_m,
                    approach_m=round(self.goal.travel,3), last_hold=self.reason,
                    target_odom_m=None if self.goal.target is None else self.goal.target.tolist(),
                    dock_odom_m=None if self.goal.dock is None else self.goal.dock.tolist(),
                    last_depth=self.goal.depth if self.kind=="approach" else None)
