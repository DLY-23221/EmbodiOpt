"""LiDAR navigation to a stationary waypoint or a measured target."""
import math

import numpy as np

from as2_agent.navigation.grid50 import wrap
from as2_agent.navigation.nav50 import Local, approach_command, rollout
from limits6 import MAX_V, horizon46
from as2_agent.navigation.side63 import SideStep
from as2_agent.navigation.pivot61 import OverlapRescan
from as2_agent.following.trail58 import Trail
from as2_agent.skills.object79 import STANDOFF
from as2_agent.navigation.recovery57 import assess, yaw_path
from as2_agent.navigation.tune63 import SIDE_PROBE, follow_speed, station_speed, detour_cap, narrow_proof


class TargetRoute:
    PIVOT_RAD_S = .18
    PIVOT_PROBE_S = .55

    def __init__(self,standoff=STANDOFF,person=False,*,point_goal=False,max_forward=MAX_V):
        # Keep the person target offset used by the approach controller. Shift
        # the planning gap by the same amount so the docking point is unchanged.
        self.face = .40 if person else 0.
        self.point_goal=point_goal
        self.local = Local(front=standoff-self.face-.36,vmax=max_forward if point_goal else MAX_V,point_goal=point_goal)
        self.trail = Trail()
        self.side = SideStep()
        self.rescan = OverlapRescan()
        self.scene = None
        self.used_view = False

    def reset_leg(self):
        self.side.anchor = None
        self.rescan.anchor = None
        self.trail.segment = self.trail.approved = None
        self.local.cancel()

    def approach(self,r,g,s,pose,diag,goal,scan,*,scene,travel=False):
        target = s.local(goal.target,pose)
        if self.face:
            target = target*(1.-self.face/max(self.face,np.linalg.norm(target)))
        # The static goal has no MOT owner. Bind recovery to this task and map epoch.
        self.scene = scene
        binding = (r["task"],None,r["path"]["map47"]["epoch"])
        recovery = bool(scan.complete and r["mission78"].get("confirmed")
                        and goal.range_m>goal.standoff+.10)
        scene.live60 = bool(recovery and r.get("back57") and r.get("trail58"))
        retry = getattr(s,"retry63",None)
        scene.reverse_hold63 = s.reverse_hold63
        if self.local.back and (not scene.live60 or scene.reverse_hold63
                or (retry and self.local.back.retry_of != retry["leg"])):
            self.reset_leg()

        def rear(back):
            return self.trail.check(r,scene,back)

        def side(plan):
            if recovery and r.get("side63"):
                self.side.consider(r,scene,plan,pose,binding,self.local.gap,approach=True,
                                   point_goal=self.point_goal)

        nav = None
        can_rescan = (travel and self.point_goal and recovery and scene.live60 and not retry
                      and not scene.reverse_hold63 and self.side.anchor is None)
        if self.rescan.anchor is not None:
            nav = {}
            self.rescan.consider(r,s,scene,pose,binding,target,nav,can_rescan)
        if self.side.escaping and not (travel and recovery and r.get("side63")
                                      and self.side.anchor[0] == binding):
            self.reset_leg()
            nav = dict(mode="SIDE_REPLAN",cmd=[0.,0.,0.])
        # Finish a checked lateral leg under the same task and epoch. The
        # original overlap recovery still owns deliberately blocked departures.
        if (nav is None and self.point_goal and recovery and r.get("side63")
                and getattr(scene,"door_curve85",None) is None
                and (self.side.anchor is not None or getattr(scene,"marked_entry85",None) is None)
                and not getattr(scene,"departure85",None) and self.local.back is None
                and self.local.turn_start is None and self.local.passage.narrow is None
                and self.local.passage.world is None):
            mode = "ESCAPE_SIDE" if self.side.escaping else "CLEARANCE_SIDE"
            candidate = dict(mode=mode,person=scene.relative(target).tolist(),cmd=[0.,0.,0.])
            side(candidate)
            if candidate["mode"] != mode:
                self.local.cancel()
                nav = candidate
            elif mode == "ESCAPE_SIDE":
                self.reset_leg()
                nav = dict(mode="SIDE_REPLAN",cmd=[0.,0.,0.])
        if nav is None:
            nav = self.local.decide(scene,pose,r["t_s"],target,np.zeros(2),np.empty((0,2)),
                                    np.asarray(g.twist),seq=r["seq"],applied_forward=r.get("applied57"),
                                    check_rear=rear if scene.live60 else None,try_pivot=side)
            # A checked forward action, pivot or reverse always has priority.
            # A spent reverse budget may also trigger a checked lateral
            # escape, but never treat unknown motion feedback as permission.
            phase = (nav.get("attempt60") or {}).get("phase")
            limited = (phase=="NO_REVERSE_FEEDBACK" and "reverse_limit85" in diag)
            if (travel and self.point_goal and recovery and r.get("side63")
                    and nav["mode"] in ("NO_ROUTE","OVERLAP","BLOCKED_ENTRY","START_OVERLAP")
                    and (limited or phase in ("REAR_VETO","SWEEP_VETO","SHORT_OR_CLOSE"))
                    and not any(nav["cmd"]) and self.side.anchor is None):
                candidate = dict(mode="ESCAPE_SIDE",person=scene.relative(target).tolist(),cmd=[0.,0.,0.])
                side(candidate)
                if "side63" in candidate:
                    nav["side63"] = candidate["side63"]
                if candidate["mode"] == "PREPARE_SIDE":
                    self.local.cancel()
                    nav.update(candidate)
            if (can_rescan and nav["mode"]=="OVERLAP" and nav.get("result")=="OVERLAP"
                    and phase in ("REAR_VETO","SWEEP_VETO","SHORT_OR_CLOSE") and not any(nav["cmd"])):
                self.rescan.consider(r,s,scene,pose,binding,target,nav,can_rescan)
                if self.rescan.anchor is not None:
                    self.local.cancel()
        if nav["mode"] not in ("SIDESTEP","PREPARE_SIDE"):
            self.side.anchor = None
        route = {k:nav[k] for k in ("mode","cmd","route","goal","result","aim62","expanded",
                 "turn_choice85","excluded_edges67",
                 "attempt60","side63","overlap85","leg_seq","completed_leg67","width56_m","curvature85",
                 "advance85","advance_check85","passage65","clearance85","brake63") if k in nav}
        if self.point_goal and nav.get("result") in ("NARROW_ARC","NARROW_STRAIGHT"):
            route.update({k:nav[k] for k in ("envelope68","opening68","curvature68") if k in nav})
        r["mission78"]["plan"] = route
        r["nav50"].update(route)
        if self.local.back and self.local.back.retry_of is not None:
            r["nav50"]["retry_of63"] = self.local.back.retry_of
        v,_,w = nav["cmd"]
        if nav["mode"] in ("PREPARE_BACKUP","BACKUP","SIDESTEP"):
            lateral = nav["mode"]=="SIDESTEP"
            kind = "SIDESTEP" if lateral else "BACKUP"
            if not recovery or (not lateral and not (scene.live60 and scene.rear
                    and getattr(scene,"trail58",False) and v<0)):
                self.reset_leg()
                diag["phase"] = "ROUTE_BLOCKED"
                return None
            reach = SIDE_PROBE if lateral else scene.probe58
            if not scan.clearance(r,diag,nav["cmd"],kind.lower(),goal.range_m,
                                    reach=reach,standoff=goal.standoff):
                return None
            if self.point_goal:
                diag["mission80"]["point85"]=goal.target.tolist()
            for key in ("remaining57","side_strip63"):
                if key in nav:
                    r["nav50"][key] = nav[key]
            diag["phase"] = nav["mode"]
            arc = None if lateral else getattr(scene,"initial_exit63",None)
            if not lateral and arc is None:
                from as2_agent.navigation.recovery57 import straight
                arc = straight(scene,-reach)
            return kind,nav["cmd"],arc
        if nav["mode"] == "PIVOT" and w:
            large=(self.point_goal and nav.get("aim62")=="PERSON"
                   and nav.get("width56_m",0.)>=.55 and abs(nav.get("heading_error",0.))>.80
                   and abs(w)>=.30)
            speed = math.copysign(.30 if large else self.PIVOT_RAD_S,w)
            arc = yaw_path(s,speed*self.PIVOT_PROBE_S)
            if assess(scene,arc)=="CLEAR":
                if self.point_goal and not scan.clearance(r,diag,[0.,0.,speed],"station",reach=0.):
                    return None
                if large:
                    diag["mission80"].update(point85=goal.target.tolist(),range_m=goal.range_m,standoff=0.)
                diag["phase"] = "ROUTE_TURN"
                return "SCAN",[0.,0.,speed],arc
        if nav["mode"]!="DRIVE" or v<=0:
            diag["phase"] = "ROUTE_"+nav["mode"]
            return None
        # Apply tracking's range and detour caps, then sweep the final curve
        # again after the mission yaw and curvature limits.
        cap = (station_speed(goal.range_m,nav["width56_m"],self.local.vmax) if self.point_goal
               else follow_speed(goal.standoff,goal.range_m,MAX_V))
        if nav.get("aim62")!="PERSON":
            cap = min(cap,detour_cap(nav["width56_m"]))
        v,w=approach_command(v,w,cap,point_goal=self.point_goal)
        return self.drive(r,scene,pose,diag,goal,scan,[v,0.,w],cap)

    def drive(self,r,scene,pose,diag,goal,scan,cmd,cap):
        v,_,w = cmd
        reach = horizon46(v,goal.standoff,goal.range_m)
        if not scan.clearance(r,diag,cmd,"approach",goal.range_m,
                              reach=reach,standoff=goal.standoff):
            return None
        if self.point_goal:
            diag["mission80"]["point85"]=goal.target.tolist()
        arc = rollout(scene,v,w,reach)
        plan = r["nav50"]
        if self.point_goal and plan.get("result") in ("NARROW_ARC","NARROW_STRAIGHT"):
            # Preserve the opening and the curvature of the full crossing, even
            # when the immediate braking probe ends before the first jamb.
            if (not narrow_proof(plan,cmd,tracking=True)
                    or assess(scene,arc,plan["envelope68"])!="CLEAR"):
                diag["phase"] = "ROUTE_BLOCKED"
                return None
        elif assess(scene,arc)!="CLEAR":
            diag["phase"] = "ROUTE_BLOCKED"
            return None
        diag.update(phase="APPROACH",reach_m=reach,speed_cap_mps=cap)
        return "APPROACH",cmd,arc

    def recover(self,r,g,s,pose,diag,goal):
        now = r["t_s"]
        if goal.start_bad is None:
            goal.start_bad = now
            self.base_yaw = pose[2]
            self.used_view = False
            self.reset_leg()
        elapsed = now-goal.start_bad
        diag.update(phase="CHECK_CHAIR_RANGE" if goal.base=="chair" else "CHECK_TARGET_RANGE",
                    wait_s=round(elapsed,2),depth_status=goal.depth["status"])
        if elapsed < 1.5:
            return None
        # Look slightly to both sides, then restore the measured heading.
        desired = .105 if elapsed<2.55 else -.105 if elapsed<4.25 else 0.
        error = wrap(self.base_yaw+desired-pose[2])
        if elapsed<5.5 and abs(error)>.025:
            speed = math.copysign(.14,error)
            arc = yaw_path(s,speed*self.PIVOT_PROBE_S)
            if assess(s,arc)=="CLEAR":
                diag["phase"] = "RANGE_RESCAN"
                return "SCAN",[0.,0.,speed],arc
            diag["phase"] = "TURN_BLOCKED"
        return None
