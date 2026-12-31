"""Predict escape steps off the control thread. Every step still needs a fresh local trial."""
from dataclasses import dataclass
import math

import numpy as np

from as2_agent.inspection.departure85 import MOVES
from as2_agent.inspection.recovery_advice85 import STEP_MODES, REPLY_SECONDS, verified_steps
from as2_agent.inspection.semantic85 import project_fixed
from as2_agent.navigation.grid50 import rot, wrap, PASSAGE
from as2_agent.navigation.tune63 import REVERSE_DISTANCE
from as2_agent.following.trail58 import SHORT_PROBES


def forecast(pose, goal, room, planner, options):
    """A proposed endpoint must reconnect to a goal. It need not be closer."""
    from as2_agent.inspection.door_arc85 import approach_arc
    from as2_agent.mapping.passage99 import clear

    pose = np.asarray(pose, dtype=float)
    outgoing = room is not None and room.exiting and not room.index
    result = {}
    for key, mode in STEP_MODES.items():
        axis, length, _ = MOVES[mode]
        if mode in options.get("excluded", ()):
            continue
        # Match the existing rear proof lengths, preserving the braking reserve.
        lengths = (sorted({min(REVERSE_DISTANCE,round(probe-.02,6)) for probe in SHORT_PROBES})
                   if mode=="BACKUP" else [length])
        for distance in lengths:
            after = pose.copy()
            after[:2] += rot(pose[2]) @ axis * distance
            if room is not None and not clear(room.grid,room.lo,[pose,after],PASSAGE):
                continue
            opened = []
            if outgoing:
                for name,target in room.goals.items():
                    arc = approach_arc(room.door,after,target)
                    if arc is not None and clear(room.grid,room.lo,np.vstack((after,arc.path)),PASSAGE):
                        opened.append(name)
            else:
                try:
                    route=planner(after.tolist(),list(goal),**options)
                except ValueError:
                    continue
                if (route is not None and len(route)>=2 and getattr(route,"departure",None) is None
                        and math.dist(route[-1][:2],goal[:2])<.01):
                    opened.append("STATION")
            if opened:
                result[key]=dict(leg_m=distance,opened=sorted(opened))
                break
    return result


@dataclass
class Retry:
    pose: np.ndarray
    odom: np.ndarray
    epoch: int
    since: float
    prediction: object
    mode: str = ""
    length: float = 0.
    asked: bool = False


def eligible(station, pose, scene):
    point,room,door=station.point_visit,station.meeting,station.door_view
    if (point is None or point.portal is not None or station.turn_recovery.fixed is None
            or point.registration.ambiguous or point.registration.relocate):
        return False
    if room is None:
        return door is None
    return bool(door and not room.index and not (room.exiting and room.arc_review)
                and room.recovery_space(door,pose,scene))


def start(station,pose,goal,odom,scene,now,options):
    if not eligible(station,pose,scene):
        return False
    if station.retry_origin is None or math.dist(station.retry_origin,odom[:2])>.30:
        station.retry_origin=odom[:2].copy()
        station.retry_modes.clear()
    station.invalidate()
    future=station.pool.submit(forecast,pose.copy(),list(goal),station.meeting,station.planner,
                               dict(options,excluded=tuple(set(options.get("excluded",())) | station.retry_modes)))
    station.route_retry=Retry(pose.copy(),odom.copy(),station.point_visit.epoch,now,future)
    return True


def step(station,r,g,live,bound,pose,odom,diag):
    """Remain stationary during prediction and selection. Run one existing controller only."""
    retry,point,advice=station.route_retry,station.point_visit,station.advice
    now=r["t_s"]
    detail=diag["route_recovery85"]=dict(status="EVALUATING")
    station.hold(diag,"ROUTE_NO_ROUTE")

    def finish(status, *, failed=False):
        detail["status"]=status
        station.invalidate()
        station.allowed=None
        if failed:
            station.outcome="NO_ROUTE"
        else:
            station.hold(diag,"STATION_REPLAN")

    if (not eligible(station,pose,bound) or point.epoch!=retry.epoch
            or not station.floor_fix85(r,g) or not station.obstacles.complete):
        return finish("BINDING_LOST")
    if now-retry.since>REPLY_SECONDS+10:
        return finish("EXHAUSTED",failed=True)
    scene=project_fixed(bound,pose,station.turn_recovery.fixed)
    station.motion_scene=scene
    scene.openings85=live
    point.target=point.destination.copy()
    point.range_m=math.dist(point.target,odom[:2])
    point.remaining=[]
    if retry.mode:
        # A reset or a fresh binding cancels the controller's original anchor.
        # Never initialize a second translation from the cached prediction.
        if ((retry.mode=="BACKUP" and station.route80.local.back is None)
                or (retry.mode=="FORWARD" and station.route80.local.turn_start is None)
                or (retry.mode in ("LEFT","RIGHT") and station.route80.side.anchor is None)):
            return finish("CONTROLLER_RESET")
    else:
        if (math.dist(pose[:2],retry.pose[:2])>.025 or abs(wrap(pose[2]-retry.pose[2]))>.025
                or math.dist(odom[:2],retry.odom[:2])>.025 or abs(wrap(odom[2]-retry.odom[2]))>.025):
            return finish("POSE_CHANGED")
        if not retry.prediction.done() or not np.linalg.norm(g.twist)<=.04:
            return
        try:
            predicted=retry.prediction.result()
        except (OSError,ValueError):
            return finish("FORECAST_ERROR",failed=True)
        detail["predicted"]=predicted
        directions=diag["directions85"]={}
        def verify(keys):
            return verified_steps(station.route80,r,g,live,scene,odom,point,station.obstacles,
                                  [k for k in keys if k in predicted],directions=directions,ground=diag.setdefault("ground85",{}),
                                  predicted=predicted)
        offers=verify(list(predicted))
        detail.update(status="CHECKED",available=list(offers))
        if advice is not None and (retry.asked or (offers and (len(offers)>1 or station.retry_modes))):
            # Use the same model request, memory, images and reply expiry as local detours.
            if not retry.asked:
                advice.since=now-2.
                retry.asked=True
            advice.guide(point,scene,odom,now,point.epoch,diag,pose=pose,pair=station.pair,
                         stamp=r["stamp_ns"],steps=verify,directions=directions,route_only=True)
            key=diag.get("recovery_choice85")
            if key not in offers:
                detail["status"]="WAIT_REPLY" if advice.pending else "NO_SELECTION"
                return
        elif offers:
            key=min(offers,key=lambda k:(offers[k]["leg_m"],-offers[k]["width_m"]))
        else:
            detail["status"]="NO_VERIFIED_STEP"
            if not getattr(advice,"stall",None) and now-retry.since>=2.:
                return finish("EXHAUSTED",failed=True)
            return
        retry.mode=STEP_MODES[key]
        retry.length=offers[key]["leg_m"]
        station.retry_modes.add(retry.mode)
    scene.departure85=retry.mode
    scene.advised_side85=retry.mode in ("LEFT","RIGHT")
    if retry.mode=="BACKUP":
        scene.short_probe85=True
        scene.reverse_limit85=retry.length
    detail.update(status="EXECUTING",mode=retry.mode,length_m=retry.length)
    r["mission78"].update(confirmed=True,range_m=point.range_m,target_odom_m=point.target.tolist(),
                          dock_odom_m=point.destination.tolist(),epoch=point.epoch)
    action=station.route80.approach(r,g,live,odom,diag,point,station.obstacles,scene=scene,
                                    travel=station.route80.side.escaping)
    nav=r["nav50"]
    station.phase=diag["phase"]
    if advice is not None:
        advice.record_step(nav,odom,now)
    if (nav.get("completed_leg67") is not None
            or nav.get("mode") in ("SIDE_REPLAN","REPLAN_AFTER_ADVANCE")):
        if station.meeting and station.meeting.exiting:
            station.exit_unroutable.clear()
            station.exit_prompted=False
        return finish("REPLAN_FROM_MEASUREMENT")
    expected={"BACKUP":"BACKUP","LEFT":"SIDESTEP","RIGHT":"SIDESTEP","FORWARD":"APPROACH"}
    if not action:
        if nav.get("mode")=="PREPARE_SIDE" and station.route80.side.anchor is not None:
            return
        return finish("VETO")
    if action[0]!=expected[retry.mode] or (retry.mode=="FORWARD" and nav.get("result")!="TURN_ADVANCE"):
        return finish("CHANGED_ACTION")
    station.allowed=action[0]
    return action
