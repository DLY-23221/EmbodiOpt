"""Operator feedback only. These functions do not send commands or grant permission."""

from collections import Counter
import json
from limits6 import FRAME_MAX
from as2_agent.navigation.tune63 import IDENTITY_WAIT, SOFT_DEPTH_HOLD


def cue(r, s):
    state = r.get("state")
    why = s.get("why", "NO_FEEDBACK")
    plan = r["follow6"]["why"]
    active = s.get("active", False)
    if s.get("fault35"):
        return (
            "FAULT / Q SAVE",
            f"故障 {s['fault35']}，请用遥控器确认停稳，Q 保存退出。R 无法清除故障",
        )
    if why == "STOP_ACK_WAIT":
        return ("STOP / RETRY", "尚未收到停车确认，正在重试停车。请用遥控器确认停稳，S 取消任务。")
    if plan == "SELF_REF_UNCERTAIN" or r.get("path", {}).get("status") == "SELF_REF_UNCERTAIN":
        path = r.get("path", {})
        n, ratio = path.get("anchor_n"), path.get("anchor_match")
        detail = f"参考点 {n} 个，匹配率 {ratio:.2%}。" if ratio is not None else ""
        return ("AUTO / SELF CHECK", detail + "机身回波复核中，地图暂停更新，等待有效新观测。")
    if s.get("waiting35") and s.get("auto_task"):
        if why == "CHECKING_STOP":
            if s.get("settling_for64") == "FRAME_STALE":
                return ("FRAME LATE / STOP CHECK", "新计划未及时送达，正在确认停稳。请查看排队和规划耗时。")
            return ("AUTO / STOP CHECK", "正在确认停稳。任务已保留，S 取消")
        if why == "WAIT_FRESH" and plan == "SCAN57":
            return ("AUTO / RECHECK", "正在复核新数据和搜索路径，通过后自动继续。S 取消")
    if why == "FRAME_STALE":
        return (
            "FRAME LATE",
            "运控未及时收到有效新帧，已暂停。新帧和原任务重新通过检查后才能恢复。",
        )
    if plan == "PROCESS_STALE":
        return ("COMPUTE LATE", "当前帧计算超过有效期。任务保留，等待新计划。")
    if why == "STATE_STALE":
        return ("FEEDBACK LATE", "运动状态反馈超时，等待新反馈。")
    if why == "STEP_LIMIT" and s.get("reverse_limit63"):
        return ("BACKUP / LIMIT", "本段倒车已达执行上限，停稳后从当前位置重新规划。")
    if why == "NO_REVERSE_FEEDBACK":
        return ("BACKUP / CHECK MOTION", "退距不足或方向异常，本任务已暂停倒车。请核实实机方向和里程计。")
    brake = r.get("nav50", {}).get("brake63")
    if brake and plan == "PATH_BLOCKED":
        label = {"FORWARD": "前移", "SIDE": "侧移", "YAW": "偏航"}[brake["cause"]]
        return ("BACKUP / " + brake["cause"], f"预测{label}超限，暂停直退，保留本段终点。")
    if plan == "UNKNOWN_GROUND":
        return ("GROUND COVERAGE", "拟执行路线上的地面证据不足，等待重新规划。")
    if plan == "CENTER57":
        return ("CENTER / YAW ONLY", "目标在画面侧边，正在原地转向。测距恢复后再前进。")
    if plan in SOFT_DEPTH_HOLD:
        return ("DEPTH REVIEW", "目标深度暂不可靠，正在重新测距。")
    seek = r.get("seek57") or {}
    phase = seek.get("phase") or ""
    if r.get("mission78"):
        job = r["mission78"]
        # A scan without a usable map skips inspect57. Station.constrain
        # still reports the current stage, without any turn diagnostics.
        if job.get("kind")=="station" and not phase:
            phase=job.get("stage") or plan
        if job.get("kind")=="station" and phase!="PERSON_UNCERTAIN":
            drift=seek.get("exit_drift85") or {}
            status=drift.get("status")
            if status=="BRAKE":
                return ("TURN / BRAKE",f"转向时已前移 {drift['forward_m']*100:.1f} 厘米，停稳后核对退路。")
            if status=="BRAKE_TIMEOUT":
                return ("TURN / CHECK","未在限定时间内停稳，取消本次短退。")
            if status=="BACKUP" and phase in ("BACKUP","PREPARE_BACKUP"):
                return ("TURN / BACKUP",f"转向后计划短退 {drift['planned_m']*100:.1f} 厘米，执行前复核。")
            if status=="VETO":
                if drift.get("reason")=="INSUFFICIENT_PROGRESS":
                    return ("TURN / REPLAN","可退距离不足以接近门外目标，取消本次短退。")
                why=drift.get("rear") if drift.get("reason")=="REAR_VETO" else drift.get("reason")
                return ("TURN / CHECK",f"转向后退路未通过复核（{why}），本次不后退。")
            if phase=="STATION_SETTLE" and "equipment_frames85" in seek:
                n=seek["equipment_frames85"]
                action="等待停稳拍照" if not n else f"已拍摄 {n}/3 帧"
                if seek.get("blocked_view85"):
                    action="转向受阻，原地取景，"+action
                return (f"{job['target']} / ARRIVED",f"已到达观察区，{action}。")
            turn=seek.get("turn_recovery85")
            if turn and phase=="TURN_BLOCKED":
                checks=turn.get("checks") or {}
                rear={"MAP_OCCUPIED":"后方地图有占用","TURN_STILL_BLOCKED":"后退后仍无法转向",
                      "OUTSIDE_STATION":"后退会离开到站区","ALREADY_TRIED":"已尝试后退",
                      "REVERSE_DISABLED":"后退不可用","MAP_GAP":"后方地面记录不足"}
                if turn.get("waiting")=="BRAKE":
                    return ("TURN / BRAKE","转向受阻，停稳后检查两侧和退路。")
                side=("侧方雷达未核实可通行" if checks.get("LEFT")==checks.get("RIGHT")=="SIDE_SCAN"
                      else "侧移未通过")
                return ("TURN_BLOCKED",side+"，"+rear.get(checks.get("BACKUP"),"后退未通过")+"。保留任务，S 结束。")
            if phase=="STATION_FACE" and (seek.get("exit_arc85") or {}).get("state")=="TURN_TO_ARC":
                return ("EXIT / TURN","调整朝向，准备沿弧线出门。")
            hint={"LOCATING":"核对实验室底图","STATION_PLAN":"规划到站路线","STATION_ALIGN":"对齐下一段",
                  "EXIT_GOAL":"本机 Qwen 正在选择门外目标","EXIT_ARC_REVIEW":"停稳复核出门弧线",
                  "BACKUP_SETTLE":"本段倒车已结束，等待确认停稳",
                  "RETREAT_BLOCKED":"倒车结束后仍未找到可执行的路线，已停止",
                  "HOME_ADJUST_BLOCKED":"返回区调整受阻，已停止重复掉头",
                  "STATION_FACE":"调整观察方向","STATION_SETTLE":"等待停稳采样","BYPASS":"沿已检查路线前进",
                  "STATION_ADJUST":"等待停稳，复核到站短步调整",
                  "STATION_DRIFT":"等待停稳，核对是否已离开到站区",
                  "ROUTE_PREPARE_SIDE":"核对侧移空间","SIDESTEP":"正在侧移让出空间",
                  "PREPARE_BACKUP":"已核实退路，准备后退","BACKUP":"正在沿地图退让",
                  "STATION_REPLAN":"重新检查转向和路线",
                  "NO_MAP":"等待地图","BYPASS_TURN":"转向下一段","PERSON_CONFLICT":"行人或预测轨迹与动作范围重叠",
                  "LIDAR_UNAVAILABLE":"当前帧雷达数据不完整，等待新扫描",
                  "SIDE_AVOID":"原路线靠近侧方候选，沿通过复核的路线绕行",
                  "HOLD_FIX":"当前定位不稳，暂停并复核","RELOCALIZING":"停车重新定位"}
            return (f"{job['target']} / {phase}",hint.get(phase,phase)+"。S 结束。")
        cue = {"REFERENCE_REVIEW":"本机 Qwen 正在核对候选物品",
               "CENTER_OBJECT":"对准目标", "TURN_BLOCKED":"转向空间不足",
               "ROUTE_TURN":"沿规划路线转向", "RANGE_RESCAN":"调整观察角度重新测距",
               "LIDAR_UNAVAILABLE":"当前帧雷达数据不完整，等待新扫描",
               "PERSON_UNCERTAIN":"行人位置或速度待确认", "PERSON_CONFLICT":"行人可能进入行走路线",
               "PLAN_VIEW":"规划新的观察位置", "RANGE_UNRESOLVED":"多次观测后仍无法测距",
               "CHECK_CHAIR_RANGE":"等待椅子表面的可靠测距", "PERSON_VISIBLE":"有人入镜，暂停前进",
               "PLAN_APPROACH":"规划接近路线", "SETTLE_OBJECT":"等待停稳并居中拍照",
               "PHOTO_ONLY":"已停稳拍照，未确认到达指定距离",
               "CHECK_TARGET_RANGE":"正在复核目标距离",
               "OBJECT_LOST":"原目标丢失", "ARRIVED":"已接近并居中", "FOUND":"已居中"}.get(phase)
        if phase == "CHECK_CHAIR_RANGE":
            cue += " "+str((job.get("depth") or {}).get("status",""))
        if job["stage"] == "APPROACH" and phase == "APPROACH":
            cue = "正在接近目标"
        if phase in ("BACKUP","PREPARE_BACKUP","SIDESTEP"):
            cue = "前路受阻，正在侧移" if phase=="SIDESTEP" else "前路受阻，正在沿地图退让"
        if phase == "PERSON_UNCERTAIN":
            reasons = {"CENTRAL":"靠近画面中央","SIDE_NEAR":"近处有回波",
                       "NO_TORSO_RANGE":"两组投影未能同时确认最近回波",
                       "MOVING_UNRESOLVED":"疑似在移动，距离仍未确认",
                       "POSSIBLE_WALL":"框内回波可能来自后方墙面",
                       "LOW_COVERAGE":"躯干区域雷达覆盖不足",
                       "SIDE_CLOSING":"近场回波距离缩短，未确认行人移动","SIDE_COVERAGE":"雷达覆盖不足",
                       "SIDE_OCCLUDED":"画面边缘有遮挡，正在检查侧方净空",
                       "MIXED_DEPTH":"框内回波混杂","TWO_LAYERS":"框内有两层物体",
                       "WIDE_DEPTH":"框内远近差异大","SMALL":"框太小","PROJECTION_DISAGREEMENT":"两次投影测距不一致",
                       "LOW_SHARED_SUPPORT":"共同测距点不足",
                       "SIDE_INWARD":"框向画面中央偏移，未确认行人移动",
                       "SIDE_HISTORY":"等待连续雷达帧","SIDE_STALE":"雷达帧不连续",
                       "SPARSE":"躯干回波不足","EDGE_CROP":"边缘裁切",
                       "NO_UNIQUE_TRACK":"跟踪编号不确定","NEED_VELOCITY":"等待速度估计"}
            people=job.get("people",[])
            index=seek.get("blocking_box")
            order=[index] if isinstance(index,int) and 0<=index<len(people) else range(len(people))
            for index in order:
                person=people[index]
                reason = person.get("review",person["status"])
                if reason not in ("OK","DUPLICATE_OBSERVATION","SIDE_CLEAR","SIDE_PENDING","LOW_CONF"):
                    cue = f"行人候选 P{index+1} {person.get('confidence',0):.0%}"
                    if person.get("chair_overlap",0)>=.5:
                        cue+="，与座椅重叠"
                    if person.get("motion_state") or person.get("qwen_person"):
                        from as2_agent.following.pedestrian_review import TEXT,review_label
                        cue+="，五帧复核"+TEXT.get(review_label(person),"看不清")
                        if "person_displacement_m" in person:
                            cue+=f"，净位移 {100*person['person_displacement_m']:.1f} 厘米"
                    if person.get("box_depth"):
                        cue+="，框内距离未知"
                    if reason=="SIDE_CLOSING" and person.get("sector_minima_m"):
                        values="→".join(f"{v:.2f}" for v in person["sector_minima_m"])
                        cue+=f"，侧方最近回波 {values} 米，未确认行人移动"
                    elif reason=="TORSO_NEAR" and person.get("torso_min85"):
                        cue+=f"，框内最近回波 {min(person['torso_min85']):.2f} 米，无法区分前后层"
                    elif reason=="SIDE_NEAR" and "near_bound85" in person:
                        cue+=f"，框内回波距离下限 {person['near_bound85']:.2f} 米，净空不足"
                    elif reason=="SIDE_NEAR" and "min_return_m" in person:
                        cue+=f"，侧方净空复核，最近回波 {person['min_return_m']:.2f} 米"
                    else:
                        cue+="，"+reasons.get(reason,reason)
                    break
        if cue:
            distance = None if phase=="PERSON_UNCERTAIN" else job.get("range_m")
            meter = f"，距离约 {distance:.2f} 米" if distance is not None else ""
            return (f"{job['kind'].upper()} / {phase}", f"{cue}{meter}。S 结束。")
        return (f"{job['kind'].upper()} / {phase}", f"主动任务 {job['target']}，已完成环视 {job['scans']} 次。S 结束。")
    if phase.startswith("SWEEP_") and state == "LOST":
        denial = seek.get("retreat_denied63")
        info = "退路检查未通过 " + denial if denial else "暂无可执行退路"
        return ("SEARCH / " + (denial or phase), "目标已丢失，转身受阻。" + info + "，正在重新检查。")
    if phase.startswith("BYPASS"):
        return (phase, "丢失目标，正在检查绕行路线和转身空间。S 取消。")
    if plan == "SCAN57":
        covered = seek.get("covered", 0.)
        return (f"SCAN {covered:.0f}/360", "转身寻找目标，确认身份后恢复跟随。S 取消。")
    if plan == "SIDESTEP57" and r["follow6"].get("valid"):
        side = "LEFT" if r["follow6"]["cmd"][1] > 0 else "RIGHT"
        return ("SIDE / " + side, "计划短距侧移，观察机身两侧。按 S 取消。")
    if plan in IDENTITY_WAIT:
        return ("CHECK ID", "目标身份暂未确认，已暂停，等待同一目标恢复。")
    turn = r.get("nav50", {}).get("turn61") or {}
    if (
        turn.get("reason") == "PIVOT"
        and plan == "NAV_PIVOT"
        and r["follow6"].get("valid")
    ):
        side = "LEFT" if turn["delta_rad"] > 0 else "RIGHT"
        return (
            "PIVOT / " + side,
            "原地调整方向，逐帧检查机头、机尾和两侧。",
        )
    a = r.get("nav50", {}).get("attempt60") or {}
    if a.get("phase") == "SWEEP_VETO" and r.get("nav50", {}).get("edge62", {}).get(
        "exit"
    ):
        return ("EXIT / OCCUPIED", "退路或当前机身包络与占用冲突，正在重算。")
    if a.get("phase") == "SWEEP_VETO":
        return ("RETREAT / BLOCKED", "直退包络与占用冲突或尾部缺少地面证据，保持静止。")
    if a.get("phase") == "REAR_VETO":
        reason = (r.get("rear58") or {}).get("reason", "UNKNOWN")
        return ("REAR / " + reason, "当前退路未通过复核，保持静止。请检查机尾盲区。")
    if a.get("phase") == "READY":
        return ("RETREAT / READY", "已规划短退，等待运控复核，尚未确认执行。")
    if a.get("phase") == "NEED_NEW_APPROACH":
        return ("RETREAT / REPLAN", "本次短退段已结束或已过期，正在检查新路线。")
    if r.get("nav50", {}).get("planner_mode56") == "REPLAN_AFTER_BACKUP":
        return ("BACKUP / REPLAN", "退让结束，停车复核后重新规划。S 取消")
    if plan == "BACKUP57" and r["follow6"].get("valid"):
        return (
            "BACKUP / " + r.get("rear58", {}).get("source", "CHECK"),
            "计划低速后退，注意机尾盲区。按 S 取消",
        )
    if r.get("nav50", {}).get("planner_mode56") == "START_OVERLAP":
        return (
            "START OVERLAP / S STOP",
            "机身轮廓与地图重叠，复核离开方向。已贴住时请先停止并接管。",
        )
    if r["follow6"].get("action57") and r["follow6"].get("valid"):
        return (
            plan + " / S STOP",
            "当前候选动作 " + plan + "，以 SDK 反馈为准。按 S 停止",
        )
    if (
        plan == "TRAJECTORY_BLOCKED"
        and r.get("sweep17", {}).get("recovery48") == "FOOTPRINT"
    ):
        return (
            "BODY ZONE / S STOP",
            "当前检查框已与障碍格重叠。每帧复查，清空后可能自动恢复。若已贴住请按 S 取消并接管。",
        )
    if plan in ("PATH_BLOCKED", "TRAJECTORY_BLOCKED"):
        return ("PATH / REPLAN", "路径检查未通过，任务保留，等待可行路线。")
    if s.get("waiting35") and s.get("auto_task"):
        if s.get("wait_reason45") == "TARGET_CHANGED" and why == "WAIT_FRESH":
            return (
                "AUTO / CHECK ID",
                "目标编号发生变化，等待原目标或重识别确认。S 取消",
            )
        if state in ("LOST", "CONFIRM", "UNCERTAIN"):
            return (
                "AUTO / FIND TARGET",
                "等待找回原目标，复核通过后会自行起步。S 取消",
            )
        return (
            "AUTO / RECHECK",
            "任务保留，正在复核通信、原目标和路径，通过后会自行起步。S 取消",
        )
    if s.get("auto_task") and why in (
        "FRAME_STALE",
        "WAIT_FRESH",
        "STATE_STALE",
        "PROCESS_STALE",
    ):
        return (
            "AUTO / WAIT DATA",
            "暂停运动，保留任务。新数据和原目标复核通过后自动继续。S 取消",
        )
    if why in ("NO_FEEDBACK", "FRAME_STALE", "STATE_STALE", "ACK_WAIT"):
        return ("WAIT FOR DATA", "等待新画面和运控反馈，先确认机器狗停稳")
    if active and plan == "REID_RECHECK":
        return ("AUTO  /  CHECK ID", "已停车，正在重新核对原目标，无需按 F。S 撤销")
    if why == "CHECKING_STOP" and active:
        reason = s.get("settling_for64")
        if reason:
            return ("WAIT STILL / " + reason, f"因 {reason} 停车，正在确认停稳。任务保留，S 撤销。")
        return (
            "AUTO  /  WAIT STILL",
            "已暂停，保留跟随授权。停稳并复核通过后可自行继续，S 撤销",
        )
    if why == "CHECKING_STOP":
        return ("CHECKING STOP", "正在检查是否已停稳")
    if why == "BRAKE_DONE":
        return (
            "TRIAL DONE / Q SAVE",
            "制动试验已停稳，Q 保存报告。是否形成完整样本以报告为准。",
        )
    if why == "BRAKE_INTERRUPTED":
        return (
            "INTERRUPTED / Q SAVE",
            f"本轮已中断并停稳，原因 {s.get('trial_outcome')}。Q 保存报告。",
        )
    if s.get("brake_test") and s.get("auto_task") is None and not active:
        return (
            "TRIAL OFF / Q SAVE",
            "本轮制动试验结束，确认停稳后 Q 保存。R 会重新选人并启动下一轮。",
        )
    if s.get("auto_enabled") and s.get("auto_task") is None and not active:
        cause = s.get("auto_off_reason45") or "RESELECT"
        return (
            "AUTO OFF / " + cause,
            f"自动跟随已撤销，原因 {cause}。确认现场后，按 R 或输入新描述启动新任务",
        )
    if plan == "BRAKE_ALIGN":
        return (
            "BRAKE / CENTER",
            "单次制动测试，目标请在机身正前方 2.5 米以外。居中且检查通过将自动起步。",
        )
    if why == "STARTING":
        return ("START CHECK", "启动复核中，无需再次按 F")
    if not active and why == "NEED_LOW" and s.get("auto_low44") and s.get("auto_task"):
        return ("AUTO / LOW", "等待停稳和首个有效目标计划，自动切低速档并复核。S 取消")
    if not active and why == "NEED_LOW":
        return (
            ("L   SET LOW", "保持静止，在画面按 L 切低速档")
            if s.get("can_low")
            else ("WAIT FOR LOW", "等待机身站稳和低速档检查")
        )
    if why in ("LOW_RPC_ERROR", "LOW_NOT_VERIFIED"):
        return (
            "LOW / FAILED",
            "低速档请求失败或未读回确认，保持停止。请核对遥控器档位，按 Q 保存报告。",
        )
    if why == "VERIFY_LOW":
        return ("CHECKING LOW", "正在确认低速档")
    if state == "RETRY_WAIT":
        return ("QWEN / RETRY", "选人请求暂时失败，将使用新画面自动重试，无需按 R")
    if state in ("RESELECT", "PAUSED", "AMBIGUOUS", "API_ERROR", "NO_MATCH"):
        return ("R   RESELECT", "按 R 重选或在终端输入新描述")
    if s.get("auto_task") and r.get("seek43"):
        phase = r["seek43"]["phase"]
        if plan in ("SEARCH_LEFT", "SEARCH_RIGHT"):
            side = "左" if plan == "SEARCH_LEFT" else "右"
            return (
                "SCAN / " + plan[7:],
                f"计划向{side}原地搜索。找到候选后先停转复核。S 取消",
            )
        if plan in ("UNKNOWN_GROUND", "TRAJECTORY_BLOCKED"):
            return ("SCAN / " + plan, "转向路径未通过检查，保持静止并继续识别。S 取消")
        if phase == "WAIT_CLEAR":
            return (
                "NEAR / WAIT",
                "已记住目标方向，上次有效距离过近，等待原目标重新出现。S 取消",
            )
        if phase == "WAIT_RETURN":
            return ("WAIT RETURN", "本轮搜索结束，等待原目标重新出现。S 取消")
        if phase == "REVIEW":
            return ("CHECK ID", "有待复核的候选，停止转向，继续核对原目标。S 取消")
    if s.get("auto_task") and not active and state in ("LOST", "CONFIRM", "UNCERTAIN"):
        return (
            "AUTO / FIND TARGET",
            "等待重新确认原目标，找回且路径通过后可自行继续。S 取消",
        )
    if state in ("LOST", "CONFIRM", "UNCERTAIN") and not active:
        return (
            "LOOKING FOR TARGET",
            "正在找回原目标，重新锁定后按画面提示操作。R 可重选",
        )
    if state == "ASKING":
        return ("SELECTING", "正在按描述选人")
    if active:
        if s.get("recovering"):
            return ("PAUSED  /  RECHECK", "暂停复核，条件恢复后可能继续，按 S 取消")
        if why == "ALIGN_REVIEW":
            return ("ALIGN / RECHECK", "正在复核距离，仅原地对准。S 取消")
        if why == "AT_DISTANCE":
            return ("HOLDING DISTANCE", "已到跟随距离，目标走远后可继续跟随")
        if why in (
            "NAV_DRIVE",
            "NAV_PIVOT",
            "APPROACH",
            "APPROACH_TURN",
            "DETOUR",
            "ALIGN_ONLY",
            "ALIGN_DEPTH",
            "ALIGN_BLOCKED",
        ):
            return ("FOLLOW ON   /   S STOP", "跟随中，按 S 或空格撤销")
        return ("PAUSED  /  S CANCEL", "跟随暂停，条件恢复后可能继续，按 S 取消")
    if s.get("auto_task") and why in ("READY", "STABILIZING", "NOT_STILL"):
        return ("AUTO / START CHECK", "自动启动复核中，无需按 F。S 撤销")
    if (
        s.get("can_start") is True
        and why in ("READY", "STABILIZING")
        and r.get("target_id")
        and r["follow6"].get("valid")
    ):
        return ("F   START FOLLOW", "核对绿框内的人和路径，确认后在画面按 F")
    if plan == "TRAJECTORY_BLOCKED" and why == plan:
        return ("PATH BLOCKED", "当前轨迹有阻挡，复核通过后才能启动")
    return ("WAIT  /  " + why, "尚未启动，当前状态 " + why)


def review(out):
    def rows(name):
        path = out / name
        if path.is_file():
            with path.open() as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(r, dict):
                        yield r

    import statistics

    start = None
    durations, settle = [], []
    by_seq = {}
    events = Counter()
    causes = Counter()
    completed = 0
    success = Counter()
    for r in rows("drive_events.jsonl"):
        tag = r.get("event")
        if tag:
            events[tag] += 1
        if (tag in ("STOP", "DISARM") and r.get("why") == "BACKUP_COMPLETE"
                and r.get("acknowledged") is not False):
            completed += int(tag == "STOP" and r.get("acknowledged") is True)
        elif tag in ("STOP", "DISARM", "REJECT", "FAULT"):
            causes[tag + "_" + str(r.get("why"))] += 1
        if tag == "QUIET" and "delay" in r:
            settle.append(r["delay"])
        if tag == "STOP" and r.get("acknowledged"):
            if start is not None and r.get("t") is not None:
                durations.append(r["t"] - start)
            start = None
            if r.get("why") == "TRAJECTORY_BLOCKED" and "seq" in r:
                by_seq[r["seq"]] = True
        if tag == "MOVE" and r.get("code") == 0:
            if start is None:
                start = r.get("t")
            x, _, w = r["cmd"]
            success[
                "forward"
                if x > 0
                else "reverse"
                if x < 0
                else "turn_only"
                if w
                else "zero"
            ] += 1
            if x > 0 and w:
                success["forward_turn"] += 1
    prev = None
    gaps = []
    camera = Counter()
    for r in rows("camera.jsonl"):
        camera[r["state"]] += 1
        if r["state"] != "NEW":
            continue
        if prev is not None and r["t"] - prev > FRAME_MAX:
            gaps.append(round((r["t"] - prev) * 1000, 1))
        prev = r["t"]
    stop_causes, stop_cells = Counter(), Counter()
    if by_seq:
        for r in rows("trace.jsonl"):
            if r.get("seq") not in by_seq:
                continue
            w = r.get("sweep17", {})
            stop_causes[w.get("source19", "UNKNOWN")] += 1
            for i, j in w.get("hits", []):
                stop_cells[f"{i * 5},{j * 5}"] += 1

    def stats(values):
        return (
            {
                "n": len(values),
                "total_s": round(sum(values), 3),
                "median_s": round(statistics.median(values), 3),
                "max_s": round(max(values), 3),
            }
            if values
            else {"n": 0}
        )

    from as2_agent.diagnostics.audit62 import feedback_intervals

    reverse = feedback_intervals(rows("drive_events.jsonl"), rows("sport_state.jsonl"))
    return dict(
        rear_intervals62=reverse,
        completed_move_intervals=stats(durations),
        quiet_delays=stats(settle),
        actual_stop_sources=dict(stop_causes),
        hit_cells_cm=dict(stop_cells),
        events=dict(events),
        causes=dict(causes),
        backup_complete67=completed,
        acknowledged_moves=dict(success),
        camera=dict(camera),
        camera_gaps_over_240ms=len(gaps),
        max_long_gap_ms=max(gaps, default=None),
        pairing="lidar_trigger",
        time_shift_ms=None,
    )
