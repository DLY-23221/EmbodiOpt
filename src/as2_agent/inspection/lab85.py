"""Site-bound inspection tools. Only the existing preview50 + Guard child can move."""
import argparse
from datetime import datetime,timedelta,timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

from as2_agent import ROOT
sys.path[:0]=[str(ROOT/"core"),str(ROOT)]
import cv2
import numpy as np
from as2_agent.inspection import semantic85 as sem
from as2_agent.inspection.assets85 import ATLAS_STATIONS,EXT_POINTS,ZONE_NAMES,patrol_atlas,visit_scope
from as2_agent.inspection.report85 import inventory_text

REPORTS=ROOT/"reports"/"inspection"
TZ=timezone(timedelta(hours=8))
HALT={"LOCALIZATION_LOST","POSE_CONFLICT","POSE_JUMP","MAP_RESET","SESSION_ERROR","DRIVE_FAULT","CANCELLED","INCOMPLETE","TIMEOUT"}
INSPECT_VERB=r"检查|巡查|巡检|清点|盘点|核查|数一下|检车|看看|查看"
EXT_LANDMARKS={"EXT-A":r"路锥|锥桶|雪糕筒","EXT-B":r"红色?箱|红色?消防箱","EXT-C":r"白色?门"}

# Only an asset's location predicate can qualify 原地. A separate 原地检查
# or 只读 remains a restriction on the robot, even in the same sentence.
ASSET_LOCATION=re.compile(
    r"(?P<asset>灭火器[ABCabc]?|小车|机器人|[三3][个具处]灭火)"
    r"(?P<state>(?:现在|目前)?(?=是不是|是否|都|还|仍|依然|在不)"
    r"(?:是不是|是否)?(?:都|还|仍然?|依然){0,2}(?:在不)?在)"
    r"原地(?=$|[，,。！!、；;]|并|然后|以及)")


def inspection_text(command):
    """Keep the original turn for reporting and normalize only inventory questions."""
    text="".join(command.split())
    def location(match):
        asset=match["asset"]
        if asset.endswith("灭火"):
            asset+="器"
        return asset+match["state"]+"原来的位置"
    return ASSET_LOCATION.sub(location,text)


def room_task(command):
    text=re.sub(r"\s+|机器人","",command)
    if "会议室" not in text:
        return "both"
    people=bool(re.search("人|空着|空闲|占用",text))
    light=bool(re.search("灯|照明|亮度",text))
    return "both" if people==light else "people" if people else "light"


def requested(command):
    """Check a single site inspection grant independently of the generated command."""
    text=inspection_text(command)
    if (not re.search(INSPECT_VERB,text)
            or re.search("不要|无需|别|不许|不能|能不能|可以吗|是否能|能否|不动|不移动|不用|暂不|不走|"
                         "不(?:巡检|检查|清点|巡查|盘点|核查|查看|看)|勿|演示|只说|预演|暂停|取消|停止|禁止|不准|"
                         "假如|如果|怎么|为什么|上次|之前|刚才|回放|历史|模拟|假设|讲解|示例|"
                         "跟随|跟踪|跟着|追踪|指令|命令|[?？]|吗",text)):
        raise ValueError("请单独明确发起本次实验室巡检。")
    zones=[]
    if "小车" in text: zones.append("CART")
    if "机器人" in text: zones.append("ROBOT")
    if "灭火器" in text:
        labels=re.sub(r"EXT-([A-Z])(?:-[CLR])?",r"\1",text.upper())
        selected={"EXT-"+c for c in re.findall(r"(?<![A-Z])([A-Z])(?![A-Z0-9])",labels)}
        for group in re.findall(r"灭火器([ABC]{2,3})",labels):
            selected.update("EXT-"+c for c in group)
        for n in re.findall(r"第([一二三四五六七八九\d]+)(?:处|个点|个位置|具|个)灭火器",text):
            idx="一二三".index(n)+1 if n in ("一","二","三") else int(n) if n.isdecimal() else 0
            if not 1<=idx<=len(EXT_POINTS):
                raise ValueError("灭火器点位仅有 A、B、C。")
            selected.add(EXT_POINTS[idx-1])
        if selected.difference(EXT_POINTS):
            raise ValueError("灭火器点位仅有 A、B、C。")
        landmarks={z for z,pattern in EXT_LANDMARKS.items() if re.search(pattern,text)}
        if selected and landmarks and selected!=landmarks:
            raise ValueError("灭火器编号与位置描述不一致，请核对点位。")
        selected.update(landmarks)
        if not selected and re.search("旁|附近|那[具个处]|边上|单个|一[具个处]",text):
            raise ValueError("没有确定灭火器点位，请指定路锥旁、红箱旁或白门旁。")
        zones.extend(z for z in EXT_POINTS if not selected or z in selected)
    if "会议室" in text: zones.append("MEETING")
    if re.search("(?:巡检|检查)(?:整个|全)?实验室[，,、。]|实验室巡检[，,、。]|全实验室巡检",text):
        return list(ZONE_NAMES)
    if zones: return zones
    if "实验室" in text:return list(ZONE_NAMES)
    raise ValueError("本轮未指定实验室或可核对的巡检区域。")


def dataset_id(data):
    from as2_agent.agent.memory import fingerprint
    return fingerprint(data)


def authorize(data,folder,station,*,auto_cart=False,auto_station=False):
    from as2_agent.inspection.pose85 import evaluate_loc
    if station not in data["stations"]:
        raise ValueError(f"{station} 尚未示教，未启动运动。")
    zone=station.rsplit("-",1)[0]
    if not data["zones"][zone]["polygon"]:
        raise ValueError(f"{zone} 区域边界待标定，未启动运动。")
    if ((auto_station or (auto_cart and station=="CART-C"))
            and station in ATLAS_STATIONS and data.get("stage")==8):
        from as2_agent.inspection import patrol99
        patrol99.station_reference(folder,data,station)
        return "cart_auto" if station=="CART-C" else "station_auto"
    for kind in (("full","cart") if zone=="CART" else ("full",)):
        file=folder/f"validation-{kind}.json"
        if not file.is_file(): continue
        rows=json.loads(file.read_text())
        result=evaluate_loc(rows,map_revision=data["revision"])
        if result["passed"] and kind=="full" and result["scope"]=="LAB":
            return kind
        if result["passed"] and kind=="cart" and result["scope"]=="CART" and station=="CART-C":
            if any(r["station"]=="CART-C" and math.dist(r["reference_pose"][:2],
                       data["stations"][station][:2])<=.15 for r in rows):
                return kind
    raise ValueError("未通过当前底图的独立定位验收，只允许示教、只读定位和原地检查。")


def selected_map(atlas=None):
    if atlas is None:
        return sem.LAB,sem.load(sem.LAB)
    from as2_agent.inspection import patrol99
    folder=Path(atlas).resolve()
    snap,*_=patrol99.verified(folder)
    return folder,snap.data


def checked_home(base,data,expected):
    from as2_agent.inspection import patrol99
    home=patrol99.read_home(base,data)
    if not home or not expected or dataset_id(home)!=expected:
        raise ValueError("本轮固定返回点缺失或已变更，取消返程。")
    return home


def prepare_child(a):
    """Validate again in the process that owns the drive connection."""
    if a.station_mode in ("survey","track"):
        token=os.environ.get("AS2_SURVEY_ID","")
        tmp=Path(os.environ["AS2_LAB_SCRATCH"]).resolve()
        if (a.live or token!=a.mission_id or not re.fullmatch("[0-9a-f]{32}",token)
                or tmp.parent!=Path("/dev/shm") or not tmp.name.startswith("as2-lab-")):
            raise ValueError("建图和连续定位须通过 --lab 只读启动。")
        a.lab_scratch=tmp
        return
    base,data=selected_map(os.environ.get("AS2_PATROL_ATLAS"))
    if os.environ.get("AS2_LAB_SNAPSHOT")!=dataset_id(data):
        raise ValueError("请通过 --lab 或 Agent 启动，底图或语义标注已变化。")
    station=a.command
    if a.live:
        if a.station_mode!="visit":raise ValueError("示教与定位只允许只读运行。")
        grant=visit_scope(os.environ,a.mission_id,station) if os.environ.get("AS2_PATROL_ATLAS") else None
        if station=="HOME":
            if grant!="return_home":
                raise ValueError("本轮未请求返程。")
            home=checked_home(base,data,os.environ.get("AS2_HOME_SNAPSHOT"))
            a.lab_scope="return_home"
            a.home_pose=home["pose"]
        else:
            a.lab_scope=authorize(data,base,station,auto_station=grant is not None)
        if grant is not None:
            if a.lab_scope!=grant:
                raise ValueError("巡检站位与本轮授权不一致。")
            a.cart_atlas=base
            a.station_goal=station
            print("巡检底图",base.name,data["revision"][:12],"当前任务叠加实时雷达占用，底图只读。",flush=True)
            # Only after verifying the live child, station and atlas snapshot.
            a.allow_reverse=a.rear_trail=a.allow_sidestep=True
            print("固定点导航可自动绕行、侧移或分段退让。后方无雷达，请监护后方和两侧，随时接管。",flush=True)
        if a.lab_scope=="cart":
            rows=json.loads((base/"validation-cart.json").read_text())
            a.lab_starts=[r["reference_pose"] for r in rows if r["station"]=="START"]
    if a.station_mode=="visit" and station not in data["stations"] and getattr(a,"lab_scope",None)!="return_home":
        raise ValueError("未标定观察点。")
    a.lab_data=data
    a.lab_scratch=Path(os.environ["AS2_LAB_SCRATCH"]).resolve()
    if a.lab_scratch.parent!=Path("/dev/shm") or not a.lab_scratch.name.startswith("as2-lab-"):
        raise ValueError("巡检临时目录无效。")
    snapshot=a.lab_scratch/"as2_shared"/"lab"
    snapshot.mkdir(parents=True)
    shutil.copyfile(base/"current.npz",snapshot/"current.npz")
    (snapshot/"semantic.json").write_text(json.dumps(data,allow_nan=False))
    if sem.load(snapshot)["revision"]!=data["revision"]:
        raise ValueError("底图在启动期间改变，请重新定位。")


def make_station(cfg,a):
    from as2_agent.inspection.station85 import Station
    if a.station_mode=="track":
        from as2_agent.localization import tracking96
        station=Station(cfg,"TRACK","track",None,None)
        folder=Path(os.environ["AS2_TRACK_FOLDER"])
        archive=folder/("track_"+a.mission_id)
        archive.mkdir(mode=0o700)
        print("定位失配原图、点云及诊断仅保存到本机",archive,flush=True)
        station.tracker=tracking96.Online(folder,os.environ.get("AS2_TRACK_ZONE") or None,
                                         station.pool,archive=archive)
        return station
    if a.station_mode=="survey":
        from as2_agent.localization.map86 import HOME,Survey
        station=Station(cfg,"SURVEY","survey",None,None)
        station.survey=Survey(HOME/f"survey_{a.mission_id}",station.pool,live_map=True)
        return station
    data=a.lab_data
    goal=a.home_pose if a.command=="HOME" else data["stations"].get(a.command)
    multi=None
    if a.station_mode=="teach-turn":
        from as2_agent.localization.multiview85 import MultiView
        multi=MultiView(a.lab_scratch/"as2_shared"/"lab"/"current.npz",data["revision"])
    ref=None
    def route(start,finish,*,avoid=(),excluded=()):
        return sem.plan(a.lab_scratch/"as2_shared"/"lab",start,finish,expected_revision=data["revision"],
                        rolling=ref is not None,avoid=avoid,excluded=excluded,
                        start_grid=ref[2:4] if ref is not None else None)
    station=Station(cfg,a.command,a.station_mode,goal,route,data["revision"],a.lab_scratch,
                    starts=getattr(a,"lab_starts",None),multi=multi)
    if getattr(a,"lab_scope",None) in ("cart_auto","station_auto","return_home"):
        from as2_agent.inspection.cart99 import CartFix
        from as2_agent.inspection.patrol99 import station_reference,visit_reference
        expected={"return_home":"HOME","cart_auto":"CART-C"}.get(a.lab_scope,getattr(a,"station_goal",None))
        if (not a.live or a.command!=expected or a.station_mode!="visit"
                or (a.lab_scope=="station_auto" and expected not in ATLAS_STATIONS-{"CART-C"})):
            raise ValueError("自动定位和当前巡检任务不一致。")
        ref=visit_reference(a.cart_atlas,data)[0] if expected=="HOME" else station_reference(a.cart_atlas,data,expected)
        if data.get("stage")==8:
            # Read once before capture. Only the reviewed structural layer
            # identifies walls. Furniture and other occupancy stay distinct.
            snap=sem._Snapshot(a.cart_atlas,data["revision"])
            door=data["zones"]["MEETING"]["door"] if expected=="MEETING-C" else None
            station.wall_map=sem.WallMap(snap.walls,snap.lo,fine=ref[2],origin=ref[3],
                                        floor=snap.floor,door=door)
            from types import SimpleNamespace
            station.rear_atlas85=SimpleNamespace(distance=snap.navigation_floor(expected=="MEETING-C"),
                                                 lo=snap.lo,fine_grid=ref[2:4])
            previous=a.lab_scratch/"previous_floor.json"
            if previous.is_file():
                station.previous_floor85=json.loads(previous.read_text())
            from as2_agent.inspection.atlas_ui85 import PatrolLayer
            station.display_atlas=PatrolLayer(snap,goal)
            if (a.lab_scratch/"recovery.enabled").is_file():
                from as2_agent.inspection.recovery_advice85 import RecoveryAdvice
                station.advice=RecoveryAdvice(a.lab_scratch,expected,station.display_atlas)
        from as2_agent.localization.map86 import HOME
        fix=CartFix(station.pool,ref,archive=HOME/"start99")
        print("采集前加载巡检定位参考图。",flush=True)
        fix.prepare()
        if data.get("stage")==8:
            from as2_agent.inspection.route_review85 import prepare_structure
            prepare_structure(fix)
        station.start_point_visit(fix,data["zones"]["MEETING"]["polygon"],max_forward=a.max_forward)
        if expected=="MEETING-C" and data.get("stage")==8:
            from as2_agent.inspection.patrol99 import meeting_visit
            station.meeting=meeting_visit(a.cart_atlas,ref)
            if station.meeting:
                print("会议室巡检。核对门口和玻璃门，通行条件满足后将入室检查两个座位区。",flush=True)
    return station


# One-shot handoff within the running agent. Never load evidence from a report.
_last_floor85=None


def _review_export(folder,recording):
    try:
        from as2_agent.app.media66 import export
        print("已停稳，正在导出本次巡检视频和动图。",flush=True)
        export(folder,recording["interval_s"],recorded=not recording.get("error"))
    except Exception as exc:
        print("媒体导出失败，可用 --export-media 重试",str(exc)[:200],flush=True)


def station_session(data,station,operation,interface,domain,live=False,*,atlas=None,auto_station=False,home_id=None,media=None,
                    recovery_model=None):
    global _last_floor85
    if not sys.stdin.isatty():
        raise ValueError("设备任务需要本机交互终端。")
    scope=None
    goal=None
    if live:
        if operation!="visit":raise ValueError("此操作只允许只读。")
        if station=="HOME" and atlas is not None:
            goal=checked_home(atlas,data,home_id)["pose"]
            scope="return_home"
        else:
            scope=authorize(data,atlas or sem.LAB,station,auto_station=auto_station and atlas is not None)
    token=uuid.uuid4().hex
    flags=["--live","--auto-follow","--auto-low"] if live else ["--preview"]
    cmd=["bash","follow.sh",*flags,"--mission","station","--mission-id",token,
         "--station-mode",operation,"--map-name","lab","--command",station,
         "--interface",interface,"--domain",str(domain),"--auto-search","--search-step",
         "--leg-filter","--corner-review","--width","720","--imgsz","640"]
    folder=ROOT/"runs"/("AS2_R6_63_mission_"+token)
    with tempfile.TemporaryDirectory(prefix="as2-lab-",dir="/dev/shm") as tmp:
        previous,_last_floor85=_last_floor85,None
        key=(atlas.resolve(),interface,domain,data["revision"]) if live and atlas is not None and scope else None
        if key and previous and previous[0]==key:
            (Path(tmp)/"previous_floor.json").write_bytes(previous[1])
        env=dict(os.environ,AS2_LAB_SNAPSHOT=dataset_id(data),AS2_LAB_SCRATCH=tmp)
        env.pop("AS2_REVIEW_EXPORT85",None)
        if key and media is not None:
            env["AS2_REVIEW_EXPORT85"]=token
        env.pop("AS2_PATROL_ATLAS",None)
        env.pop("AS2_CART_VISIT",None)
        env.pop("AS2_STATION_VISIT",None)
        env.pop("AS2_STATION_GOAL",None)
        env.pop("AS2_HOME_VISIT",None)
        env.pop("AS2_HOME_SNAPSHOT",None)
        if scope=="return_home":
            env.update(AS2_HOME_VISIT=token,AS2_HOME_SNAPSHOT=home_id)
            print("正在定位，返程将自动起步，S 或空格停止，Q 退出。",flush=True)
        if scope in ("cart_auto","station_auto"):
            if scope=="cart_auto":
                env["AS2_CART_VISIT"]=token
            else:
                env.update(AS2_STATION_VISIT=token,AS2_STATION_GOAL=station)
            print(f"前往 {station}。请让笨笨保持静止。自动定位成功且路线可通行后将起步，S 或空格停止，Q 退出。",flush=True)
        if atlas is not None:
            env["AS2_PATROL_ATLAS"]=str(atlas.resolve())
        from as2_agent.inspection.recovery_advice85 import serving
        from as2_agent.agent.memory import record_visit, station_history
        history = station_history(atlas, station) if key else []
        from as2_agent.agent.recovery_skill import station_document
        document = station_document(data,station,goal) if key and recovery_model is not None else None
        with serving(Path(tmp),recovery_model if key else None,history=history,document=document):
            code=subprocess.run(cmd,cwd=ROOT,env=env).returncode
        if code:
            from as2_agent.agent.runner import mission_error
            raise RuntimeError(mission_error(folder,live))
        summary=json.loads((folder/"report/summary.json").read_text())
        result=summary["mission78"]
        if (result["operation"]!=operation or result["station"]!=station
                or result["revision"]!=data["revision"] or summary["preview"]!= (not live)):
            raise RuntimeError("任务记录与本次请求不一致。")
        result["run_id"]=token
        if key:
            record_visit(summary,data,goal)
        recording=summary.get("recording66") or {}
        if media is not None and recording.get("review_export85"):
            media.submit(_review_export,folder,recording)
        if result.get("multi_view85"):
            multi=result["multi_view85"]
            print("联合定位",multi["reason"],"保留方向数",multi["count"],
                  "各方向吻合比例",multi.get("ratios",[]))
        if operation!="visit" and result["outcome"]!="LOCATED":
            checks=(summary.get("site47") or {}).get("checks60",[])
            if checks:
                peak=max(c.get("features",0) for c in checks)
                print("底图匹配",checks[-1].get("result"),"最多稳定特征",peak,"检查次数",len(checks))
                if peak<36 and operation!="teach-turn":
                    print("当前朝向特征不足。示教可用 --manual-turn 保留初始视角并人工转向。")
        frames=[]
        if result["outcome"] in ("OBSERVED","EXTERIOR_ONLY"):
            for f in sorted(Path(tmp).glob("*.npz")):
                with np.load(f,allow_pickle=False) as sample:
                    im=cv2.imdecode(sample["jpeg"],cv2.IMREAD_COLOR)
                    if im is None:raise ValueError("站点图像解码失败。")
                    site=str(sample["view"].item()) if "view" in sample else station
                    frames.append(dict(image=im,jpeg=sample["jpeg"].tobytes(),station=site,pose=sample["pose"].tolist(),
                                       sensor_time=int(sample["stamp_ns"]),
                                       points=sample["points"],captured_at=str(sample["captured_at"].item())))
        saved=Path(tmp)/"stopped_floor.json"
        if (key and result["outcome"]=="OBSERVED" and frames and not result.get("sample_error")
                and saved.is_file()):
            _last_floor85=(key,saved.read_bytes())
        return frames,result


def room_label(item):
    labels=["门 "+item.get("door","UNKNOWN")]
    if "people" in item:
        labels.append("人员 "+item["people"])
    if "light" in item:
        method={"GLASS_CALIBRATED":"（关门对照估计）","AMBIENT_ESTIMATE":"（亮度估计）",
                "AMBIENT_CALIBRATED":"（亮度对照估计）"}.get(item.get("light_source"),"")
        labels.append("照明 "+item["light"]+method)
    return "  ".join(labels)


def run_round(folder,zones,revision,acquire,judge,*,room_check="both"):
    from as2_agent.inspection.report85 import Journal
    journal=Journal(folder,zones,revision,room_check=room_check)
    return _run_round(journal,acquire,judge)


def station_reason(info):
    outcome=info.get("outcome","")
    fix=info.get("cart99") or {}
    recovery=(info.get("recovery85") or [{}])[-1]
    if outcome in ("INCOMPLETE","LOCALIZATION_LOST") and recovery.get("status") in ("WAITING","EXPIRED"):
        cause={"ODOMETRY_GAP":"里程计或运控反馈不连续","POSE_JUMP":"位置跳变",
               "MAP_RESET":"局部地图重置"}.get(recovery["cause"],"定位中断")
        detail=recovery.get("reset") or recovery.get("odometry85",{}).get("reason")
        if detail:
            cause+=f"（{detail}）"
        progress="30 秒内未能重新定位" if recovery["status"]=="EXPIRED" else "已暂停并保留目标，等待重新定位"
        return f"巡检途中{cause}，{progress}"
    if outcome=="START_BLOCKED":
        return "起点已定位，未找到能脱离障碍并接上全局路线的方向"
    if outcome=="LOCALIZATION_LOST" and fix.get("reason")=="ODOMETRY_GAP":
        link=(fix.get("odometry85") or {}).get("last") or {}
        if link.get("reason"):
            detail={"MISSING_ENDPOINT":"缺少间隔两端的运控记录",
                    "BAD_FEEDBACK":"运控状态异常",
                    "FEEDBACK_CHAIN":"反馈时间、角速度或端点位姿不一致",
                    "STEP_JUMP":"相邻位置跳变","STATE_CLOCK":"反馈时钟异常",
                    "BAD_VELOCITY":"速度记录无效","VELOCITY_CONFLICT":"速度与位移不符",
                    "INVALID_ODOMETRY":"里程计或扫描时间无效",
                    "INVALID_SCAN_OR_TWIST":"扫描时间或运控速度无效"}
            gaps=[f"{label} {link[key]:.1f} ms" for label,key in
                  (("扫描间隔","scan_ms"),("两端反馈间隔","feedback_ms")) if key in link]
            return "，".join(["起点已定位，途中里程计复核未通过",
                              detail.get(link["reason"],link["reason"]),*gaps])
        return "起点已定位，途中里程计或运控反馈不连续，无法继续推算位置"
    if outcome=="LOCALIZATION_LOST" and fix.get("recovery_expired"):
        return "途中定位中断，停稳复核 30 秒仍未恢复"
    if outcome!="LOCALIZATION_LOST" or fix.get("fixes")!=0:
        return outcome
    reviews=fix.get("reviews",[])
    shifts=sum(r.get("laser",[]).count("AMBIGUOUS_SHIFT")>=2 for r in reviews)
    if not reviews:
        return "起点定位未完成一轮复核，请检查处理耗时和停稳状态"
    searches=[r for r in reviews if r.get("start99")]
    if searches:
        last=searches[-1]
        status=last["start99"]["reason"]
        label={"BLOCKED_START":"候选位置的机身占地未通过检查",
               "INSIDE_ROOM":"候选位置在会议室内",
               "OUTSIDE_MAP":"候选位置落在地图外",
               "COMMON_AMBIGUOUS_SHIFT":"三帧共同位置仍有平移歧义",
               "COMMON_WEAK_STRUCTURE":"三帧共同位置的三维结构支持不足",
               "DUPLICATE_SCAN":"点云重复","SPARSE_OR_FLOOR":"点云或地面支持不足",
               "NO_SEEDS":"未找到有效候选","NO_SUPPORT":"三维结构重合不足",
               "AMBIGUOUS_POSE":"多个地点仍然相似","AMBIGUOUS_SHIFT":"仍有平移歧义",
               "POSE_CONFLICT":"新旧候选位置冲突","SPLIT_POSE":"三帧位置不一致",
               "HEIGHT_CONFLICT":"原始点云与参考图的三维结构不符"}.get(status,status)
        if status=="AMBIGUOUS_POSE":
            images=last["start99"].get("vision",{}).get("images",0)
            label+=f"，{images} 张图像的视觉证据不足以区分这些地点"
        if status=="VERIFIED":
            if last.get("fresh_check",{}).get("blocked"):
                label="最新位置超出巡检区域"
            elif last.get("fresh_icp") is False:
                label="最新点云未通过复核"
            else:
                label="候选与其他定位证据不一致"
        return f"起点定位未通过，全图分层搜索 {len(searches)} 轮，最近一次{label}"
    heights=sum(r.get("laser",[]).count("HEIGHT_CONFLICT")>=2 for r in reviews)
    if heights>shifts:
        summary=f"起点定位未通过，{len(reviews)} 轮中有 {heights} 轮至少两帧未通过三维高度复核"
        failures=[(h.get("near") or h).get("height_reason")
                  for r in reviews for h in r.get("height99",[]) if h]
        labels={"TOTAL_SUPPORT":"整体重合不足","SPARSE_BANDS":"可用高度层不足",
                "BAND_SUPPORT":"分层重合不足"}
        counts=[f"{label} {failures.count(key)} 帧" for key,label in labels.items() if key in failures]
        return summary+("。"+"，".join(counts) if counts else "")
    if shifts:
        summary=f"起点定位未通过，{len(reviews)} 轮中有 {shifts} 轮出现雷达平移歧义"
        last=reviews[-1]
        if last.get("fresh_check",{}).get("blocked"):
            return summary+"。最后一次已匹配，机身所在区域未通过通行检查"
        if last.get("fresh_icp") is False:
            return summary+"。最后一次已取得候选，最新点云未能复核"
        if last.get("axis99"):
            direction=last["axis99"]["axis_deg"]
            if last.get("result")=="POSE_CONFLICT":
                return summary+f"。沿地图 {direction:.1f}° 方向约束弱，定位来源冲突"
            count=sum(c["ok"] for c in last.get("axis_checks",()))
            return summary+f"。沿地图 {direction:.1f}° 方向约束弱，横向结构复核通过 {count} 帧，未确认位置"
        return summary
    return f"起点定位未通过，共复核 {len(reviews)} 轮"


def _run_round(journal,acquire,judge,*,go_home=None):
    from as2_agent.agent.harness import progress
    status="COMPLETE"
    visited=False
    inside=False
    exit_reason="笨笨仍在会议室内。尚未复核出门路线，不能从室内启动下一段室外导航。"
    try:
        for zone in journal.zones:
            if zone in journal.completed:continue
            if inside:
                journal.record(zone,dict(status="UNREACHED",reason=exit_reason))
                print(exit_reason,flush=True)
                status="PARTIAL"
                break
            progress(zone)
            frames,meta=acquire(zone)
            visited=True
            # CartFix explicitly rejects an indoor start. Never use the old
            # exterior pose to launch a second leg from behind the door.
            if zone=="MEETING" and meta.get("visits"):
                room=meta["visits"][-1].get("room85") or {}
                inside=room.get("state")=="OPEN" and room.get("view") in ("MEETING-L","MEETING-R")
            outcome=meta.get("outcome")
            if not frames or outcome in HALT:
                stops=meta.get("visits") or []
                reason=station_reason(stops[-1]) if stops and outcome=="LOCALIZATION_LOST" else outcome
                journal.record(zone,dict(count=None,status="UNREACHED",reason=reason or "未取得现场观测",visit=meta))
                status="PARTIAL"
                if outcome in HALT:
                    if outcome=="CANCELLED":status="CANCELLED"
                    break
                continue
            result=judge(zone,frames)
            if result.get("status")=="UNREACHED":
                status="PARTIAL"
            result["visit"]=meta
            evidence=[{k:v for k,v in f.items() if k in ("station","pose","image","captured_at","sensor_time")}
                      for f in frames]
            journal.record(zone,result,**evidence[0],evidence=evidence[1:])
            if zone=="MEETING":
                label=room_label(result)
                levels=[s["brightness"]["median"] for s in result.get("room_samples",[]) if s.get("brightness")]
                if levels:
                    label+=f"  取样区亮度 {levels} / 255"
                print(ZONE_NAMES[zone],result["status"],label,result.get("reason",""),flush=True)
            else:
                print(ZONE_NAMES[zone],inventory_text(zone,result),flush=True)
        if go_home and visited and status=="COMPLETE" and journal.completed==set(journal.zones):
            progress("HOME")
            try:
                result=dict(outcome="EXIT_UNVERIFIED",error=exit_reason) if inside else go_home()
            except KeyboardInterrupt:
                result=dict(outcome="CANCELLED")
            except (OSError,RuntimeError,ValueError,KeyError) as exc:
                result=dict(outcome="SESSION_ERROR",error=str(exc))
            journal.record_return(result)
            if result["outcome"]=="RETURNED":
                print("笨笨已进入返回区并停稳。",flush=True)
            else:
                print("返程未完成",result["outcome"],result.get("error",""),flush=True)
                status="CANCELLED" if result["outcome"]=="CANCELLED" else "PARTIAL"
        elif not visited and journal.last_finish:
            status=journal.last_finish["status"]
    except KeyboardInterrupt:
        status="CANCELLED"
    except Exception:
        journal.finish("PARTIAL")
        print("中断记录",journal.folder/"index.html",flush=True)
        raise
    return journal.finish(status)


def room_binding(data):
    pose=data["stations"].get("MEETING-C")
    if pose and data.get("revision"):
        return dict(revision=data["revision"],pose=pose)


def save_profile(file,config):
    with tempfile.NamedTemporaryFile("w",dir=file.parent,delete=False) as f:
        json.dump(config,f,allow_nan=False,indent=2)
    Path(f.name).replace(file)


def save_teaching(data,station,info):
    if dataset_id(sem.load(sem.LAB))!=dataset_id(data):
        raise ValueError("示教期间底图或标注已更新，未写入观察点。")
    # Use the planner's actual endpoint predicate without assuming a start location.
    try:
        sem.plan(sem.LAB,info["pose"],info["pose"],expected_revision=data["revision"])
    except ValueError as exc:
        raise ValueError(f"{station} 暂不能作为规划终点，未写入。{exc}。请核对底图和观察位置。") from exc
    updated=sem.teach(sem.LAB,station,info["pose"],expected_revision=data["revision"])
    print("已记录",station,updated["stations"][station])
    if station=="MEETING-C":
        from as2_agent.inspection.room85 import lighting_view
        config=room_config()
        ref=config.get(station,{})
        if "door_edges" in ref and lighting_view(info.get("teach_view"),ref)!="UNKNOWN":
            config["binding"]=room_binding(updated)
            config["snapshot"]=dataset_id(updated)
            save_profile(sem.LAB/"ambient85.json",config)
            print("会议室取景匹配，已绑定开关灯标定。")
        elif ref:
            print("本次取景未核实照明标定，请在示教机位重新标定。")
    page=REPORTS/"stations.html"
    sem.render(sem.LAB,page)
    print("观察点和朝向",page)


def room_config(data=None):
    sources=["ambient85.json","lighting.json"] if data else ["ambient85.json"]
    for source in sources:
        calibration=sem.LAB/source
        if not calibration.is_file():continue
        config=json.loads(calibration.read_text())
        if data and config.get("snapshot")!=dataset_id(data):
            binding=config.get("binding")
            if source!="ambient85.json" or not binding or binding!=room_binding(data):
                continue
        return config
    return {}


def decide(zone,frames,model,detector,data=None,view_cache=None,*,room_check="both",entered=False):
    from as2_agent.inspection.inspect85 import analyze
    required=()
    available=set()
    if zone=="MEETING" and data:
        required=("MEETING-L","MEETING-R")
        # An uncalibrated or exterior side view cannot clear an interior sector.
        available={k for k in required if k in data["stations"] and sem.in_room(data,data["stations"][k])}
    if zone=="MEETING":
        config=room_config(data)
        for f in frames:
            if f.get("station") in config:
                f["lighting"]=config[f["station"]]
    return analyze(zone,frames,model=model,detector=detector,visual_only=True,view_cache=view_cache,
                   required_room_views=required,indoor_views=available,room_check=room_check,
                   verified_entry=entered)


def new_folder(prefix=""):
    return REPORTS/(prefix+datetime.now(TZ).strftime("%Y%m%d_%H%M%S_")+uuid.uuid4().hex[:8])


def _store_originals(folder,frames):
    """Store selected keyframes before inference, outside the shareable journal."""
    from as2_agent.inspection.report85 import _atomic
    directory=folder.parent/"originals"/folder.name
    for frame in frames:
        station=frame.get("station")
        if station not in sem.STATIONS or frame.get("image") is None:
            continue
        directory.mkdir(parents=True,exist_ok=True,mode=0o700)
        payload=frame.get("jpeg")
        suffix=".jpg"
        if payload is None:
            suffix=".png"
            payload=cv2.imencode(suffix,frame["image"])[1].tobytes()
        stamp=int(frame.get("sensor_time") or 0)
        _atomic(directory/f"{station}_{stamp}_{uuid.uuid4().hex[:8]}{suffix}",payload)
    if directory.exists():
        print("本机相机原图",directory,flush=True)


def station_arrival(batch,info,goal,station,*,door=None,source_pose=None,data=None):
    """Only the stopped, registered visit burst may supply the front-page image."""
    from as2_agent.inspection.pose85 import arrival_radius,blocked_view,heading_limit,station_error
    room=info.get("room85")
    if room and room.get("anchor"):
        from as2_agent.inspection.meeting85 import arrival
        return arrival(batch,info,data) if station=="MEETING-C" and data else None
    if (station not in ATLAS_STATIONS or info.get("station",station)!=station
            or info["outcome"]!="OBSERVED" or info.get("samples")!=3 or len(batch)!=3):
        return None
    entry=info.get("cart_entry_m" if station=="CART-C" else "station_entry_m")
    radius=arrival_radius(station,entry,atlas=True)
    stopped_view=(info.get("blocked_view85") is True and info.get("station")==station
                  and radius>arrival_radius(station,atlas=True))
    view=None
    if info.get("door85") is not None:
        from as2_agent.inspection.doorway85 import DoorView
        if station!="MEETING-C" or not door:
            return None
        view=DoorView(door,goal,source_pose=source_pose)
        if not view.restore(info["door85"]):
            return None
    ranked=[]
    last=0
    for frame in batch:
        pose=frame.get("pose")
        stamp=frame.get("sensor_time")
        if (frame.get("station")!=station or not frame.get("captured_at") or not frame.get("jpeg")
                or not isinstance(stamp,int) or stamp<=last or pose is None or len(pose)!=3
                or not all(map(math.isfinite,pose))):
            return None
        last=stamp
        target=goal if view is None else [*view.target[:2],view.heading(pose)]
        errors=station_error(pose,target)
        if errors[0]>radius or (abs(errors[1])>heading_limit(station)
                and not (stopped_view and blocked_view(station,errors[1]))):
            return None
        # station_session decoded these exact JPEG bytes. Rank the centre of
        # the view so sharp edges of the robot housing do not dominate.
        image=frame["image"]
        h,w=image.shape[:2]
        grey=cv2.cvtColor(image[h//6:5*h//6,w//5:4*w//5],cv2.COLOR_BGR2GRAY)
        ranked.append((cv2.Laplacian(grey,cv2.CV_32F).var(),frame,errors))
    _,selected,errors=max(ranked,key=lambda item:item[0])
    return selected,errors


def cart_arrival(batch,info,goal):
    return station_arrival(batch,info,goal,"CART-C")


def navigate_station(data,station,video,model,*,live,atlas=None,auto_station=False,home_id=None,media=None):
    """Release the camera and model before handing the station to the drive process."""
    video.close()
    video.model=None
    model.unload()
    options={}
    if live and atlas is not None:
        options["recovery_model"]=model
    if atlas is not None:options["atlas"]=atlas
    if auto_station:options["auto_station"]=True
    if media is not None:options["media"]=media
    if home_id:options["home_id"]=home_id
    return station_session(data,station,"visit",video.interface,video.domain,live=live,**options)


def return_home(data,home,video,model,atlas):
    from as2_agent.inspection.pose85 import HOME_RADIUS_M,arrival_radius
    if not home or atlas is None:
        raise ValueError("当前巡检图未设置固定返回点，未起步。")
    _,info=navigate_station(data,"HOME",video,model,live=True,atlas=atlas,home_id=dataset_id(home))
    return dict(info,goal=home["pose"],entry_radius_m=HOME_RADIUS_M,
                radius_m=arrival_radius("HOME",info.get("home_entry_m")))


def inspection(zones,model,video,*,move=False,manual=False,resume=None,preview=True,save_originals=None,atlas=None,
               room_check="both",require_home=False):
    """Run visual inspection on the samples collected after station navigation."""
    if not video.capture: raise ValueError("实验室巡检需要实机传感器，离线数据请用 replay。")
    multi_point=manual and len(zones)>1
    if manual and (move or (multi_point and (not preview or not set(zones)<=set(EXT_POINTS)))):
        raise ValueError("原地多点检查仅支持在取景窗逐处确认灭火器。")
    base,data=(None,None) if manual else selected_map(atlas)
    folder=resume or new_folder("here_" if manual else "visit_" if move else "preview_")
    photo_zones=[z for z in zones if move and save_originals is not False and z!="MEETING"
                 and (z=="CART" or atlas is not None)]
    if save_originals is None:
        save_originals=manual and preview
    if save_originals:
        print("巡检采样原图将单独保存在本机。",flush=True)
    if photo_zones:
        print("到站停稳后拍照。每个设备点保留一张实拍原图，可在本机明细查看。",flush=True)
    mode="人工指定区域，原地只读，未核验站位" if manual else "定点巡检" if move else "只读预演"
    home=None
    if require_home and move and not manual and atlas is not None:
        from as2_agent.inspection.patrol99 import read_home
        from as2_agent.inspection.pose85 import HOME_RADIUS_M,HOME_FACE_RADIUS_M,HOME_HEADING_RAD
        home=read_home(base,data)
        if home:
            print(f"按本轮指令，最后一处巡检完成后返程。进入 {HOME_RADIUS_M*100:g} 厘米范围后朝向标注箭头，"
                  f"允许在 {HOME_FACE_RADIUS_M*100:g} 厘米内停稳，朝向误差不超过 {math.degrees(HOME_HEADING_RAD):g}°。",flush=True)
    if require_home and not home:
        raise ValueError("未找到本轮要求的固定返回点，未启动巡检。")
    def go_home():
        return return_home(data,home,video,model,base)
    from as2_agent.inspection.report85 import Journal
    revision=(data["revision"]+" / "+dataset_id(data) if data and data["revision"] else "无定位")+" / "+mode
    journal=Journal(folder,zones,revision,room_check=room_check,photo_zones=photo_zones,
                    daily_dir=folder.parent/"daily" if move or manual else None)
    cache={}
    def acquire(zone):
        # Join the stopped export before leaving this zone, including on
        # cancellation or a failed visual review. Never compete with motion.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as media:
            return collect(zone,media)
    def collect(zone,media):
        if manual:
            from link43 import xyz
            if multi_point:
                print(f"第 {zones.index(zone)+1}/{len(zones)} 处 · {ZONE_NAMES[zone]}。"
                      "请人工移到本点并停稳，每处只拍一次。对准瓶身后在取景窗按空格。程序不发运动指令。",flush=True)
            frames=[]
            try:
                if preview:
                    from as2_agent.inspection.finder85 import capture
                    opts={"reference":room_config().get("MEETING-C")} if zone=="MEETING" else {}
                    frames=capture(video,zone,ZONE_NAMES[zone],**opts)
                    if save_originals:_store_originals(folder,frames)
                    return frames,dict(mode=mode,manual=True,pairs=[f["pair"] for f in frames])
                for _,image,meta,raw in video.frames(3,include_jpeg=save_originals):
                    if abs(meta["pair_gap_ms"])<=50:
                        frames.append(dict(image=image,jpeg=meta.get("jpeg"),points=xyz(raw,meta["lidar_ns"]),station=zone+"-C",
                                           pose=None,captured_at=meta["received_at"],sensor_time=meta["lidar_ns"]))
            finally:video.close()
            if save_originals:_store_originals(folder,frames)
            return frames,dict(mode=mode,manual=True)
        samples=[]
        visits=[]
        view_cache={}
        for suffix in ("C","L","R"):
            station=zone+"-"+suffix
            if move and station=="CART-C" and station not in data["stations"]:
                return [],dict(outcome="缺少小车区近处观察点 CART-C")
            if zone=="MEETING" and suffix=="C" and station not in data["stations"]:
                return [],dict(outcome="请先示教门外观察点 MEETING-C")
            if station not in data["stations"]:continue
            if zone=="MEETING" and suffix!="C":
                previous=cache.get(zone,{})
                if (previous.get("door_source")!="LIDAR" or previous.get("door")!="OPEN"
                        or previous.get("status")!="UNKNOWN"
                        or not data["zones"][zone].get("door")):
                    break
            scope=None
            if move:
                try:scope=authorize(data,base,station,auto_station=atlas is not None)
                except ValueError as exc:
                    if samples:break
                    return [],dict(outcome=str(exc))
            point_visit=scope in ("cart_auto","station_auto")
            batch,info=navigate_station(data,station,video,model,live=move,
                                        auto_station=point_visit,
                                        media=media if point_visit else None,
                                        atlas=base if atlas is not None else None)
            visits.append(info)
            if info["outcome"] in HALT:return [],dict(outcome=info["outcome"],visits=visits)
            if move and (point_visit or station=="CART-C"):
                arrival=station_arrival(batch,info,data["stations"][station],station,
                                        door=data["zones"]["MEETING"]["door"] if station=="MEETING-C" else None,
                                        source_pose=data.get("station_info",{}).get(station,{}).get("source_pose"),
                                        data=data)
                if arrival is None:
                    reason=info["outcome"] if info["outcome"]!="OBSERVED" else "到站照片或位姿不完整"
                    return [],dict(outcome=reason,visits=visits)
                if zone in photo_zones:
                    frame,errors=arrival
                    journal.save_station_photo(frame,info.get("run_id"),errors)
                    print(ZONE_NAMES[zone]+"到站实拍",folder/journal.arrivals[zone]["path"],flush=True)
            samples.extend(batch)
            if not batch:continue
            if save_originals:_store_originals(folder,batch)
            room=info.get("room85") if zone=="MEETING" and move and point_visit else None
            if room:
                for frame in batch:
                    if frame["station"]=="MEETING-C":
                        frame["lidar_door"]=room["state"]
            entered=bool(room and room.get("state")=="OPEN" and len(batch)==9)
            if room and info["outcome"]=="EXTERIOR_ONLY":
                from as2_agent.inspection.meeting85 import describe
                cache[zone]={}
                describe(cache[zone],room)
                return samples,dict(mode=mode,visits=visits,outcome="EXTERIOR_ONLY")
            cache[zone]=decide(zone,samples,model,video.detect,data,view_cache,room_check=room_check,
                               **({"entered":True} if entered else {}))
            if info.get("blocked_view85") and zone!="MEETING":
                # An off-axis empty frame cannot establish that equipment
                # was removed. Preserve the original photo for human review.
                item=cache[zone]
                if item.get("count")==0:
                    item.update(status="UNKNOWN",count=None,reason="当前视角未见设备，无法确认区域空置")
                item["reason"]="转向受阻，已在观察区停稳取景。"+item.get("reason","")
            if room:
                from as2_agent.inspection.meeting85 import describe
                describe(cache[zone],room)
            if cache[zone]["status"]!="UNKNOWN" or point_visit or scope=="cart":break
        return samples,dict(mode=mode,visits=visits,outcome="OBSERVED" if samples else ("未示教观察点" if not visits else "无法到站"))
    def judge(zone,frames):
        item=cache.pop(zone) if zone in cache else decide(zone,frames,model,video.detect,data,room_check=room_check)
        return dict(item,model="Qwen3.5-4B / YOLO11s-seg")
    result=_run_round(journal,acquire,judge,go_home=go_home if home else None)
    if move and atlas is not None:
        from as2_agent.agent.memory import record_results
        record_results(result)
    if "extinguishers" in result:
        ext=result["extinguishers"]
        total="待复核" if ext["count"] is None else f'{ext["count"]}/{ext["expected"]} 具'
        print("灭火器合计",total,ext["note"],flush=True)
    for path in result.get("daily_csv",[]):
        print("每日巡检记录",path,flush=True)
    print("本机明细",folder/"index.html")
    return folder,result


def agent_inspect(agent,command,zones,*,require_home=False):
    manual=bool(re.search(r"原地|只读|(?:只|仅)(?:看|用|根据|从)(?:当前|现在|眼前)?的?(?:画面|镜头|照片)",
                          inspection_text(command)))
    if not agent.allow_photo or not (manual or agent.allow_motion!=agent.motion_preview):
        raise ValueError("原地检查需要 --allow-photo，定点预演需要 --motion-preview，实机巡检需要 --allow-motion。")
    agent.inspection_active=True
    try:
        atlas=getattr(agent,"lab_atlas",None)
        if atlas is not None and not manual and agent.allow_motion:
            base,data=selected_map(atlas)
            for key in zones:
                authorize(data,base,key+"-C",auto_station=True)
        folder,out=inspection(zones,agent.model,agent.video,move=agent.allow_motion and not manual,manual=manual,
                              room_check=room_task(command),require_home=require_home,
                              **({"atlas":atlas} if atlas else {}))
    finally:
        agent.inspection_active=False
    photos={z:os.path.relpath(folder/row["arrival_photo"]["path"],agent.out)
            for z,row in out["zones"].items() if row.get("arrival_photo")}
    return dict(status=out["status"],report=os.path.relpath(folder/"index.html",agent.out),
                daily_csv=[os.path.relpath(p,agent.out) for p in out.get("daily_csv",[])],
                return_home=(out.get("return_home") or {}).get("outcome"),
                home_visit=out.get("return_home"),
                **({"image":next(iter(photos.values())),"arrival_photos":photos} if photos else {}),
                extinguishers=out.get("extinguishers"),
                pending=out["pending"],mismatches=out["mismatches"],completed=out["completed"],
                items={z:{k:r[k] for k in ("status","count","candidate_count","count_source","raw_counts","frame_counts",
                                           "people","light","light_source","door","reason") if k in r}
                       for z,r in out["zones"].items()})


HOME_INTENT=re.compile(
    r"返程|(?:返回|回到|回去|回|去往|前往|去)[^，。！？,!?]{0,12}"
    r"(?:返回地点|返回[点区]|固定点|停靠[点区]|基地|家|HOME)|(?:返回|回去)[吧啦啊。！!]*$",re.I)


def agent_return_home(agent):
    from as2_agent.inspection import patrol99
    if not agent.allow_motion or not agent.video.capture or agent.motion_preview or getattr(agent,"lab_replay",False):
        raise ValueError("实机返程需要 --allow-motion 和实机传感器。")
    agent.inspection_active=True
    try:
        base,data=selected_map(agent.lab_atlas)
        return return_home(data,patrol99.read_home(base,data),agent.video,agent.model,base)
    finally:
        agent.inspection_active=False


def structured_task(agent, request):
    """Dispatch an already structured order through the same site and return checks."""
    from as2_agent.agent.harness import validate
    request = validate(request)
    if request["tool"] == "return_home":
        return agent_task(agent, "返回固定点", proposal={"tool": "return_home"})
    if request["tool"] != "inspect_lab":
        raise ValueError("无效巡检任务")
    names = dict(ZONE_NAMES)
    names["MEETING"] += {"people": "人员", "light": "照明", "both": "人员和照明"}[request["room_check"]]
    command = "检查" + "、".join(names[z] for z in request["zones"])
    action = dict(tool="inspect_lab", zones=request["zones"])
    if request["home"]:
        command += "，然后返回固定点"
        action["then"] = "return_home"
    return agent_task(agent, command, proposal=action, offline_start=request.get("start"))


def agent_task(agent,command,*,proposal=None,offline_start=None):
    from as2_agent.agent.runner import unique_fields
    from as2_agent.skills.follow_skill85 import validate_follow,run_follow
    text=inspection_text(command)
    site=bool(re.search(INSPECT_VERB,text)
              and re.search("实验室|小车|机器人|灭火器|会议室",text))
    follow=bool(re.search("跟随|跟着|跟上",text) and (agent.allow_motion or agent.motion_preview or agent.allow_preview))
    home=bool(HOME_INTENT.search(text))
    if not site and not follow and not home:return None
    record=dict(command=command,source="as2",source_label="笨笨 · 实验室任务",steps=[],status="stopped")
    try:
        zones=requested(command) if site else None
        if proposal is not None and site:
            if sorted(proposal["zones"]) != sorted(zones):
                raise ValueError("任务与本次指定的巡检区域不一致。")
            zones = proposal["zones"]
        if home:
            if follow or re.search("不|别|无需|勿|取消|停止|暂停|禁止|原地|只读|假如|假设|如果|怎么|如何|能否|是否|为什么|上次|回放|模拟|演示|指令|命令|[?？吗]",text):
                raise ValueError("未确认本轮返程指令，未起步。")
            if not getattr(agent,"lab_atlas",None) or getattr(agent,"lab_replay",False):
                raise ValueError("返程需要指定已标注返回点的 --lab-atlas，历史回放无法返程。")
            if not agent.allow_motion and not agent.motion_preview and not site:
                raise ValueError("请使用 --motion-preview 预演返程，或用 --allow-motion 执行返程。")
            if agent.allow_motion and (agent.motion_preview or not agent.video.capture):
                raise ValueError("返程需要实机运动模式。")
        if site:
            allowed={z:ZONE_NAMES[z] for z in zones}
            mode=("复核历史采样" if getattr(agent,"lab_replay",False) else
                  "只做路线规划" if getattr(agent,"lab_atlas",None) and not agent.allow_motion else "现场巡检")
            offered=dict(tool="inspect_lab",zones=zones)
            if home:offered["then"]="return_home"
            offered_json=json.dumps(offered,ensure_ascii=False)
            prompt=("你负责选择工具。任务模式为"+mode+"。"
                    '取消、否定、询问操作方法、条件指令或地点不符时输出 {"tool":"done"}。'
                    "巡检实验室指全部六处。路锥旁是灭火器A，红箱旁是B，白门旁是C。"
                    "核实设备是否还在原来的位置属于巡检，检查三具灭火器要覆盖三个点位。"
                    "单项或多项都可以检查。检查有没有人、灯开没开是明确的检查任务。"
                    "用户无需提供答案或画面。若用户要检查、清点、查看下列地点中的设备、人员或照明，"
                    +json.dumps(allowed,ensure_ascii=False)+"，请调用巡检工具。"
                    +("then 表示完成检查后返回已保存的固定点。" if home else "")
                    +"只输出以下 JSON "+offered_json)
        elif home:
            prompt=('用户明确要求现在回到已标注的固定返回点时，只输出 {"tool":"return_home"}。'
                    '其他目的地、要求设置返回点、多个任务、否定、条件、询问或不确定时只输出 {"tool":"done"}。')
        else:
            prompt=('只输出JSON对象。单独跟随用 {"tool":"follow_described_person","target":"目标衣着及人物描述原文"}，'
                    '保留“穿”和“的人”。仅根据用户给出的衣着配饰指定目标，不自行判断谁可疑。')
            prompt+='取消、否定、假设、询问方法、条件或不确定的请求用 {"tool":"done"}。'
        if proposal is None:
            raw=agent.model.reply([dict(role="system",content=prompt),dict(role="user",content=text if site else command)],prefix='{"tool":"')
            action=json.loads(raw,object_pairs_hook=unique_fields)
            print("本机 Qwen 已选择工具",action,flush=True)
        else:
            action = proposal
        if follow and not site:
            return run_follow(agent,command,validate_follow(command,action))
        if not site and action!={"tool":"return_home"}:
            raise ValueError("未确认返回已保存的固定点，未起步。")
        if site and action!=offered and action!={"tool":"inspect_lab","zones":zones}:
            raise ValueError("模型选择与本次指定的巡检区域不一致，未启动。")
        if getattr(agent,"lab_atlas",None) and not agent.allow_motion:
            from as2_agent.inspection import patrol99
            opts = {"home": True} if home else {}
            if offline_start and not agent.motion_preview:
                opts["start"] = offline_start
            result,answer=patrol99.offline(agent,zones or [],room_check=room_task(command),**opts)
            record["steps"].append(dict(action=action,result=result))
            record.update(status="done" if result["status"]=="COMPLETE" else "stopped",
                          answer=answer,source="as2" if agent.motion_preview else "archive",source_label=agent.video.label)
            return record
        if not site:
            result=agent_return_home(agent)
            record["steps"].append(dict(action=action,result=result))
            arrived=result["outcome"]=="RETURNED"
            record.update(status="done" if arrived else "stopped",
                          answer="笨笨已进入返回区并停稳。" if arrived else "返程未完成，原因 "+station_reason(result)+"。")
            return record
        result=agent_inspect(agent,command,zones,**({"require_home":True} if home else {}))
        ext=result.get("extinguishers")
        detail=""
        if ext:
            total="待复核" if ext["count"] is None else f'{ext["count"]}/{ext["expected"]} 具'
            detail=f'灭火器合计{total}，{ext["note"]}。'
        for zone,item in result.get("items",{}).items():
            if item.get("status")=="UNREACHED" and item.get("reason"):
                detail+=ZONE_NAMES[zone]+"未到达，"+item["reason"]+"。"
            elif zone=="MEETING":
                detail+="会议室"+room_label(item)+"。"
            elif zone in result.get("completed",[]):
                detail+=ZONE_NAMES[zone]+inventory_text(zone,item)+"。"
        if result.get("image"):
            detail+="、".join(ZONE_NAMES[z] for z in result["arrival_photos"])+"到站照片已保存。"
        if result.get("daily_csv"):
            detail+="每日巡检记录 "+"、".join(result["daily_csv"])+"。"
        if result.get("return_home"):
            detail+=("已进入返回区并停稳。" if result["return_home"]=="RETURNED"
                     else "返程未完成，原因 "+station_reason(result.get("home_visit") or dict(outcome=result["return_home"]))+"。")
        visit=result.pop("home_visit",None)
        record["steps"].append(dict(action=dict(tool="inspect_lab",zones=zones),result=result))
        if result.get("return_home"):
            record["steps"].append(dict(action=dict(tool="return_home"),
                                        result=visit or dict(outcome=result["return_home"])))
        record.update(status="done" if result["status"]=="COMPLETE" else "stopped",
                      answer=f'笨笨已检查 {len(result.get("completed",[]))}/{len(zones)} 处。'
                             f'待复核或未到达 {result.get("pending",len(zones))} 处。'
                             f'异常 {result.get("mismatches",0)} 处。{detail}巡检报告 {result["report"]}')
    except (ValueError,RuntimeError,OSError) as exc:
        record.update(answer=str(exc))
    return record


def photos(folder,files,model):
    """Image-only validation sheet. Never record pictures as a measured site visit."""
    from as2_agent.inspection.inspect85 import _review,_TARGETS
    from base64 import b64encode
    from html import escape
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    html=['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>笨笨 · 并排小车复核</title><style>
body{max-width:1100px;margin:4vw auto;padding:0 18px;background:#f1f5f4;color:#153537;font:16px/1.6 system-ui}
main{display:grid;grid-template-columns:1fr 1fr;gap:16px}
article{padding:16px;background:white;border-radius:14px}article:first-child{grid-column:1/-1}
article:first-child section{max-width:760px;margin:auto}section{position:relative}
img{display:block;width:100%;border-radius:6px}i{position:absolute;border:3px solid #00ffe0;box-sizing:border-box}
b{background:#00ffe0;color:#003c39;padding:2px 7px}h2{font-size:18px;margin:0 0 12px}
@media(max-width:660px){main{display:block}article{margin-bottom:15px}}</style>
<small>AS2　/　笨笨　·　Qwen3.5-4B　本机离线复核</small><h1>并排小车 · 多视角识别</h1>
<p>框表示可见候选。侧视可能遮挡远车。各视角不相加。照片缺少同步雷达和实验室位姿，不计入现场巡检。</p><main>''']
    rows=[]
    for path in files:
        raw=path.read_bytes()
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError(f"图片无法读取 {path}")
        h,w=image.shape[:2]
        try:
            data=_review(model,image,_TARGETS["CART"][0])
            boxes=[obj["box"] for obj in data["objects"]]
            row=dict(name=path.name,boxes=boxes,visible_candidates=len(boxes),
                     covered=data.get("covered"),occluded=data.get("occluded"))
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            boxes=[]
            row=dict(name=path.name,error=type(exc).__name__,visible_candidates=None)
        rows.append(row)
        count=str(len(boxes))+" 个候选" if "error" not in row else "解析失败，需复核"
        print(path.name,count,boxes,flush=True)
        html.append(f'<article><h2>{escape(path.name)}　·　{count}</h2><section>')
        html.append('<img alt="小车参考照片" src="data:image/jpeg;base64,'+b64encode(raw).decode()+'">')
        for i,(x,y,r,b) in enumerate(boxes,1):
            html.append(f'<i style="left:{100*x/w}%;top:{100*y/h}%;width:{100*(r-x)/w}%;height:{100*(b-y)/h}%"><b>{i}</b></i>')
        note="侧向遮挡风险，不能据此判定缺车" if row.get("covered") is False else "仅作外观复核"
        html.append('</section><small>'+note+'</small></article>')
    (folder/"result.json").write_text(json.dumps(dict(source="OFFLINE",count=None,frames=rows),ensure_ascii=False,indent=2))
    (folder/"index.html").write_text("".join(html)+"</main>")
    print(folder/"index.html")
    return rows


def save_trial(data,site,reference,info,wrong,*,folder=None):
    from as2_agent.inspection.pose85 import CART,LAB,evaluate_loc
    expected,kind=(CART,"cart") if site in CART else (LAB,"full")
    file=(folder or sem.LAB)/f"validation-{kind}.json"
    rows=json.loads(file.read_text()) if file.exists() else []
    if (len([r for r in rows if r["station"]==site])>=expected[site] or
            any(r["map_revision"]!=data["revision"] for r in rows)):
        raise ValueError("试验组已满或底图已变，请将旧验收文件另存后重新开始。")
    if info["outcome"] in ("CANCELLED","SESSION_ERROR","DRIVE_FAULT"):
        raise ValueError("试验已取消或设备异常。")
    ok=info["outcome"]=="LOCATED"
    rows.append(dict(station=site,run_id=info["run_id"],map_revision=data["revision"],measured=True,
                     success=ok,wrong_room=wrong,reference_pose=reference,
                     pose=info["pose"] if ok else None,seconds=info.get("first_fix_s") if ok else 30.))
    with tempfile.NamedTemporaryFile("w",dir=file.parent,delete=False) as f:
        json.dump(rows,f,allow_nan=False,indent=2)
    Path(f.name).replace(file)
    print(file,len(rows),"/",sum(expected.values()),evaluate_loc(rows,data["revision"]))


def main(argv):
    if argv and argv[0]=="map":return sem.main(argv[1:])
    if argv and argv[0]=="pose":
        from as2_agent.inspection.pose85 import main as pose_cli
        return pose_cli(argv[1:])
    p=argparse.ArgumentParser(description="笨笨实验室巡检。只有 run --live 可运动。",allow_abbrev=False)
    sub=p.add_subparsers(dest="op",required=True)
    home=sub.add_parser("home-map",help="在本机语义地图上标注返回点和机头朝向，不连接机器人")
    home.add_argument("--atlas",type=Path,required=True)
    home.add_argument("--port",type=int,default=8765)
    home.add_argument("--no-browser",action="store_true")
    from as2_agent.mapping import mapping99
    mapping99.register(sub)
    sub.add_parser("map",help="语义地图 init / render / import / show")
    sub.add_parser("pose",help="定位 schema / validate / replay")
    doorway=sub.add_parser("doorway",help="离线复核会议室入口和室内座位视角")
    doorway.add_argument("--folder",type=Path,help="融合图目录")
    doorway.add_argument("--room",type=Path,help="含会议室边界和座位区坐标的 JSON")
    draft=sub.add_parser("draft",help="从已有底图和标注照片生成离线巡检点草稿")
    draft.add_argument("--folder",type=Path,help="融合图目录")
    draft.add_argument("--edits",type=Path,help="导出的候选 JSON，重新校验并另存")
    status=sub.add_parser("status",help="显示地图版本、观察点和定位验收状态")
    status.add_argument("--atlas",type=Path,help="查看指定巡检图，默认使用本机选定的底图")
    sub.add_parser("audit-map",help="离线核对 lab 底图和最近两次同版本多方向示教")
    sub.add_parser("check-survey",help="离线逐帧核验候选地图").add_argument("--folder",type=Path)
    sub.add_parser("rebuild-survey",help="离线从已存关键帧重建独立副本").add_argument("source",type=Path)
    fusion=sub.add_parser("fuse-survey",help="保留主图坐标，离线融合另一张候选图的参考视角")
    fusion.add_argument("--base",type=Path,required=True)
    fusion.add_argument("--donor",type=Path,required=True)
    fusion.add_argument("--labels",type=Path,default=ROOT/"configs/lab_equipment92.json")
    for op,title in (("track","只读连续定位，停稳初始化，行进中用里程计与雷达跟踪"),("survey","只读采集独立视觉雷达候选地图"),("relocalize","只读全局重定位核验")):
        q=sub.add_parser(op,help=title,allow_abbrev=False)
        q.add_argument("--interface",default="enp129s0")
        q.add_argument("--domain",type=int,default=0)
        if op=="survey":
            q.add_argument("--resume",type=Path,help="从指定采样目录续建，可填 latest")
        if op=="track":
            q.add_argument("--zone",choices=ZONE_NAMES,help="仅限定初次定位的区域，定位中断后自动全图重定位")
            q.add_argument("--folder",type=Path,help="候选地图或融合图目录")
        if op=="relocalize":
            q.add_argument("--zone",choices=ZONE_NAMES,help="已知区域时只检索该区域标注的沿途参考")
            source=q.add_mutually_exclusive_group()
            source.add_argument("--folder",type=Path,help="候选地图目录，默认最近完成的一张")
            source.add_argument("--replay",type=Path,help="离线回放已保存的 query_ 目录，使用其父目录地图")
            q.add_argument("--against",type=Path,help="与 --replay 一起使用，在另一张图上复核同一份采样")
    library=sub.add_parser("references",help="查看沿途与巡检参考库，或只读补拍指定站位",allow_abbrev=False)
    library.add_argument("--folder",type=Path,help="融合候选地图目录")
    action=library.add_mutually_exclusive_group()
    action.add_argument("--review",choices=ZONE_NAMES,help="离线复核当前地图下的站位采集，不连接设备")
    action.add_argument("--capture",nargs="+",choices=sem.STATIONS,help="人工换位，C 正面、L 左侧、R 右侧")
    library.add_argument("--interface",default="enp129s0")
    library.add_argument("--domain",type=int,default=0)
    sub.add_parser("blank",help="创建未检查样例文档")
    lamp=sub.add_parser("lamp",help="用开关灯原图或原图目录标定室内亮度")
    lamp.add_argument("--off",type=Path,required=True)
    lamp.add_argument("--on",type=Path,required=True)
    lamp.add_argument("--closed",type=Path,help="同一站位关门后看不清室内的反光参照，限亮度标定")
    lamp.add_argument("--closed-on",type=Path,help="磨砂玻璃关门开灯参照，搭配 --closed 关门关灯参照")
    lamp.add_argument("--lamp",type=int,nargs=4)
    lamp.add_argument("--background",type=int,nargs=4)
    sub.add_parser("photos",help="离线照片复核，不计入巡检").add_argument("files",type=Path,nargs="+")
    for op,title in (("locate","只读定位"),("teach","只读示教观察点"),("trial","独立定位实测"),
                     ("here","原地检查，不移动"),("run","定点检查，默认只读预演")):
        q=sub.add_parser(op,help=title,allow_abbrev=False)
        q.add_argument("--interface",default="enp129s0")
        q.add_argument("--domain",type=int,default=0)
        if op=="teach":
            q.add_argument("station",choices=sem.STATIONS)
            q.add_argument("--replace",action="store_true")
            q.add_argument("--manual-turn",action="store_true",help="只读记录原始取景，允许操作员遥控原地转向辅助定位")
        if op=="trial":
            q.add_argument("site",choices=["START","CART-C",*ZONE_NAMES])
            q.add_argument("--reference",nargs=3,type=float,required=True,metavar=("X","Y","YAW"))
            q.add_argument("--atlas",type=Path,help="指定第八阶段巡检图，独立定位验收记录保存在该目录")
        if op in ("here","run"):
            q.add_argument("--room-check",choices=("both","people","light"),default="both",
                           help="会议室检查项，默认同时检查人员和照明")
            originals=q.add_mutually_exclusive_group()
            originals.add_argument("--save-originals",action="store_true",default=None,help="本机另存原图，手动取景默认开启")
            originals.add_argument("--no-originals",dest="save_originals",action="store_false",default=None,
                                   help="只保留脱敏预览，不保存原图")
        if op=="here":
            q.add_argument("zone",choices=[*ZONE_NAMES,"EXT-ALL"],help="EXT-ALL 人工换位，按 A、B、C 逐处取景")
            q.add_argument("--no-preview",action="store_true",help="跳过取景窗口，直接采集三帧")
        if op=="run":
            q.add_argument("--atlas",type=Path,help="使用已生成的第八阶段巡检图")
            q.add_argument("zones",nargs="+",choices=[*ZONE_NAMES,"ALL"])
            q.add_argument("--live",action="store_true")
            q.add_argument("--resume",type=Path)
    a=p.parse_args(argv)
    if a.op=="home-map":
        from as2_agent.inspection import home99
        return home99.run(a)
    if hasattr(a,"action99"): return a.action99(a)
    if a.op=="doorway":
        from as2_agent.inspection import portal98
        return portal98.run(a)
    if a.op=="draft":
        from as2_agent.mapping import draft97
        return draft97.run(a)
    if a.op=="references":
        from as2_agent.localization import references95
        return references95.run(a)
    if a.op=="fuse-survey":
        from as2_agent.mapping import fusion92
        fusion92.build(a.base,a.donor,a.labels)
        return 0
    if a.op=="relocalize" and a.against and not a.replay:
        p.error("--against 仅适用于 --replay 离线回放")
    if a.op=="rebuild-survey":
        from as2_agent.mapping import survey87
        survey87.rebuild(a.source)
        return 0
    if a.op=="check-survey":
        from as2_agent.localization import map86
        from as2_agent.localization import lidar86
        lidar86.check(map86.survey_folder(a))
        return 0
    if a.op=="audit-map":
        from as2_agent.mapping import audit86
        audit86.run()
        return 0
    if a.op=="track":
        from as2_agent.localization import tracking96
        return tracking96.run(a)
    if a.op in ("survey","relocalize"):
        from as2_agent.localization import map86
        (map86.survey if a.op=="survey" else map86.relocalize)(a)
        return 0
    if a.op=="photos":
        from as2_agent.agent.local_qwen import LocalModel
        rows=photos(new_folder("photos_"),a.files,LocalModel())
        return int(any("error" in r for r in rows))
    atlas=getattr(a,"atlas",None)
    if a.op in ("run","status"):
        atlas=patrol_atlas(ROOT,atlas)
    base,data=selected_map(atlas)
    if a.op=="lamp":
        from as2_agent.inspection.inspect85 import lamp_references
        if bool(a.lamp)!=bool(a.background):
            raise ValueError("灯区和背景框须同时提供，也可以全部省略以标定室内亮度。")
        if a.lamp:
            if a.closed or a.closed_on:raise ValueError("关门反光参照仅用于室内亮度标定")
            if "MEETING-C" not in data["stations"]:raise ValueError("请先示教 MEETING-C。")
            images=[cv2.imread(str(f)) for f in (a.off,a.on)]
            if any(im is None or im.shape!=(1080,1920,3) for im in images):
                raise ValueError("请使用 MEETING-C 的 1920×1080 实机原图。")
            ref=lamp_references(*images,a.lamp,a.background)
            file=sem.LAB/"lighting.json"
        else:
            from as2_agent.inspection.room85 import ambient_reference,reference_sample
            ref=ambient_reference(reference_sample(a.off),reference_sample(a.on),
                                  reference_sample(a.closed) if a.closed else None,
                                  reference_sample(a.closed_on) if a.closed_on else None)
            sem.LAB.mkdir(exist_ok=True,parents=True)
            file=sem.LAB/"ambient85.json"
        save_profile(file,dict(snapshot=dataset_id(data),binding=room_binding(data),**{"MEETING-C":ref}))
        print("已保存照明标定",file)
    elif a.op=="status":
        print("实验室底图",base,data["revision"])
        for key,name in ZONE_NAMES.items():
            access=("封闭房间，已标门" if data["zones"][key].get("door") else "封闭房间，待标门") if key=="MEETING" else "开放区域"
            print(name,access,"已画区" if data["zones"][key]["polygon"] else "待画区",
                  [s for s in data["stations"] if s.startswith(key+"-")])
        if atlas is not None:
            from as2_agent.inspection.patrol99 import read_home
            home=read_home(base,data)
            print("固定返回点", "已设置" if home else "未设置")
            print("巡检和返程规划使用固定底图及实时雷达确认的障碍。当前仅查看配置。")
            return 0
        from as2_agent.inspection.pose85 import evaluate_loc
        for kind in ("cart","full"):
            file=base/f"validation-{kind}.json"
            print(file.name,evaluate_loc(json.loads(file.read_text()),data["revision"]) if file.exists() else "尚无验收数据")
    elif a.op=="blank":
        from as2_agent.inspection.report85 import Journal
        folder=new_folder("blank_")
        Journal(folder,list(ZONE_NAMES),data["revision"] or "无定位").finish("EMPTY",export_pdf=True)
        print(folder/"index.html",folder/"report.pdf")
    elif a.op in ("locate","teach","trial"):
        if not data["revision"]:raise ValueError("缺少实验室底图。")
        if a.op=="teach" and a.station in data["stations"] and not a.replace:
            raise ValueError("已存在该观察点，如需重新示教请显式指定 --replace。")
        if a.op=="trial" and not all(map(math.isfinite,a.reference)):raise ValueError("实测参考值无效")
        operation="teach" if a.op=="teach" else "locate"
        if getattr(a,"manual_turn",False):
            operation="teach-turn"
            print("只读示教，不发运动指令。对准目标保持静止，等终端提示已记住初始取景。",flush=True)
        _,info=station_session(data,getattr(a,"station","CART-C"),operation,a.interface,a.domain,
                               **({"atlas":base} if atlas is not None else {}))
        print("定位",info["outcome"],info["pose"],"首次匹配秒数",info["first_fix_s"])
        if a.op=="trial":
            wrong=False
            if info["outcome"]=="LOCATED":
                answer=input("对照独立实测，地点是否正确？正确输入 1，错房间输入 0 > ").strip()
                if answer not in ("0","1"):raise ValueError("未核实地点，未登记。")
                wrong=answer=="0"
            save_trial(data,a.site,a.reference,info,wrong,folder=base)
        if info["outcome"]!="LOCATED":
            if a.op=="teach":
                print("未写入观察点。",{"LOCALIZATION_LOST":"未获得连续稳定的底图位置",
                      "POSE_CONFLICT":"联合定位与当前单独定位不一致，请核对底图和站位",
                      "POSE_JUMP":"位姿跳变或偏离初始站位","ODOM_UNCERTAIN":"里程计或采样连续性不足",
                      "MAP_RESET":"定位期间地图重置"}.get(info["outcome"],info["outcome"]))
            return 1
        if a.op=="teach":
            save_teaching(data,a.station,info)
    elif a.op in ("run","here"):
        from as2_agent.agent.vision import VideoTools
        from as2_agent.agent.local_qwen import LocalModel
        manual=a.op=="here"
        if manual:
            zones=list(EXT_POINTS) if a.zone=="EXT-ALL" else [a.zone]
        else:
            zones=list(ZONE_NAMES) if a.zones==["ALL"] else a.zones
        if "ALL" in zones or len(set(zones))!=len(zones):raise ValueError("区域不能重复。ALL 请单独指定。")
        if a.room_check!="both" and "MEETING" not in zones:raise ValueError("请同时指定 MEETING")
        resume=getattr(a,"resume",None)
        if resume and (resume.resolve().parent!=REPORTS.resolve() or not (resume/"events.jsonl").is_file()):
            raise ValueError("请指定本机 reports/inspection 下已有的巡检目录。")
        REPORTS.mkdir(parents=True,exist_ok=True)
        video=VideoTools("as2",REPORTS,.5,3,interface=a.interface,domain=a.domain)
        try:
            _,out=inspection(zones,LocalModel(),video,move=getattr(a,"live",False),manual=manual,resume=resume,
                             preview=not getattr(a,"no_preview",False),save_originals=a.save_originals,
                             atlas=atlas,room_check=a.room_check)
            return int(out["status"]!="COMPLETE" or out["pending"]>0)
        finally:
            video.close()
    return 0


if __name__=="__main__":
    try:sys.exit(main(sys.argv[1:]))
    except (ValueError,RuntimeError,OSError,KeyError) as exc:
        sys.exit(str(exc))
