"""Single-writer lab audit. Live equipment visits can keep a photo per station.

Use one folder per inspection. Reopen with the original zone list and revision.
Call finish off the control loop. Resume cancellation only by explicitly reopening.
"""
import csv
from datetime import datetime
import fcntl
from html import escape
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from uuid import uuid4
from zoneinfo import ZoneInfo

if __name__ == "__main__":  # PDF subprocess runs with Python -I.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from as2_agent.inspection.assets85 import ASSETS, EXT_POINTS, EXPECTED, ZONE_NAMES

SHANGHAI = ZoneInfo("Asia/Shanghai")
AUTHOR = "笨笨（宇树 AS2）"
STATES = {"OK": "符合", "MISMATCH": "异常", "UNKNOWN": "待复核", "UNREACHED": "未到达"}
TASKS = {"CANCELLED": "已取消", "CANCELED": "已取消", "PARTIAL": "部分完成",
         "COMPLETE": "已结束", "COMPLETED": "已结束", "DONE": "已结束", "FAILED": "执行失败",
         "PAUSED": "已暂停", "INTERRUPTED": "已中断", "EMPTY": "未检查"}
ROOM = {"people": ("会议室人员", {"PRESENT": "有人", "NOT_SEEN": "未见人"}),
        "light": ("会议室照明", {"ON": "开灯", "OFF": "关灯"})}
DAILY_FIELDS = ("检查时间", "检查人", "检查项目", "检查情况")


def _time(value=None):
    if value is None:
        value = datetime.now(SHANGHAI)
    elif isinstance(value, (int, float)):
        value = datetime.fromtimestamp(value, SHANGHAI)
    elif isinstance(value, str):
        value = datetime.fromisoformat(value.removesuffix("Z") + ("+00:00" if value.endswith("Z") else ""))
    if value.tzinfo is None:
        value = value.replace(tzinfo=SHANGHAI)
    return value.astimezone(SHANGHAI).isoformat()


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode()


def _atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _preview(image):
    # Independent of detector recall. Average the entire field into at most
    # 12 x 8 grey tiles, quantize brightness, never encode the original.
    import cv2
    h, w = image.shape[:2]
    scale = min(12 / w, 8 / h, 1 / 12)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    tiles = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
    tiles = (tiles // 16) * 16
    thumb = cv2.resize(tiles, (360, max(1, round(360 * h / w))), interpolation=cv2.INTER_NEAREST)
    return cv2.imencode(".png", thumb)[1].tobytes()


def _metadata(value):
    """Keep the structured analysis, never retain image or tracking payloads."""
    if isinstance(value, dict):
        private = {"image", "frame", "jpeg", "bgr", "raw", "mask", "_mask", "points",
                   "embedding", "face", "person", "detections", "samples_raw"}
        return {k: _metadata(v) for k, v in value.items() if k.lower() not in private}
    if isinstance(value, (list, tuple)):
        return [_metadata(v) for v in value]
    if isinstance(value, (str, bool, int, float)):
        return value
    return None


def _observation(zone, result, room_check="both"):
    status = result.get("status", "UNKNOWN")
    if status not in STATES:
        raise ValueError("未知检查状态")
    empty = any(k in result and not result[k] for k in ("frames", "samples", "sample_count"))
    count = result.get("count")
    if type(count) is not int or count < 0 or empty or status == "UNREACHED" or zone == "MEETING":
        count = None
    row = dict(status=status, count=count, reason=str(result.get("reason") or ""))
    for key in ("sensor_time", "model", "model_version", "coverage", "arrival_error", "visit",
                "candidate_count", "count_source", "frame_counts", "raw_counts"):
        if key in result:
            row[key] = _metadata(result[key])
    if zone == "MEETING":
        if room_check!="people":
            row["light_source"]=result.get("light_source","NONE")
        if result.get("room_samples"):
            fields=("station","door","lighting_unmatched","reflective_door","interior_visible","people","people_evidence","light","light_source","brightness","duplicate","error")
            omit={"both":(),"people":("brightness","light_source","light"),"light":("people","people_evidence")}[room_check]
            row["room_samples"]=_metadata([{k:s[k] for k in fields if k in s and k not in omit}
                                            for s in result["room_samples"]])
        if result.get("door_source")=="LIDAR":
            row["door_source"]="LIDAR"
        row["door"]=result.get("door") if result.get("door") in ("OPEN","CLOSED") else "UNKNOWN"
        for key, (_, choices) in ROOM.items():
            if room_check not in ("both",key):continue
            value = result.get(key)
            row[key] = value if value in choices and not empty and status != "UNREACHED" else "UNKNOWN"
            if status != "UNREACHED" and row[key]=="UNKNOWN":
                row["status"] = "UNKNOWN"
    else:
        if status != "UNREACHED" and (count is None or status == "OK" and count != ASSETS[zone][1]):
            row["status"] = "UNKNOWN"
        if isinstance(result.get("frames"), (tuple, list)):
            row["frames"] = _metadata([f for f in result["frames"] if isinstance(f, dict)])
    return row


def _counts(values):
    return "、".join(str(n) if type(n) is int and n>=0 else "无效" for n in values)


def inventory_text(zone, row):
    """Report observations first. Registered inventory is only a comparison."""
    _,expected,unit=ASSETS[zone]
    count=row.get("count")
    frames=row.get("frame_counts") or []
    raw=row.get("raw_counts")
    details=[]
    if count is not None and row.get("status") in ("OK","MISMATCH"):
        details.append(f"实见 {count} {unit}，登记 {expected} {unit}")
        if count!=expected:
            details.append(f'{"少" if count<expected else "多"} {abs(count-expected)} {unit}')
    elif count:
        details.append(f"至少看到 {count} {unit}")
    elif not any(n is not None for n in frames):
        details.append("未取得有效观测")
    if raw and raw!=frames:
        details.append("原始候选 "+_counts(raw))
    if any(n is not None for n in frames):
        label="排除空座椅后" if raw and raw!=frames else "各帧检出"
        details.append(f"{label} {_counts(frames)} {unit}")
    if row.get("status")=="UNKNOWN":
        if row.get("reason"):
            details.append(row["reason"])
        details.append("数量待复核")
    return "，".join(details)


def _check_text(zone, row):
    if zone!="MEETING":
        project=ZONE_NAMES[zone].removesuffix("区")+"数量"
        detail=inventory_text(zone,row)
    else:
        checks=[key for key in ROOM if key in row]
        project=ROOM[checks[0]][0] if len(checks)==1 else "会议室人员和照明"
        parts=[]
        for key in checks:
            title,options=ROOM[key]
            value=options.get(row[key],title.removeprefix("会议室")+"待复核")
            if key=="light" and row[key] in options and row.get("light_source") in (
                    "AMBIENT_ESTIMATE","AMBIENT_CALIBRATED","GLASS_CALIBRATED"):
                value+="（估计）"
            parts.append(value)
        if row.get("door") in ("OPEN","CLOSED"):
            parts.append("门开" if row["door"]=="OPEN" else "门关")
        detail="，".join(parts)
    if row["status"]=="UNREACHED":
        detail="未到达，未检查，"+(row.get("reason") or "未取得现场观测")
    return project,detail


def _event_time(event):
    stamp=next((e["captured_at"] for e in event["evidence"] if e.get("captured_at")),event["at"])
    return _time(stamp)


def _daily_path(directory, event):
    return Path(directory)/(_event_time(event)[:10]+".csv")


def append_daily(directory, event):
    """Append one finished check across sessions, under a single file lock."""
    stamp=_event_time(event)
    project,detail=_check_text(event["zone"],event["result"])
    path=_daily_path(directory,event)
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    fd=os.open(path,os.O_WRONLY|os.O_APPEND|os.O_CREAT,0o600)
    with os.fdopen(fd,"a",encoding="utf-8",newline="") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        writer=csv.writer(f)
        if os.fstat(fd).st_size==0:
            f.write("\ufeff")
            writer.writerow(DAILY_FIELDS)
        writer.writerow([stamp[:19].replace("T"," "),AUTHOR,project,detail])
        f.flush()
        os.fsync(fd)
    return path


class Journal:
    def __init__(self, folder: Path, zones: list[str], revision: str, *, room_check="both",photo_zones=(),
                 daily_dir=None):
        self.daily_dir=Path(daily_dir) if daily_dir is not None else None
        if room_check not in ("both","people","light") or room_check!="both" and "MEETING" not in zones:
            raise ValueError("请为会议室指定有效的检查项")
        self.room_check=room_check
        self.photo_zones=frozenset(photo_zones)
        if not self.photo_zones <= set(zones).intersection(EXPECTED):
            raise ValueError("到站原图只能用于本轮设备巡检")
        self.arrivals={}
        self.return_home=None
        self.folder = Path(folder)
        self.zones = list(zones)
        if len(set(zones)) != len(zones) or not set(zones) <= ASSETS.keys():
            raise ValueError("巡检区域无效或重复")
        self.revision = revision
        self.path = self.folder / "events.jsonl"
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.events = []
        self.completed = set()
        self.last_finish = None
        self.cancelled = False
        if self.path.exists():
            raw = self.path.read_bytes()
            # An incomplete *last* write is recoverable. Never skip a bad
            # committed line or mix observations from two different plans.
            head, _, tail = raw.rpartition(b"\n")
            repair = None
            if tail:
                try:
                    json.loads(tail)
                except ValueError:
                    repair = head + b"\n" if head else b""
                else:
                    repair = raw + b"\n"
            entries = [json.loads(line) for line in (repair if repair is not None else raw).splitlines()]
            if entries:
                start = entries[0]
                saved=start.get("photo_zones",["CART"] if start.get("cart_photo") else [])
                if (start["type"] != "start" or start["zones"] != zones or start["revision"] != revision
                        or start.get("room_check","both")!=room_check or set(saved)!=self.photo_zones):
                    raise ValueError("巡检区域、检查项、照片保存方式或底图版本已变化")
                self.started_at = start["at"]
                for event in entries[1:]:
                    self._apply(event)
            if repair is not None:
                _atomic(self.path, repair)
        if not self.path.exists() or not self.path.stat().st_size:
            self.started_at = _time()
            self._append(dict(type="start", at=self.started_at, zones=zones, revision=revision,
                              room_check=room_check,photo_zones=sorted(self.photo_zones)))
        (self.folder / "evidence").mkdir(exist_ok=True, mode=0o700)

    def _apply(self, event):
        if event["type"] == "finish":
            self.last_finish = event
        elif event["type"] == "return_home":
            self.return_home=event["result"]
            self.last_finish=None
        elif event["type"] == "arrival":
            photo=event["photo"]
            path=self.folder/photo["path"]
            zone=photo["station"][:-2]
            if (zone not in self.photo_zones or photo["station"]!=zone+"-C"
                    or not path.name.startswith(photo["station"]+"_")
                    or path.resolve().parent!=(self.folder/"evidence").resolve()
                    or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=photo["sha256"]):
                raise ValueError("到站照片缺失或已改变，请重新执行本轮巡检")
            self.arrivals[zone]=photo
            self.last_finish=None
        elif event["type"] == "record":
            self.last_finish = None
            self.events.append(event)
            if event["result"]["status"] != "UNREACHED":
                self.completed.add(event["zone"])
        else:
            raise ValueError("巡检日志格式错误")

    def _append(self, event):
        line = _json(event) + b"\n"
        with self.path.open("ab") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        if event["type"] != "start":
            self._apply(json.loads(line))

    def _check_open(self):
        if self.cancelled:
            raise RuntimeError("已取消的巡检不能续写")

    def save_station_photo(self,frame,run_id,errors):
        """Persist before model inference, which can fail or be cancelled."""
        self._check_open()
        if frame["station"] not in {zone+"-C" for zone in self.photo_zones}:
            raise ValueError("本任务未请求该区域的到站照片")
        payload=frame["jpeg"]
        path=f"evidence/{frame['station']}_{uuid4().hex}.jpg"
        _atomic(self.folder/path,payload)
        photo=dict(path=path,sha256=hashlib.sha256(payload).hexdigest(),station=frame["station"],
                   captured_at=frame["captured_at"],sensor_time=frame["sensor_time"],pose=frame["pose"],
                   position_error_m=errors[0],heading_error_rad=errors[1],run_id=run_id)
        self._append(dict(type="arrival",at=_time(),photo=photo))

    def record(self, zone: str, result: dict, *, station=None, pose=None, image=None,
               captured_at=None, evidence=(), sensor_time=None) -> None:
        """Record one fused verdict and optional extra views as dictionaries.

        Each view accepts station, pose, image (uint8 BGR), captured_at (ISO,
        datetime or Unix seconds), sensor_time, model and model_version.
        Missing capture times stay null. Use sensor_time for device clocks.
        """
        self._check_open()
        if zone not in self.zones:
            raise ValueError("区域未列入本轮巡检")
        row = _observation(zone, result,self.room_check)
        if zone in self.photo_zones and row["status"]!="UNREACHED" and zone not in self.arrivals:
            raise ValueError("缺少"+ZONE_NAMES[zone]+"到站实拍，未登记完成")
        primary = dict(station=station, pose=pose, image=image, captured_at=captured_at)
        if sensor_time is not None:
            primary["sensor_time"] = sensor_time
        views = list(evidence)
        if any(v is not None for v in primary.values()):
            views.insert(0, primary)
        items = []
        for view in views:
            stamp = view.get("captured_at")
            location = view.get("pose")
            item = dict(station=view.get("station"), pose=location.tolist() if hasattr(location, "tolist") else location,
                        captured_at=_time(stamp) if stamp is not None else None, image=None)
            for key in ("sensor_time", "model", "model_version"):
                item[key] = view.get(key, row.get(key))
            if view.get("image") is not None:
                item["image"] = f"evidence/{uuid4().hex}.png"
                _atomic(self.folder / item["image"], _preview(view["image"]))
            items.append(item)
        event=dict(type="record",zone=zone,at=_time(),revision=self.revision,result=row,evidence=items)
        self._append(event)
        if self.daily_dir is not None:
            append_daily(self.daily_dir,event)

    def record_return(self, result):
        self._check_open()
        self._append(dict(type="return_home",at=_time(),result=_metadata(result)))

    def finish(self, status: str, *, export_pdf=False) -> dict:
        """Persist the stop reason before export. Repeating a finish regenerates reports."""
        if not self.last_finish or self.last_finish["status"] != status:
            self._check_open()
            self._append(dict(type="finish", status=status, at=_time()))
        self.cancelled = status.upper() in ("CANCELLED", "CANCELED")
        end = self.last_finish["at"]
        rows = {z: dict(_observation(z, {},self.room_check), expected=ASSETS[z][1], evidence=[], recorded_at=None)
                for z in self.zones}
        route = []
        for event in self.events:
            zone = event["zone"]
            row = rows[zone]
            if event["result"]["status"] != "UNREACHED":
                route.extend([v["station"] or zone for v in event["evidence"]] or [zone])
            row["evidence"].extend(dict(v, recorded_at=event["at"], revision=self.revision)
                                   for v in event["evidence"])
            rows[zone] = dict(event["result"], expected=row["expected"],
                              recorded_at=event["at"], evidence=row["evidence"])
        for zone,photo in self.arrivals.items():
            rows[zone]["arrival_photo"]=photo
        duration = datetime.fromisoformat(end) - datetime.fromisoformat(self.started_at)
        data = dict(task_id=self.folder.name, inspector=AUTHOR, revision=self.revision,
                    status=status, started_at=self.started_at, ended_at=end,
                    duration_s=round(duration.total_seconds(), 3), route=route, zones=rows,
                    completed=[z for z in self.zones if z in self.completed],
                    mismatches=sum(r["status"] == "MISMATCH" for r in rows.values()),
                    pending=sum(r["status"] in ("UNKNOWN", "UNREACHED") for r in rows.values()))
        if any(z in rows for z in EXT_POINTS):
            data["extinguishers"] = extinguisher_summary(rows)
        if self.return_home is not None:
            data["return_home"]=self.return_home
        if self.daily_dir is not None:
            data["daily_csv"]=sorted({str(_daily_path(self.daily_dir,e)) for e in self.events})
        payload = _json(data)
        _atomic(self.folder / "result.json", payload)
        links=[os.path.relpath(p,self.folder) for p in data.get("daily_csv",[])]
        _atomic(self.folder / "index.html", _html(data,export_pdf=export_pdf,daily_links=links).encode())
        if not export_pdf:
            return data
        # ReportLab is installed only in the system interpreter on the AS2 host.
        pdf = subprocess.run(["/usr/bin/python3", "-IB", str(Path(__file__).resolve())],
                             cwd=self.folder, input=payload, stdout=subprocess.PIPE, check=True, timeout=30)
        _atomic(self.folder / "report.pdf", pdf.stdout)
        return data


def extinguisher_summary(rows):
    """Separate manual visual counts from confirmed distances and mapped positions."""
    sites=[z for z in EXT_POINTS if z in rows]
    missing = [z for z in sites if rows[z]["status"] not in ("OK","MISMATCH") or rows[z]["count"] is None]
    expected = sum(EXPECTED[z] for z in sites)
    total = None if missing or not sites else sum(rows[z]["count"] for z in sites)
    manual = any((rows.get(z,{}).get("visit") or {}).get("manual") for z in EXT_POINTS)
    if missing:
        note = "未核实点位 " + "、".join(missing)
    elif total != expected:
        note = "总数异常"
    elif any(rows[z]["count"]!=EXPECTED[z] for z in sites):
        note = "总数符合，位置异常"
    elif all(rows[z].get("count_source")=="VISUAL_INVENTORY" for z in sites):
        note = "人工指定点位各确认 1 具" if manual else "各点画面均确认 1 具"
    else:
        note = "人工指定点位各 1 具，未校验地图位置" if manual else "总数及位置符合"
    unresolved = [z for z in EXT_POINTS if rows.get(z,{}).get("count_source")=="VISUAL_EXT"]
    if unresolved:
        note += "。距离待复核 " + "、".join(unresolved)
    return dict(count=total, expected=expected, note=note, unverified=missing,
                range_unresolved=unresolved)


def _date(value):
    return value[:19].replace("T", " ") if value else "—"


def _summary(data):
    if data.get("revision","").startswith("历史回放 /"):
        yield "仅复核历史采样，未进行现场巡视。下方任务时间为处理时间，照片标明原采集时间。"
    yield f'{AUTHOR}　·　任务 {data["task_id"]}　·　底图 {data["revision"] or "未提供"}'
    yield (f'上海时间　{_date(data["started_at"])} 至 {_date(data["ended_at"])}'
           f'　耗时 {data["duration_s"]:g} 秒')
    visits = [station for station,_ in groupby(data["route"])]
    yield f'观察顺序　{" → ".join(visits) or "—"}'
    if data.get("return_home"):
        home=data["return_home"]
        result=home["outcome"]
        if result=="RETURNED" and home.get("radius_m") and home.get("pose") and home.get("goal"):
            distance=math.dist(home["pose"][:2],home["goal"][:2])
            entry=(f'入区半径 {home["entry_radius_m"]*100:g} 厘米　' if home.get("entry_radius_m") else "")
            yield (f'已返回固定点周围并停稳　{entry}停靠半径 {home["radius_m"]*100:g} 厘米'
                   f'　距中心约 {distance*100:.0f} 厘米')
        else:
            yield "已返回固定点并停稳" if result=="RETURNED" else f"未完成返程　{result}"
    if isinstance(data.get("review"),dict) and data["review"].get("scope"):
        yield data["review"]["scope"]
    yield (f'已到站 {len(data["completed"])} / {len(data["zones"])}　'
           f'异常 {data["mismatches"]}　未完成核对的巡检项目 {data["pending"]}')
    if "extinguishers" in data:
        ext = data["extinguishers"]
        measured = "—" if ext["count"] is None else f'{ext["count"]} 具'
        yield f'本轮所选灭火器点位　应有 {ext["expected"]} 具　盘点数量 {measured}'
        yield ext["note"]


def _rows(data):
    for zone, row in data["zones"].items():
        name, expected, unit = ASSETS[zone]
        status = row["status"]
        state = STATES[status] if row["recorded_at"] else "未检查"
        if zone == "MEETING":
            for key, (title, options) in ROOM.items():
                if key not in row:continue
                value = options.get(row[key])
                if key=="light" and value and row.get("light_source") in ("AMBIENT_ESTIMATE","AMBIENT_CALIBRATED","GLASS_CALIBRATED"):
                    method={"AMBIENT_CALIBRATED":"对照估计","GLASS_CALIBRATED":"关门对照估计"}.get(row["light_source"],"亮度估计")
                    yield zone,title,"观察项","推测"+value,method
                else:
                    yield zone, title, "观察项", value or "—", "已确认" if value else state
        else:
            count = row["count"]
            if status=="OK" and row.get("count_source") in ("VISUAL_EXT","VISUAL_INVENTORY"):
                state="视觉计数符合"
            value = "—" if count is None else f"{count} {unit}"
            if count is None and row.get("frame_counts"):
                value="各帧 "+_counts(row["frame_counts"])+" "+unit
            if count is not None and status == "UNKNOWN":
                value = f"至少 {value}" if count else "—"
            yield zone, name, f"{expected} {unit}", value, state


def _notes(zone, row):
    if zone!="MEETING" and row.get("frame_counts"):
        yield inventory_text(zone,row)
    if zone=="MEETING" and row.get("recorded_at"):
        source="雷达判断" if row.get("door_source")=="LIDAR" else ""
        yield {"OPEN":source+"门已打开","CLOSED":source+"门已关闭"}.get(row.get("door"),"未确认门的开闭状态")
        for i,sample in enumerate(row.get("room_samples",[]),1):
            if sample.get("brightness"):
                visible="室内可见" if sample.get("interior_visible") else "室内视野未确认"
                yield f'第 {i} 帧　{visible}　取样区亮度 {sample["brightness"]["median"]:g} / 255'
            evidence=sample.get("people_evidence")
            if evidence:
                detail={"EMPTY_SEAT":"空椅或衣物","PERSON":"可能有人","UNSURE":"无法确认"}.get(evidence.get("local_review"))
                if evidence.get("yolo_scores"):
                    yield "行人框置信度 "+"、".join(f"{p:.1%}" for p in evidence["yolo_scores"])
                if evidence.get("joint_review"):
                    yield f'同座位 {evidence["joint_frames"]} 帧联合复核　{evidence["joint_review"]}'
                yield (f'行人检测 {evidence["yolo"]}　视觉候选 {evidence["qwen"]}'
                       + (f'　局部复核为{detail}' if detail else ""))
    if isinstance(row.get("visit"), dict) and row["visit"].get("mode"):
        yield str(row["visit"]["mode"])
    if row["reason"] and not row.get("frame_counts"):
        yield row["reason"]
    if row["status"] == "UNREACHED":
        yield "路线安全且定位确认后再尝试到站。"
    elif not row["recorded_at"]:
        yield "未检查，需到站采样。"
    elif row["status"] != "OK":
        yield {"CART": "优先从正后方拍全各车底盘。数量异常时再横向换位。",
               "MEETING": "门打开后再核实室内人员。" if row.get("door")=="CLOSED" else "对准室内座位并避开明窗或走廊强光。",
               "ROBOT": "确认每台机器人的主体，站姿和坐姿均可。"}.get(zone, "复查原放置点和邻近位置。")
    if row.get("count_source")=="VISUAL_INVENTORY":
        return
    for i,frame in enumerate(row.get("frames", []),1):
        if zone in EXPECTED and ("visual_covered" in frame or
                (row.get("count_source")=="OFFLINE_REVIEW" and "pending" in frame)):
            rear=row.get("count_source")=="CART_REAR_VIEW"
            entries=sorted(frame["boxes"]+frame["pending"]+(frame.get("outside",[]) if rear else []),
                           key=lambda e:e["box"][0])
            states=[]
            for e in entries:
                state=e.get("depth","未测距")
                if state=="FOREGROUND":
                    hits=e.get("cart_returns",{}).get("hits")
                    state="最近层待核实" + (f"（主体带 {hits} 点）" if hits is not None else "")
                elif state=="POSSIBLE_WALL":
                    state="可能混入墙面回波，未采用距离"
                elif state=="OK":
                    state=f'{e["range_m"]:.2f} 米'
                if not rear and e.get("visual_ok") is False:
                    state+="，外观或归属待核实"
                states.append(state)
            if states:
                pairs=(row.get("visit") or {}).get("pairs",[])
                seq=pairs[i-1].get("seq",i) if i<=len(pairs) else i
                yield f'第 {seq} 帧从左至右　'+" / ".join(states)
            if frame.get("outside") and not rear:
                yield f'区域外 {len(frame["outside"])}'
            continue
        if frame.get("outside") or frame.get("pending"):
            yield (f'{frame.get("station") or zone}　区域外 {len(frame.get("outside", []))}　'
                   f'待确认候选 {len(frame.get("pending", []))}')
        if frame.get("error"):
            yield f'{frame.get("station") or zone}　画面复核失败 {frame["error"]}'
        if frame.get("pending"):
            reasons=sorted({p.get("depth","待核实外观或边界") for p in frame["pending"] if isinstance(p,dict)})
            yield "候选复核　"+"、".join(reasons)


def _caption(item):
    stamp = ("采集 " + _date(item["captured_at"]) if item["captured_at"]
             else "记录 " + _date(item["recorded_at"]))
    pose = "位姿未提供" if item["pose"] is None else f'位姿 {item["pose"]}'
    return f'{item["station"] or "观察点未提供"}　{stamp}　{pose}'


TITLE = "实验室巡检报告"
NOTICE = "证据图仅保留脱敏明暗概览。数量与位置检查不能证明设备功能正常。"


def _notice(data):
    if any(row.get("arrival_photo") for row in data["zones"].values()):
        return "本地报告含设备区现场原图，分享前请检查画面。数量与位置检查不能证明设备功能正常。"
    return NOTICE


def _arrival_caption(photo):
    return (f'{ZONE_NAMES[photo["station"][:-2]]}到站实拍　{photo["station"]}　{_date(photo["captured_at"])}　'
            f'距观察点 {100*photo["position_error_m"]:.1f} 厘米')


HEADER = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';img-src 'self';style-src 'unsafe-inline'">
<title>实验室巡检报告</title>
<style>
body{margin:32px auto;padding:0 4%;max-width:940px;background:#f3f6f5;color:#153440;
font:16px/1.65 system-ui,sans-serif;overflow-wrap:anywhere}
header,article,section{padding:22px 4%;margin:15px 0;border-radius:16px;background:white}
header{background:#123740;color:#effbfb;border-top:5px solid #47c9ad}
h1,h2,p{margin:4px 0}h1{font-size:clamp(22px,4vw,32px)}h2{font-size:18px}
header p:last-child{color:#88e4ce}section{overflow:auto}table{width:100%;border-collapse:collapse}
td,th{text-align:left;padding:10px 6px;border-bottom:1px solid #dce7e5;white-space:nowrap}
a,small,th{color:#136968}b{font-weight:500;background:#fff1df;color:#824217;padding:3px 9px;border-radius:6px}
.good{color:#126352;background:#dcf5ee}.bad{color:#93352b;background:#ffe5dd}
figure{margin:10px 0;display:flex;align-items:center;gap:14px}img{width:120px;border-radius:6px}
figure.arrival{display:block;margin:16px 0}figure.arrival img{display:block;width:100%;height:auto}
figure.arrival figcaption{margin-top:6px;color:#136968}
footer,figcaption{font-size:14px;color:#51696f}article,tr{break-inside:avoid}
</style>"""


def _title(data):
    status = data["status"]
    prefix="历史回放 · " if data.get("revision","").startswith("历史回放 /") else ""
    return prefix + TITLE + "　·　" + TASKS.get(status.upper(), status)


def _html(data,*,export_pdf=False,daily_links=()):
    parts = [HEADER, f"<header><h1>{escape(_title(data))}</h1>"]
    parts.extend(f"<p>{escape(line)}</p>" for line in _summary(data))
    for path in daily_links:
        parts.append(f'<a href="{escape(path)}">每日巡检记录　{escape(Path(path).name)}</a>　')
    parts.append("</header><section><table><tr><th>项目</th><th>应有</th><th>实测</th>"
                 "<th>状态</th><th>记录时间（上海）</th></tr>")
    for zone, name, expected, value, state in _rows(data):
        style = "good" if state in ("符合", "已确认", "视觉计数符合") else "bad" if state == "异常" else ""
        parts.append(f'<tr><td><a href="#{zone}">{name}</a></td><td>{expected}</td><td>{value}</td>'
                     f'<td><b class="{style}">{state}</b></td>'
                     f'<td>{_date(data["zones"][zone]["recorded_at"])}</td></tr>')
    parts.append("</table></section>")
    for zone, row in data["zones"].items():
        parts.append(f'<article id="{zone}"><h2>{ASSETS[zone][0]}　<small>{zone}</small></h2>')
        photo=row.get("arrival_photo")
        if photo:
            src=escape(photo["path"])
            parts.append(f'<figure class="arrival"><a href="{src}"><img src="{src}" alt="{ZONE_NAMES[zone]}到站实拍"></a>'
                         f'<figcaption>{escape(_arrival_caption(photo))}　点击查看原图</figcaption></figure>')
        parts.extend(f"<p>{escape(line)}</p>" for line in _notes(zone, row))
        if photo:
            parts.append('<details><summary>采样记录与脱敏预览</summary>')
        for item in row["evidence"]:
            src = escape(item["image"] or "")
            thumb = f'<a href="{src}"><img src="{src}" alt="脱敏概览"></a>' if src else ""
            parts.append(f'<figure>{thumb}<figcaption>{escape(_caption(item))}</figcaption></figure>')
        if photo:
            parts.append('</details>')
        parts.append("</article>")
    pdf_link='<a href="report.pdf">打印版 PDF</a>　' if export_pdf else ""
    parts.append(f'<footer>{_notice(data)}　{pdf_link}'
                 '<a href="result.json">结构化结果</a></footer></html>')
    return "".join(parts)


def _pdf(data, output):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.utils import simpleSplit

    pdfmetrics.registerFont(TTFont("CN", "/usr/share/fonts/truetype/arphic/uming.ttc"))
    pdf = Canvas(output, pagesize=(595, 842))
    pdf.setTitle(TITLE)
    pdf.setAuthor(AUTHOR)
    ink, teal = "#153440", "#136968"

    def draw(x, y, text, size=11, color=ink):
        pdf.setFillColor(color)
        pdf.setFont("CN", size)
        pdf.drawString(x, y, text)

    def page():
        if pdf.getPageNumber() > 1:
            draw(40, 785, TITLE, 18, teal)
        draw(40, 25, f"{AUTHOR}     /     {pdf.getPageNumber()}", 9, teal)
        return 755

    y = page()

    def reserve(height):
        nonlocal y
        if y - height < 41:
            pdf.showPage()
            y = page()

    def paragraph(text, size=11, color=ink):
        nonlocal y
        # Bound unspaced Chinese text and long identifiers before wrapping.
        width = 510 // size
        for pos in range(0, len(text), width):
            for line in simpleSplit(text[pos:pos+width], "CN", size, 515):
                reserve(size + 7)
                draw(40, y, line, size, color)
                y -= size + 7

    draw(40, 785, _title(data), 21, teal)
    for line in _summary(data):
        paragraph(line)
    y -= 12
    reserve(28 * (len(data["zones"]) + 2))
    pdf.setFillColor(ink)
    pdf.rect(35, y-8, 525, 25, fill=1, stroke=0)
    columns = (43, 160, 242, 330, 420)
    for x, label in zip(columns, ("项目", "应有", "实测", "状态", "记录时间（上海）")):
        draw(x, y, label, 11, "#ffffff")
    for zone, name, expected, value, state in _rows(data):
        y -= 26
        stamp = _date(data["zones"][zone]["recorded_at"])
        for x, label in zip(columns, (name, expected, value, state, stamp)):
            draw(x, y, label, 11, "#aa3727" if label == "异常" else ink)
        pdf.setStrokeColor("#dce7e5")
        pdf.line(35, y-8, 560, y-8)
    y -= 32
    for zone, row in data["zones"].items():
        photo=row.get("arrival_photo")
        reserve(354 if photo else 52)
        paragraph(f"{ASSETS[zone][0]}　{zone}", 13, teal)
        if photo:
            pdf.drawImage(photo["path"],40,y-290,width=515,height=290,preserveAspectRatio=True)
            y-=307
            paragraph(_arrival_caption(photo),10,teal)
        for line in _notes(zone, row):
            paragraph(line)
        for item in row["evidence"]:
            if photo and item["station"]==photo["station"]:
                continue
            reserve(85 if item["image"] else 22)
            paragraph(_caption(item), 10)
            if item["image"] and Path(item["image"]).is_file():
                pdf.drawImage(item["image"], 40, y-47, width=100, height=55, preserveAspectRatio=True)
                y -= 62
        y -= 9
    paragraph(_notice(data), 10, teal)
    pdf.save()


if __name__ == "__main__":
    import sys
    _pdf(json.load(sys.stdin.buffer), sys.stdout.buffer)
