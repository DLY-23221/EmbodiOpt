"""Local task lifecycle. No device, model or transport dependencies."""
import argparse
import hashlib
import json
import os
import re
import sqlite3
import uuid
from collections import Counter
from contextlib import closing
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

from as2_agent import ROOT
from as2_agent.agent.tools import parse_action
from as2_agent.inspection.assets85 import ZONE_NAMES, patrol_atlas
from as2_agent.skills.follow_skill85 import TOOL, validate_follow

DATABASE = Path(os.environ.get("AS2_HARNESS_DB", ROOT / "reports/harness/tasks.sqlite3"))
_running = ContextVar("as2_running_task", default=None)
REQUESTS = {
    "inspect_lab": ("zones", "home", "room_check", "start"),
    "return_home": (),
    "find_object": ("target", "approach"),
    "follow_person": ("target",),
    "take_photo": (),
}


def validate(request):
    """Normalize structured proposals. Execution authority is never stored here."""
    tool = request.get("tool") if isinstance(request, dict) else None
    if not isinstance(tool, str) or tool not in REQUESTS or set(request) - {"tool", *REQUESTS[tool]}:
        raise ValueError("任务或参数未注册")
    task = dict(tool=tool)
    if tool == "inspect_lab":
        zones = request.get("zones")
        if (not isinstance(zones, list) or not 1 <= len(zones) <= len(ZONE_NAMES)
                or not all(isinstance(z, str) and z in ZONE_NAMES for z in zones)
                or len(set(zones)) != len(zones)):
            raise ValueError("请提供不重复的巡检区编号")
        check = request.get("room_check", "both")
        if check not in ("both", "people", "light") or (check != "both" and "MEETING" not in zones):
            raise ValueError("会议室检查项与区域不一致")
        task.update(zones=zones, room_check=check, home=request.get("home", False))
        if "start" in request:
            if request["start"] not in (*ZONE_NAMES, "HOME"):
                raise ValueError("未知预演起点")
            task["start"] = request["start"]
    if tool in ("find_object", "follow_person"):
        target = request.get("target")
        task["target"] = parse_action(json.dumps(dict(tool="find", target=target)))["target"]
        if tool == "follow_person":
            task["target"] = validate_follow("跟随" + task["target"], dict(tool=TOOL, target=task["target"]))
        else:
            task["approach"] = request.get("approach", False)
    if any(type(task[k]) is not bool for k in ("home", "approach") if k in task):
        raise ValueError("返程和接近选项只能为布尔值")
    return task


def evaluate(record, mode):
    """Project existing evidence into a small, path- and image-free task result."""
    steps = []
    state = "COMPLETE" if record["status"] == "done" else "STOPPED"
    for step in record["steps"]:
        r = step["result"]
        tool = step["action"]["tool"]
        item = {k: r[k] for k in ("status", "outcome", "planned", "metres", "return_home", "pending", "task_verdict",
                                  "mismatches", "sampled", "hit_frames", "returncode") if k in r}
        if "items" in r:
            item["items"] = {z: {k: row[k] for k in ("status", "count", "candidate_count", "people",
                                                      "light", "door") if k in row}
                             for z, row in r["items"].items()}
        if "planned" in r:
            item["status"] = "PREVIEWED" if mode == "preview" else "PLANNED"
        steps.append(dict(tool=tool, **item))
        if r.get("status") == "CANCELLED" or r.get("outcome") == "CANCELLED":
            return "CANCELLED", steps
        if "error" in r or r.get("returncode"):
            state = "FAILED"
        elif tool == "inspect_lab":
            missing=set(step["action"].get("zones",[]))-set(r.get("completed",[]))
            if (r.get("return_home") not in (None, "RETURNED") or r.get("status") == "PARTIAL"
                    or mode=="live" and (r.get("home_required") and r.get("return_home")!="RETURNED"
                                        or "completed" in r and missing)):
                state = "PARTIAL"
            elif r.get("pending") or r.get("task_verdict")=="REVIEW" or any(v.get("status") in ("UNKNOWN", "UNREACHED")
                                         for v in r.get("items", {}).values()):
                state = "REVIEW"
        elif tool == "return_home" and r.get("outcome") not in (None, "RETURNED"):
            state = "PARTIAL"
    if state == "COMPLETE":
        if not steps:
            state = "ANSWERED"
        elif mode == "replay":
            state = "REPLAYED"
        elif mode == "preview" or any(s["result"].get("preview") for s in record["steps"]):
            state = "PREVIEWED"
        elif any("planned" in step for step in steps):
            state = "PLANNED"
        elif steps[-1]["tool"] == TOOL:
            state = "SESSION_ENDED"
    return state, steps


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def map_binding(atlas, request):
    """Pin only the local files used to choose this task's destinations."""
    if atlas is None or request["tool"] not in ("inspect_lab", "return_home"):
        return None
    files = ["semantic.json"]
    if request["tool"] == "return_home" or request.get("home") or request.get("start") == "HOME":
        files.append("home99.json")
    try:
        return ".".join(hashlib.sha256((atlas / name).read_bytes()).hexdigest() for name in files)
    except OSError:
        raise ValueError("无法读取本机巡检地图或返回点") from None


def progress(zone):
    """Report station changes only, never perform database I/O in the drive loop."""
    current = _running.get()
    if current is not None:
        store, key = current
        with closing(store.connect()) as db:
            db.execute("UPDATE tasks SET current=?, updated=? WHERE task_id=? AND state='RUNNING'",
                       (zone, timestamp(), key))


class Harness:
    """One row per turn. A task is never automatically (re)started after process loss."""

    def __init__(self, path=DATABASE):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(self.connect()) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY, request_id TEXT UNIQUE, request TEXT NOT NULL,
                state TEXT NOT NULL, mode TEXT, binding TEXT, current TEXT, created TEXT NOT NULL, updated TEXT NOT NULL,
                steps TEXT NOT NULL DEFAULT '[]')""")

    def connect(self):
        db = sqlite3.connect(self.path, isolation_level=None)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def unpack(row):
        if row is None:
            raise ValueError("没有此任务")
        return dict(task_id=row["task_id"], state=row["state"], mode=row["mode"],
                    binding=row["binding"], current=row["current"],
                    created=row["created"], updated=row["updated"],
                    request=json.loads(row["request"]), steps=json.loads(row["steps"]))

    def get(self, key):
        with closing(self.connect()) as db:
            return self.unpack(db.execute("SELECT * FROM tasks WHERE task_id=?", (key,)).fetchone())

    def recent(self):
        with closing(self.connect()) as db:
            return [self.unpack(row) for row in db.execute("SELECT * FROM tasks ORDER BY rowid DESC LIMIT 20")]

    def _add(self, request, request_id, state, mode, binding=None):
        key, now = uuid.uuid4().hex, timestamp()
        payload = json.dumps(request, sort_keys=True)
        with closing(self.connect()) as db:
            cursor = db.execute("""INSERT INTO tasks(task_id, request_id, request, state, mode, created, updated, binding)
                VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(request_id) DO NOTHING""",
                                (key, request_id, payload, state, mode, now, now, binding))
            if not cursor.rowcount:
                old = db.execute("SELECT * FROM tasks WHERE request_id=?", (request_id,)).fetchone()
                if old["request"] != payload or old["binding"] != binding:
                    raise ValueError("相同请求编号不能用于不同任务")
                key = old["task_id"]
        return self.get(key)

    def submit(self, request, request_id=None, *, atlas=None):
        if request_id is not None and (not isinstance(request_id, str)
                                       or not re.fullmatch(r"[a-zA-Z0-9._-]{1,80}", request_id)):
            raise ValueError("无效请求编号")
        request = validate(request)
        return self._add(request, request_id, "PENDING", None, map_binding(atlas, request))

    def _transition(self, key, expected, state, mode=None, steps=()):
        with closing(self.connect()) as db:
            updated = db.execute("""UPDATE tasks SET state=?, updated=?, mode=?, steps=?, current=NULL
                                   WHERE task_id=? AND state=?""",
                                 (state, timestamp(), mode, json.dumps(steps), key, expected))
            if not updated.rowcount:
                raise ValueError("任务状态已变化，不能重复执行或撤销。运行中请在本机窗口停止。")

    def cancel(self, key):
        self._transition(key, "PENDING", "CANCELLED")
        return self.get(key)

    def _execute(self, key, mode, invoke):
        token = _running.set((self, key))
        try:
            record = invoke()
            state, steps = evaluate(record, mode)
        except BaseException as exc:
            state = "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED"
            self._transition(key, "RUNNING", state, mode)
            raise
        finally:
            _running.reset(token)
        self._transition(key, "RUNNING", state, mode, steps)
        return record

    def run(self, key, mode, execute):
        request = validate(self.get(key)["request"])
        self._transition(key, "PENDING", "RUNNING", mode)
        return self._execute(key, mode, lambda: execute(request))

    def turn(self, mode, invoke):
        key = self._add({"tool": "dialogue"}, None, "RUNNING", mode)["task_id"]
        print("任务编号", key, flush=True)
        return self._execute(key, mode, invoke)


def audit(root):
    """Read each original station visit once. Samples alone cannot prove inspection success."""
    from as2_agent.agent.memory import room_evidence

    root = Path(root)
    if not root.is_dir():
        raise ValueError("未找到实验目录")
    outcomes, meeting = Counter(), Counter()
    bad = 0
    for path in root.glob("AS2_R6*_mission_*/report/summary.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            m = data.get("mission78") or {}
            if data.get("preview") is not False or m.get("operation") != "visit" or m.get("kind") != "station":
                continue
            outcome = m.get("outcome") or "UNKNOWN"
            state = room_evidence(m)
            if state:
                meeting[state] += 1
            outcomes[outcome] += 1
        except (AttributeError, OSError, ValueError, TypeError):
            bad += 1
    return dict(visits=sum(outcomes.values()), outcomes=dict(outcomes), meeting=dict(meeting), unreadable=bad)


def route_preview(atlas, zones, home, start=None):
    """Use the patrol planner with a known station or the first stop, never a guessed robot pose."""
    if atlas is None:
        raise ValueError("未指定本机巡检图")
    from as2_agent.inspection import patrol99

    validate(dict(tool="inspect_lab", zones=zones, home=home))
    snap, grid, lo, _, _ = patrol99.verified(atlas)
    plan = patrol99.preview_route(atlas, snap, grid, lo, zones, start=start, home=home)
    return dict(state="PLANNED", live=False, start=start or zones[0], stops=plan["stops"],
                conditional=plan["conditional"], revision=plan["revision"],
                metres=round(sum(p["metres"] for p in plan["paths"]), 3))


def catalog(atlas):
    active, revision, home = set(), None, False
    if atlas is not None:
        from as2_agent.inspection import patrol99

        snap, *_ = patrol99.verified(atlas)
        revision = snap.revision
        active = set(snap.data["stations"])
        home = bool(patrol99.read_home(atlas, snap.data))
    return dict(revision=revision, home=home,
                zones=[dict(id=z, name=name, mapped=z+"-C" in active) for z, name in ZONE_NAMES.items()])


def main():
    from as2_agent.agent.memory import ZONES, Memory

    p = argparse.ArgumentParser(description="本地任务与离线复核，无设备连接")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    for name in ("status", "cancel"):
        sub.add_parser(name).add_argument("task_id")
    sub.add_parser("audit").add_argument("runs", type=Path, nargs="?", default=ROOT / "runs")
    learn = sub.add_parser("learn", help="从实机站点摘要导入本地经验库")
    learn.add_argument("runs", type=Path, nargs="?", default=ROOT / "runs")
    learn.add_argument("--reports", type=Path, help="按运行编号关联巡检明细和站位版本")
    for name, help_text in (("memory", "按巡检图和站位版本查询经验"), ("review", "复核站点问题"),
                            ("evolve", "回放同版巡检起点，离线比较选路策略，不下发运动指令")):
        command = sub.add_parser(name, allow_abbrev=False, help=help_text)
        command.add_argument("zone", choices=ZONES)
        command.add_argument("--lab-atlas", type=Path)
        if name == "evolve":
            command.add_argument("--runs", type=Path, help="原始站点运行目录，默认使用巡检图所在项目的 runs")
            command.add_argument("--dynamic", action="store_true",
                                 help="回放同步雷达边界、分析余量并离线试验选路参数")
            command.add_argument("--reflect", action="store_true",
                                 help="仅搭配 --dynamic --cloud，训练退化时允许再发一次去标识化的参数与指标差值")
        if name in ("review", "evolve"):
            command.add_argument("--cloud", action="store_true",
                                 help="授权本次向云端发送问题和对照统计，默认使用百炼 Qwen4-Max，可能产生费用")
            command.add_argument("--provider", choices=("qwen", "openai"), default="qwen",
                                 help="仅随 --cloud 生效，默认 qwen，不自动切换服务商")
    command = sub.add_parser("skill", allow_abbrev=False, help="优化绕行或座位复核技能，默认只预览输入")
    command.add_argument("zone", choices=ZONES)
    command.add_argument("--lab-atlas", type=Path)
    command.add_argument("--runs", type=Path)
    command.add_argument("--vision", action="store_true", help="选择会议室座位人员复核技能")
    command.add_argument("--cases", type=Path, help="本机视觉样本清单，仅与 --vision 一起使用")
    mode = command.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="查看当前生效的技能全文")
    mode.add_argument("--rollback", action="store_true", help="撤回本站最近一次发布")
    mode.add_argument("--promote-from", type=Path, metavar="STEP_OR_REPORT",
                      help="按 step 编号或 report.json 原样复核并发布候选，只调用本机模型")
    mode.add_argument("--cloud", action="store_true",
                      help="允许发送技能、脱敏训练片段、决策对照与优化经验给百炼，可能产生费用")
    command.add_argument("--reflect", action="store_true", help="格式错误或训练退化时共允许一次额外云端请求")
    command.add_argument("--promote", action="store_true", help="新旧技能两组离线决策对照均通过时发布")
    sub.add_parser("map").add_argument("--lab-atlas", type=Path)
    plan = sub.add_parser("plan")
    plan.add_argument("--lab-atlas", type=Path)
    plan.add_argument("zones", nargs="+", choices=ZONE_NAMES)
    plan.add_argument("--home", action="store_true")
    plan.add_argument("--start", choices=[*ZONE_NAMES, "HOME"])
    args = p.parse_args()
    try:
        if args.action == "audit":
            result = audit(args.runs)
        elif args.action == "learn":
            reports = args.reports
            if reports is None and (args.runs.parent / "reports/inspection").is_dir():
                reports = args.runs.parent / "reports/inspection"
            result = Memory(DATABASE).learn(args.runs, reports)
        elif args.action == "skill":
            if args.vision:
                from as2_agent.agent.meeting_skill import command
            else:
                if args.cases:
                    raise ValueError("--cases 只用于 --vision")
                from as2_agent.agent.skill_evolution import command
            result = command(args, patrol_atlas(ROOT, args.lab_atlas), DATABASE)
        elif args.action == "evolve":
            atlas = patrol_atlas(ROOT, args.lab_atlas)
            if atlas is None:
                raise ValueError("需指定已复核的巡检图")
            project = atlas.parent.parent.parent if atlas.parent.name == "mapping99" else ROOT
            runs = args.runs or project / "runs"
            if not runs.is_dir():
                raise ValueError("未找到原始站点记录，请用 --runs 指定 runs 目录")
            try:
                from as2_agent.agent.evolution import evolve
            except ModuleNotFoundError as exc:
                raise ValueError(f"离线规划缺少 {exc.name}，请用 AS2_PYTHON 指定项目基础环境") from None
            result = evolve(Memory(DATABASE), atlas, args.zone, runs, DATABASE.parent / "evolution",
                            cloud=args.cloud, provider=args.provider, dynamic=args.dynamic, reflect=args.reflect)
        elif args.action in ("memory", "review"):
            result = Memory(DATABASE).recall(patrol_atlas(ROOT, args.lab_atlas), args.zone)
            if args.action == "review":
                from as2_agent.agent.review import review

                result = review(result, cloud=args.cloud, provider=args.provider)
        elif args.action in ("map", "plan"):
            atlas = patrol_atlas(ROOT, args.lab_atlas)
            result = catalog(atlas) if args.action == "map" else route_preview(atlas, args.zones, args.home, args.start)
        else:
            store = Harness()
            if args.action == "list":
                result = store.recent()
            elif args.action == "status":
                result = store.get(args.task_id)
            else:
                result = store.cancel(args.task_id)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
