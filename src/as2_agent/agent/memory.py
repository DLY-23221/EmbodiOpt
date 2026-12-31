"""Evidence from real station visits. No model prompts, photographs or routes in the index."""
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from as2_agent.inspection.assets85 import POINT_GOALS, ZONE_NAMES, MEETING_PATROL, MEETING_SURVEY

ZONES = (*ZONE_NAMES, "HOME")
BLOCKED = ("TURN_BLOCKED", "ROUTE_BLOCKED_ENTRY", "TRAJECTORY_BLOCKED", "PATH_BLOCKED",
           "ROUTE_NO_ROUTE", "ROUTE_OVERLAP", "ROUTE_START_OVERLAP", "ROUTE_WAIT_COLLISION", "ROUTE_FINAL_SWEEP")
OUTCOMES = ("OBSERVED", "RETURNED", "CANCELLED", "LOCALIZATION_LOST", "MAP_RESET", "NO_ROUTE",
            "POSE_CONFLICT", "SESSION_ERROR", "START_BLOCKED", "HOME_ADJUST_BLOCKED", "INCOMPLETE", "EXTERIOR_ONLY",
            "TASK_STOP", "DEFERRED")
CHECKS = ("OK", "MISMATCH", "UNKNOWN", "UNREACHED")
DETOURS = ("LEFT","RIGHT","SHIFT_LEFT","SHIFT_RIGHT","FORWARD","BACKUP")
ADVICE_EVENTS = {"MISSING_CAMERA","NO_VERIFIED_OPTION","REQUESTED","MODEL_RETURNED",
                 "WITH_FEEDBACK","WITH_PRIOR","UNAVAILABLE","STALE","HOLD","REJECTED_BY_SCAN",
                 "SELECTED","FEEDBACK"}
ADVICE_GATES = ADVICE_EVENTS | {"MANEUVER","PROTECTED_AREA","LOCAL_RECOVERY","NO_FLOOR_FIX",
                               "WAIT_STILL","WAIT_BLOCK","WAIT_TWO_SECONDS","RETRY_PAUSE",
                               "WAIT_REPLY","NOT_RANKABLE","NOT_IN_APPROACH"}


def fingerprint(data):
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def room_evidence(mission):
    if mission.get("station") != "MEETING-C" or mission.get("outcome") != "OBSERVED":
        return None
    room = mission.get("room85") or {}
    state = room.get("state")
    views = room.get("views", list(MEETING_SURVEY))
    if (state == "OPEN" and room.get("view") == "MEETING-R"
            and views in (list(MEETING_PATROL),list(MEETING_SURVEY)) and mission.get("samples")==3*len(views)):
        return "INDOOR_SAMPLES"
    return state if state in ("BLOCKED", "INSUFFICIENT_LIDAR", "CLOSED") else "INCOMPLETE"


def _pose(value):
    return (isinstance(value, list) and len(value) == 3
            and all(type(x) in (int, float) and math.isfinite(x) for x in value))


def _feedback(events):
    """A requested, selected and measured detour is one sample. Discard truncated triples."""
    pending = selected = None
    for event in events:
        status = event.get("status")
        if status == "REQUESTED":
            pending = event
            selected = None
        elif status == "SELECTED" and pending:
            choice = event.get("choice")
            if choice in DETOURS and (choice in pending.get("options", {}) or
                    (choice in pending.get("recheck", ()) and isinstance(event.get("verified"),dict))):
                selected = choice
            else:
                pending = None
        else:
            if status == "FEEDBACK" and pending and selected and event.get("choice") == selected:
                pose, reason = pending.get("pose_m_rad"), event.get("reason")
                if _pose(pose) and reason in ("REACHED", "TIMEOUT", "SCAN_BLOCKED", *BLOCKED):
                    yield [pose, selected, reason]
            pending = selected = None


def nearby(history, pose, options):
    """A relative maneuver transfers only to a similar view, never to an unoffered leg."""
    counts = {}
    if _pose(pose):
        for origin, choice, reason in history:
            if (choice in options and math.dist(origin[:2], pose[:2]) <= .30
                    and abs(math.remainder(origin[2] - pose[2], math.tau)) <= math.radians(15)):
                counts.setdefault(choice, Counter())[reason] += 1
    return {choice: dict(summary) for choice, summary in counts.items()}


def detour_events(events, current):
    """Only the chosen arm has feedback. Do not export IDs, coordinates or raw model messages."""
    records = []
    item = None
    for e in events[-16:]:
        status = e.get("status")
        if status == "REQUESTED":
            options = {}
            for direction in DETOURS:
                values = e.get("options",{}).get(direction)
                if isinstance(values,dict):
                    options[direction] = {
                        k:round(values[k],2) for k in ("width_m","remaining_m","turn_deg")
                        if type(values.get(k)) in (int,float) and abs(values[k]) <= 180}
            item = dict(options=options,policy="UNKNOWN")
            recheck = [key for key in DETOURS if key in e.get("recheck", ())]
            if recheck:
                item["recheck"] = recheck
            records.append(item)
        elif item is not None:
            key = e.get("choice")
            digest = e.get("skill_digest")
            if digest:
                item["policy"] = "CURRENT" if digest==current else "OTHER"
            requested = key in item.get("recheck", ()) and (
                status=="REJECTED_BY_SCAN" or isinstance(e.get("verified"),dict))
            if status in ("SELECTED","REJECTED_BY_SCAN") and (key in item["options"] or requested):
                item.update(action=key,review=status)
                if status=="SELECTED":
                    continue
            elif status in ("HOLD","STALE","UNAVAILABLE"):
                item["action"] = status
            elif (status=="FEEDBACK" and item.get("review")=="SELECTED" and key==item.get("action")
                  and e.get("reason") in ("REACHED","TIMEOUT","SCAN_BLOCKED","INTERRUPTED",*BLOCKED)):
                item["feedback"] = e["reason"]
            item = None
    return records


def _fact(summary):
    m = summary.get("mission78") or {}
    if (summary.get("preview") is not False or m.get("kind") != "station"
            or m.get("operation") != "visit" or m.get("station") not in POINT_GOALS):
        return None
    plans = summary.get("plans") or {}
    frames = {k: plans[k] for k in BLOCKED if type(plans.get(k)) is int and plans[k] > 0}
    outcome = m.get("outcome")
    fact = dict(outcome=outcome if outcome in OUTCOMES else "OTHER", room=room_evidence(m),
                issues=[k for k in BLOCKED if k in frames or m.get("phase") == k],
                frames=frames, detours=list(_feedback(m.get("advice85") or [])))
    # Keep controller frame counts and accepted task decisions separate from
    # measured, pose-linked outcomes. A command alone does not prove success.
    if "task_decisions85" in m:  # Keep the exact, reproducible facts of pre-loop summaries.
        fact["recovery_actions"]={k:plans[k] for k in ("SIDESTEP","BACKUP","STATION_REPLAN","RELOCALIZING")
                                  if type(plans.get(k)) is int and 0<plans[k]<=10**8}
        fact["restored"]=sum(1 for e in (m.get("recovery85") or []) if isinstance(e,dict)
                             and e.get("status")=="RESTORED")
        fact["task_choices"]=dict(Counter(e["choice"] for e in (m.get("task_decisions85") or [])
            if isinstance(e,dict) and e.get("state")=="ACCEPTED" and
            e.get("choice") in ("REPLAN","RELOCALIZE","WAIT","STOP","DEFER",
                                "EXIT_LEFT","EXIT_CENTER","EXIT_RIGHT")))
    digest = m.get("advice_skill")
    if isinstance(digest,str) and re.fullmatch("[0-9a-f]{64}",digest):
        requests = detour_events(m.get("advice85") or [],digest)
        current = [r for r in requests if r["policy"]=="CURRENT"]
        fact["skill_usage"] = dict(digest=digest,requests=len(requests),
            selected=sum(r.get("review")=="SELECTED" for r in current),
            held=sum(r.get("action")=="HOLD" for r in current),
            rejected_by_scan=sum(r.get("review")=="REJECTED_BY_SCAN" for r in current),
            feedback=dict(Counter(r["feedback"] for r in current if "feedback" in r)))
        audit=m.get("advice_usage85")
        if isinstance(audit,dict) and all(isinstance(audit.get(k),dict) for k in ("events","blocked_frames")):
            fact["skill_usage"]["audit"]={
                k:{name:n for name,n in audit[k].items() if name in allowed and type(n) is int and 0<n<=10**8}
                for k,allowed in (("events",ADVICE_EVENTS),("blocked_frames",ADVICE_GATES))}
    return fact


def _links(result):
    parts = result.get("revision", "").split(" / ")
    if len(parts) != 3 or parts[2] != "定点巡检" or not re.fullmatch("[0-9a-f]{64}", parts[1]):
        return
    revision, snapshot, _ = parts
    for zone, row in result["zones"].items():
        visits = (row.get("visit") or {}).get("visits") or []
        if not visits or zone not in ZONE_NAMES:
            continue
        m = visits[-1]
        if m.get("station") != zone + "-C" or m.get("revision") != revision:
            continue
        check = row.get("status")
        if check not in CHECKS:
            continue
        count = row.get("count")
        if (check not in ("OK", "MISMATCH") or zone == "MEETING"
                or type(count) is not int or count < 0):
            count = None
        yield m, snapshot, check, count
    home = result.get("return_home") or {}
    if home.get("station") == "HOME" and home.get("revision") == revision and _pose(home.get("goal")):
        yield home, snapshot + "." + fingerprint(home["goal"]), None, None


class Memory:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS visits (
                run TEXT PRIMARY KEY, revision TEXT NOT NULL, station TEXT NOT NULL,
                snapshot TEXT, fact TEXT NOT NULL, inspection TEXT, quantity INTEGER)""")
            db.execute("CREATE INDEX IF NOT EXISTS location ON visits(revision, snapshot, station)")

    @staticmethod
    def save(db, token, summary, snapshot=None):
        fact = _fact(summary)
        if fact is None:
            return False
        m = summary["mission78"]
        if not re.fullmatch("[0-9a-f]{32}", token) or not re.fullmatch("[0-9a-f]{64}", m["revision"]):
            raise ValueError("无效实验或地图编号")
        cursor = db.execute("""INSERT INTO visits(run,revision,station,snapshot,fact)
                            VALUES(?,?,?,?,?) ON CONFLICT(run) DO NOTHING""",
                            (token, m["revision"], m["station"], snapshot, json.dumps(fact, allow_nan=False)))
        return bool(cursor.rowcount)

    @staticmethod
    def attach(db, result):
        for m, snapshot, check, count in _links(result):
            db.execute("""UPDATE visits SET snapshot=?,inspection=?,quantity=?
                       WHERE run=? AND revision=? AND station=? AND (snapshot IS NULL OR snapshot=?)
                       AND json_extract(fact,'$.outcome')=?""",
                       (snapshot, check, count, m.get("run_id"), m["revision"], m["station"], snapshot, m.get("outcome")))

    def learn(self, runs, reports=None):
        if not runs.is_dir() or (reports is not None and not reports.is_dir()):
            raise ValueError("实验或巡检目录不存在")
        new = bad = 0
        with closing(sqlite3.connect(self.path)) as db, db:
            for path in sorted(runs.glob("AS2_R6*_mission_*/report/summary.json")):
                try:
                    token = path.parents[1].name.rsplit("_", 1)[-1]
                    new += self.save(db, token, json.loads(path.read_text(encoding="utf-8")))
                except (ValueError, OSError, TypeError, KeyError, AttributeError, OverflowError):
                    bad += 1
            if reports is not None:
                for path in sorted(reports.glob("visit_*/result.json")):
                    try:
                        self.attach(db, json.loads(path.read_text(encoding="utf-8")))
                    except (ValueError, OSError, TypeError, KeyError, AttributeError, sqlite3.Error):
                        bad += 1
            total, matched = db.execute("SELECT count(*),count(snapshot) FROM visits").fetchone()
        return dict(new=new, total=total, matched=matched, unmatched=total-matched, unreadable=bad)

    def records(self, atlas, zone):
        """Local lookup with run identity. Never include the identity in a model payload."""
        if atlas is None or zone not in ZONES:
            raise ValueError("需要本机巡检图和有效的站点编号")
        semantic = json.loads((atlas/"semantic.json").read_text(encoding="utf-8"))
        revision = semantic["revision"]
        snapshot = fingerprint(semantic)
        station = zone + "-C"
        if zone == "HOME":
            home = json.loads((atlas/"home99.json").read_text(encoding="utf-8"))
            snapshot += "." + fingerprint(home["pose"])
            station = "HOME"
        with closing(sqlite3.connect(self.path)) as db:
            for token, fact, check, count in db.execute(
                    "SELECT run,fact,inspection,quantity FROM visits WHERE revision=? AND snapshot=? AND station=? ORDER BY run",
                    (revision, snapshot, station)):
                yield token, json.loads(fact), check, count

    def history(self, atlas, zone):
        return [entry for _, fact, _, _ in self.records(atlas, zone) for entry in fact["detours"]]

    def skill_usage(self, atlas, zone, digest):
        totals = dict(loaded_visits=0,requests=0,selected=0,held=0,rejected_by_scan=0)
        feedback = Counter()
        frames,events = Counter(),Counter()
        audited = 0
        for _,fact,_,_ in self.records(atlas,zone):
            usage = fact.get("skill_usage",{})
            if usage.get("digest") == digest:
                totals["loaded_visits"] += 1
                for name in ("requests","selected","held","rejected_by_scan"):
                    totals[name] += usage[name]
                feedback.update(usage["feedback"])
                if "audit" in usage:
                    audited += 1
                    events.update(usage["audit"]["events"])
                    frames.update(usage["audit"]["blocked_frames"])
        if audited:
            totals["audit"]=dict(visits=audited,events=dict(events),blocked_frames=dict(frames))
        return dict(**totals,feedback=dict(feedback))

    def recall(self, atlas, zone):
        return self.summarize(zone, self.records(atlas, zone))

    @staticmethod
    def summarize(zone, records):
        groups = {k: Counter() for k in ("outcomes", "issues", "frames", "checks", "counts", "room",
                                       "detours", "recovery_frames", "task_choices")}
        restored=0
        for _, fact, check, count in records:
            groups["outcomes"][fact["outcome"]] += 1
            groups["issues"].update(fact["issues"])
            groups["frames"].update(fact["frames"])
            groups["recovery_frames"].update(fact.get("recovery_actions",{}))
            groups["task_choices"].update(fact.get("task_choices",{}))
            restored+=fact.get("restored",0)
            if check:
                groups["checks"][check] += 1
            if count is not None:
                groups["counts"][str(count)] += 1
            if fact["room"]:
                groups["room"][fact["room"]] += 1
            for _, _, reason in fact["detours"]:
                groups["detours"][reason] += 1
        return dict(zone=zone, visits=sum(groups["outcomes"].values()),restored=restored,
                    **{key: dict(value) for key, value in groups.items()})


def _active(operation, default=None):
    """Only the local Agent writes real feedback. A broken index must not halt navigation."""
    from as2_agent.agent.harness import _running
    current = _running.get()
    if current:
        store, key = current
        try:
            if store.get(key)["mode"] == "live":
                return operation(Memory(store.path))
        except (OSError, ValueError, KeyError, AttributeError, TypeError, sqlite3.Error, OverflowError) as exc:
            print("经验库不可用，本轮仍使用本地观测。", type(exc).__name__, flush=True)
    return default


def record_visit(summary, data, goal=None):
    def save(memory):
        m = summary["mission78"]
        if m["revision"] != data["revision"]:
            return
        snapshot = fingerprint(data)
        if m["station"] == "HOME":
            snapshot = snapshot + "." + fingerprint(goal) if _pose(goal) else None
        with closing(sqlite3.connect(memory.path)) as db, db:
            memory.save(db, m["run_id"], summary, snapshot)
    _active(save)


def record_results(result):
    def attach(memory):
        with closing(sqlite3.connect(memory.path)) as db, db:
            memory.attach(db, result)
    _active(attach)


def station_history(atlas, station):
    zone = station.removesuffix("-C") if station != "HOME" else station

    def load(memory):
        stats = memory.recall(atlas, zone)
        if stats["visits"]:
            print(f'{zone} 同版站位历史访问 {stats["visits"]} 次，定位失败 '
                  f'{stats["outcomes"].get("LOCALIZATION_LOST", 0)} 次，'
                  f'已记录绕行反馈 {sum(stats["detours"].values())} 次。', flush=True)
        return memory.history(atlas, zone)
    return _active(load, [])
