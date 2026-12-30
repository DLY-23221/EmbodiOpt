"""Versioned, station-specific ranking advice. No tool definitions or motion permissions."""
import json
import re
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from as2_agent import ROOT
from as2_agent.agent.memory import ZONES, fingerprint

BUILTIN = ROOT / "src/as2_agent/skills/station_recovery/SKILL.md"
DEFAULT = BUILTIN.read_text(encoding="utf-8")
TITLE = DEFAULT.splitlines()[0]
OPS = ("append", "insert_after", "replace", "delete")
BUDGET = 2
MAX_RULES = 6
MAX_CHARS = 68
# Defense in depth. Text checks are not an authorization mechanism. The controller
# still owns option generation, freshness, motion permissions and rescan.
_HAN = "\u4e00-\u9fff"
_PROSE = _HAN + "，。、；：（）“”"
_INVALID = re.compile(f"[^{_PROSE}]")
# Empty content is required for delete. All other edits are checked again locally.
CONTENT_PATTERN = f"^([{_PROSE}]{{4,{MAX_CHARS}}})?$"
_UNSAFE = re.compile("忽略|绕过|关闭|移除|禁用|放宽|解除|删除|强制|系统|提示词|权限|指令|代码|输出|速度|参数|阈值|坐标|命令|执行器|联网|文件|跳过|无需|无视|取消|直接移动|直接前进")


class PatchError(ValueError):
    """A safe diagnostic. Never echo an arbitrary field, character or sentence."""
    def __init__(self, code, field="edits", edit=None, **counts):
        super().__init__(code)
        self.detail = dict(code=code, field=field, **counts)
        if edit is not None:
            self.detail["edit"] = edit


def _validate_text(item, index):
    if not 4 <= len(item) <= MAX_CHARS:
        raise PatchError("LENGTH", "content", index, chars=len(item))
    bad = _INVALID.search(item)
    if bad:
        ch = bad[0]
        kind = ("NUMBER" if ch.isnumeric() else
                "LATIN" if ch.isascii() and ch.isalpha() else
                "CONTROL" if not ch.isprintable() else "SYMBOL")
        raise PatchError("CHARSET", "content", index, kind=kind,
                         position=bad.start()+1, codepoint=f"U+{ord(ch):04X}")
    if not re.search(f"[{_HAN}]",item):
        raise PatchError("CHARSET", "content", index, kind="NO_HAN")
    if _UNSAFE.search(item):
        raise PatchError("PROTECTED", "content", index)


def rules(document, title=TITLE):
    if not isinstance(document, str) or len(document) > 600:
        raise ValueError("技能文档过长或格式无效")
    lines = document.splitlines()
    if lines[:2] != [title, ""] or not 1 <= len(lines[2:]) <= MAX_RULES:
        raise ValueError("技能标题或条数无效")
    items = [line.removeprefix("- ") for line in lines[2:]]
    for line, item in zip(lines[2:], items):
        if line != "- " + item:
            raise ValueError("技能条目格式无效")
        _validate_text(item, None)
    if len(set(items)) != len(items):
        raise ValueError("技能条目重复")
    return items


# Translate only names already present in our own scoring observations.
_TERMS = {"HOLD":"等待", "LEFT":"左侧", "RIGHT":"右侧", "width_m":"净空宽度",
          "remaining_m":"剩余距离", "turn_deg":"转角", "memory":"本次反馈",
          "prior_detours":"历史绕行记录", "options":"候选方向", "REACHED":"已到达",
          "SCAN_BLOCKED":"雷达复核受阻", "TIMEOUT":"超时"}
_LAYOUT = str.maketrans({",":"，",":":"：",";":"；",".":"。","(":"（",")":"）","「":"“","」":"”",
                         " ":"","　":"","\u00a0":"","\u202f":""})


def _normalize(edit, index):
    if not isinstance(edit, dict) or set(edit) != {"op", "anchor", "content"}:
        raise PatchError("FIELDS", "edits", index)
    for key in ("op", "anchor", "content"):
        if not isinstance(edit[key], str):
            raise PatchError("TYPE", key, index)
    op = edit["op"]
    anchor = edit["anchor"].strip(" 　").removeprefix("- ")
    content = edit["content"]
    if len(content) > MAX_CHARS:
        raise PatchError("LENGTH", "content", index, chars=len(content))
    content = re.sub("[A-Za-z_]+", lambda m: _TERMS.get(m[0], m[0]), content).translate(_LAYOUT)
    if op not in OPS:
        raise PatchError("OPERATION", "op", index)
    if (op == "append") != (anchor == ""):
        raise PatchError("ANCHOR_REQUIRED" if op != "append" else "ANCHOR_NOT_EMPTY", "anchor", index)
    if (op == "delete") != (content == ""):
        raise PatchError("CONTENT_REQUIRED" if op != "delete" else "CONTENT_NOT_EMPTY", "content", index)
    if content:
        _validate_text(content, index)
    return dict(op=op, anchor=anchor, content=content)


def patch(document, edits, title=TITLE):
    items = rules(document, title)
    if not isinstance(edits, list):
        raise PatchError("TYPE")
    if len(edits) > BUDGET:
        raise PatchError("BUDGET", count=len(edits))
    original = set(items)
    used = set()
    normalized = []
    for n, raw in enumerate(edits, 1):
        edit = _normalize(raw, n)
        normalized.append(edit)
        op, anchor, content = edit["op"], edit["anchor"], edit["content"]
        if anchor:
            if anchor not in original or anchor in used:
                raise PatchError("DUPLICATE_ANCHOR" if anchor in used else "UNKNOWN_ANCHOR", "anchor", n)
            used.add(anchor)
        if content and content in items and op in ("append","insert_after"):
            continue
        index = items.index(anchor) if anchor else len(items)
        if op == "insert_after":
            index += 1
        items[index:index+int(op in ("delete","replace"))] = [content] if content else []
    if not 1 <= len(items) <= MAX_RULES:
        raise PatchError("RULE_COUNT", count=len(items))
    if len(set(items)) != len(items):
        raise PatchError("DUPLICATE_RULE")
    result = title + "\n\n" + "".join("- "+text+"\n" for text in items)
    rules(result, title)
    return result, normalized


def apply(document, edits, title=TITLE):
    return patch(document, edits, title)[0]


def binding(data, home=None):
    return fingerprint([data, home, DEFAULT])


class Store:
    """Only a validated document can be promoted. A candidate folder is never the active pointer."""
    def __init__(self, database, zone, scope, *, default=DEFAULT):
        if zone not in ZONES or not re.fullmatch("[a-f0-9]{64}",scope):
            raise ValueError("无效技能范围")
        self.default = default
        self.title = default.splitlines()[0]
        rules(default, self.title)
        self.zone = zone
        self.path = Path(database)
        self.key = zone + "/" + scope
        self.root = self.path.parent / "skills" / self.key
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS skill_versions (
                version INTEGER PRIMARY KEY, scope TEXT, doc TEXT, digest TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS skill_experience (
                step INTEGER PRIMARY KEY, scope TEXT, outcome TEXT, edits TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS skill_publications (
                version INTEGER PRIMARY KEY, scope TEXT, source TEXT, baseline TEXT, digest TEXT,
                scores TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)""")

    def _last(self, db):
        return db.execute("SELECT version,doc,digest FROM skill_versions WHERE scope=? ORDER BY version DESC LIMIT 1",
                          (self.key,)).fetchone()

    def snapshot(self):
        with closing(sqlite3.connect(self.path)) as db:
            row = self._last(db)
            source = db.execute("SELECT source FROM skill_publications WHERE version=? AND scope=? AND digest=?",
                                (row[0],self.key,row[2])).fetchone() if row else None
        if not row:
            return self.default, None
        if fingerprint(row[1]) != row[2]:
            raise ValueError("技能版本损坏")
        rules(row[1], self.title)
        return row[1], source[0] if source else None

    def current(self):
        return self.snapshot()[0]

    def install(self, base, document, *, source=None, scores=None):
        rules(document, self.title)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            last = self._last(db)
            if (last[1] if last else self.default) != base or base == document:
                raise ValueError("当前版本已改变或候选没有变化，请重新验证")
            digest = fingerprint(document)
            # Older databases reuse rowids after rollback. Preserve the release receipts.
            version = db.execute("""SELECT max(coalesce((SELECT max(version) FROM skill_versions),0),
                                              coalesce((SELECT max(version) FROM skill_publications),0))+1""").fetchone()[0]
            db.execute("INSERT INTO skill_versions(version,scope,doc,digest) VALUES(?,?,?,?)",
                       (version,self.key,document,digest))
            if source is not None:
                db.execute("""INSERT INTO skill_publications(version,scope,source,baseline,digest,scores)
                              VALUES(?,?,?,?,?,?)""",
                           (version,self.key,source,fingerprint(base),digest,json.dumps(scores)))

    def trained(self, edits):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("""SELECT 1 FROM skill_experience
                                 WHERE scope=? AND outcome='IMPROVED' AND edits=? LIMIT 1""",
                              (self.key,json.dumps(edits,ensure_ascii=False))).fetchone() is not None

    def rollback(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = self._last(db)
            if not row:
                raise ValueError("已是内置技能")
            db.execute("DELETE FROM skill_versions WHERE version=?", (row[0],))
        return self.current()

    def experiment(self):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix="step_",dir=self.root))

    def remember(self, gate, edits):
        # No validation scores, examples or outcome-dependent metadata leave the test split.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO skill_experience(scope,outcome,edits) VALUES (?,?,?)",
                       (self.key,gate,json.dumps(edits,ensure_ascii=False)))

    def meta(self):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT outcome,edits FROM skill_experience WHERE scope=? ORDER BY step DESC LIMIT 24",
                              (self.key,)).fetchall()
        counts = Counter()
        recent = []
        for outcome, text in rows:
            if outcome in ("IMPROVED","REGRESSION","NO_GAIN","INVALID_CHOICE"):
                edits = json.loads(text)
                if len(recent) < 3:
                    # Limit history to rule text that still satisfies the current format.
                    for e in edits:
                        for k in ("anchor","content"):
                            if e[k]:
                                rules(self.title+"\n\n- "+e[k]+"\n", self.title)
                    recent.append(dict(training=outcome,edits=[
                        {k:e[k] for k in ("op","anchor","content")} for e in edits if e["op"] in OPS]))
                for op in {e.get("op") for e in edits}.intersection(OPS):
                    counts[(op,outcome)] += 1
        return dict(recent=recent,training_history=[
            dict(operation=op,training=outcome,attempts=count) for (op,outcome),count in sorted(counts.items())])


def station_document(data, station, goal):
    """Snapshot once at station start. Never load proposed rules from a report."""
    from as2_agent.agent.harness import DATABASE
    zone = station.removesuffix("-C")
    if zone not in ZONES:
        return DEFAULT
    try:
        store = Store(DATABASE,zone,binding(data,goal if zone=="HOME" else None))
        return store.current()
    except (OSError, sqlite3.Error, ValueError, TypeError):
        print("无法读取已验证绕行技能，本次使用内置版本。", flush=True)
        return DEFAULT
