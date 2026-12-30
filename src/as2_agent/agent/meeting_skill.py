"""Offline evaluation of one visual subtask. Only categorical training results may leave the host."""
import hashlib
import json
import sqlite3
import sys
from contextlib import redirect_stdout
from pathlib import Path

from as2_agent.agent import recovery_skill as skill, skill_evolution as evolution
from as2_agent.agent.memory import fingerprint
from as2_agent.agent.tools import unique_fields
from as2_agent.inspection import seat85


def binding(data):
    return fingerprint(["meeting_inspection", data, seat85.DEFAULT])


def store(database, data):
    Path(database).parent.mkdir(parents=True, exist_ok=True)
    return skill.Store(database, "MEETING", binding(data), default=seat85.DEFAULT)


def active(data):
    from as2_agent.agent.harness import DATABASE
    if not data or not DATABASE.is_file():
        return seat85.DEFAULT
    try:
        return store(DATABASE, data).current()
    except (ValueError, OSError, sqlite3.Error):
        print("无法核实已发布的座位复核技能，使用内置版本。", file=sys.stderr)
        return seat85.DEFAULT


class SeatEvaluation:
    name = "meeting_inspection"
    scope = "LOCAL_SEAT_CROPS"

    def __init__(self, manifest):
        from PIL import Image
        import numpy as np

        path = Path(manifest).resolve(strict=True)
        rows = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
        if not isinstance(rows, list) or not 1 <= len(rows) <= 96:
            raise ValueError("请提供一至九十六组人工标注的座位样本")
        groups = {"train": [], "validation": []}
        visits, seen, identity = {}, set(), []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"split","visit","images","expected"}:
                raise ValueError("每组需包含 split、visit、images 和 expected")
            split, visit, images, label = (row[k] for k in ("split","visit","images","expected"))
            if (split not in ("train","validation") or not isinstance(visit,str) or not visit.strip()
                    or label not in seat85.LABELS or not isinstance(images,list) or not 1 <= len(images) <= 3):
                raise ValueError("请填写访问编号、分组、人工标签及一至三张本地裁剪图")
            if visits.setdefault(visit,split) != split:
                raise ValueError("同一次巡检不可跨训练和验证分组")
            crops, hashes = [], []
            for name in images:
                if not isinstance(name,str) or Path(name).is_absolute():
                    raise ValueError("仅允许清单目录下的相对图片路径")
                src = (path.parent/name).resolve(strict=True)
                if not src.is_relative_to(path.parent) or not src.is_file():
                    raise ValueError("图片不在样本目录内")
                with Image.open(src, formats=["PNG","JPEG"]) as image:
                    if image.width*image.height>4_000_000 or min(image.size)<16:
                        raise ValueError("复核图片尺寸无效")
                    view = image.convert("RGB")
                    view.thumbnail((960,640))
                    digest = hashlib.sha256(view.tobytes()).hexdigest()
                    if digest in seen:
                        raise ValueError("发现重复图片，请按访问分组并去重")
                    seen.add(digest)
                    hashes.append(digest)
                    crops.append(np.asarray(view)[:,:,::-1])
            groups[split].append((crops,label))
            identity.append([visit,split,label,hashes])
        if any(set(seat85.LABELS) != {y for _,y in group} for group in groups.values()):
            raise ValueError("训练和独立验证均需覆盖真人、空椅或衣物、看不清三类样本")
        self.cases = groups["train"], groups["validation"]
        self.digest = fingerprint(identity)
        self.training_visits = sum(v=="train" for v in visits.values())

    @staticmethod
    def evaluate(model, cases, document):
        try:
            with redirect_stdout(sys.stderr):
                return [seat85.verdict(model,crops,document) for crops,_ in cases]
        except Exception as exc:
            raise evolution.LocalFailure(type(exc).__name__) from None

    @staticmethod
    def compare(cases, old, new):
        rows = evolution.compare(cases,old,new)
        for (_,expected),row in zip(cases,rows,strict=True):
            if expected!="EMPTY_SEAT" and row["new"]=="EMPTY_SEAT":
                # Even a previously wrong answer changing from unsure to
                # empty is unacceptable for a labelled person.
                row.update(unsafe_empty=True,change="REGRESSION")
        return rows


def optimize(current, manifest, *, cloud=False, reflect=False, promote=False, ref=None,
             model=None, transport=None, scope=None):
    if not manifest or ((reflect or promote) and not cloud) or (ref and cloud):
        raise ValueError("视觉对照需要 --cases。二次反思或立即发布还需 --cloud")
    evaluation = SeatEvaluation(manifest)
    if ref:
        return evolution.promote_from(current, ref, model=model, scope=scope, evaluation=evaluation)
    train, test = evaluation.cases
    base = current.current()
    folder = current.experiment()
    (folder/"baseline.md").write_text(base, encoding="utf-8")
    summary = dict(skill=evaluation.name, zone="MEETING", applied=False, scope=evaluation.scope,
                   dataset_digest=evaluation.digest, training_visits=evaluation.training_visits,
                   training_cases=len(train), reserved_cases=len(test), validation_gate="NOT_RUN",
                   rounds=[], report=str(folder/"report.json"))
    # Never serialize cases, paths, images, visit IDs, held-out results or free-form model output.
    context = dict(skill=evaluation.name, current_skill=base, step_buffer=[], meta_skill=current.meta(),
                   task="复核疑似行人座位，区分真人、空座或搭放衣物、无法确认。",
                   target=dict(model="Qwen3.5-4B", actions=list(seat85.LABELS)),
                   budget=dict(edits=skill.BUDGET,operations=list(skill.OPS),rules=skill.MAX_RULES,
                               chars_per_rule=skill.MAX_CHARS),
                   policy_probes=[dict(frames=len(crops),expected=y) for crops,y in train])
    return evolution.run(current,base,folder,context,summary,train,test,model,transport,
                         cloud,reflect,promote,evaluation)


def command(args, atlas, database):
    if args.zone!="MEETING" or atlas is None or args.runs:
        raise ValueError("--vision 仅支持 MEETING，需指定巡检图，样本使用 --cases")
    def data():
        return json.loads((atlas/"semantic.json").read_text(encoding="utf-8"))
    current = store(database,data())
    if args.status or args.rollback:
        if args.reflect or args.promote or args.cases:
            raise ValueError("查询或回滚无需评测选项")
        if args.rollback:
            current.rollback()
        document, source = current.snapshot()
        return dict(skill=SeatEvaluation.name,zone="MEETING",status="ROLLED_BACK" if args.rollback else "CURRENT",
                    current_skill=document,active_digest=fingerprint(document),published_from=source)
    return optimize(current,args.cases,cloud=args.cloud,reflect=args.reflect,promote=args.promote,
                    ref=args.promote_from,scope=lambda:binding(data()))
