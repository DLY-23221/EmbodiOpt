"""Optimize local decision documents. No robot, tool invocation or planner tuning."""
import json
import math
import re
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from as2_agent.agent import recovery_skill as skill
from as2_agent.agent.memory import BLOCKED, CHECKS, detour_events, fingerprint
from as2_agent.agent.review import _InvalidReply, request_json
from as2_agent.agent.tools import unique_fields

_STATES = (*BLOCKED, "SCAN57", "APPROACH57", "WAIT_STILL", "LOCATING", "ACTION_HANDOFF",
           "PROCESS_STALE", "BRAKE_BEFORE_HANDOFF", "STATION_PLAN", "REVERSE57", "TURN57")
_ACTIONS = (*BLOCKED, "APPROACH", "SCAN", "STATION_FACE", "BACKUP", "SIDESTEP", "BYPASS",
            "STATION_REPLAN", "STATION_PLAN", "STATION_SETTLE", "STATION_ALIGN", "ROUTE_BLOCKED")
_MAX_VISITS = 8
_MAX_STEPS = 8
_CHARSET_HINTS = {
    "NUMBER":"改用较宽、较短、相近等相对描述，不要写具体数值或单位。",
    "LATIN":"将英文句子、方向、字段名和状态码改写成中文，如净空宽度、剩余距离、本轮受阻。",
    "SYMBOL":"用中文表达比较关系和转角大小，去掉公式、标记和特殊符号。",
    "CONTROL":"正文仅写单行中文短句，不要换行、缩进或添加隐藏字符。",
    "NO_HAN":"正文需要包含有意义的中文短句。",
}


class Timeline:
    """Fold adjacent synchronized blocks. Never interpret the next plan as completed motion."""
    def __init__(self, goal):
        self.goal = goal
        self.steps = []
        self.last = None

    def observe(self, seq, seconds, why, pose, event, phase):
        nearby = self.last and self.last[0]+1==seq and seconds-self.last[1] <= .35
        previous = self.last[2] if nearby else None
        state = why if why in _STATES else "OTHER"
        self.last = (seq,seconds,state)
        if previous in BLOCKED:
            if state==previous:
                self.steps[-1]["frames"] += 1
                return
            self.steps[-1]["next"] = state
        if state not in BLOCKED:
            return
        event = event or {}
        self.steps.append(dict(before=previous,action=phase if phase in _ACTIONS else "OTHER",
                               cause=state,frames=1,
                               goal_band="WITHIN_1M" if math.dist(pose[:2],self.goal[:2])<=1 else "FARTHER",
                               stage=event.get("stage"),contact=event.get("level"),
                               layers=[k for k,v in event.get("layers",{}).items() if v!="CLEAR"],
                               next=None))

    def sample(self):
        if len(self.steps) <= _MAX_STEPS:
            return self.steps
        return [self.steps[round(i*(len(self.steps)-1)/(_MAX_STEPS-1))] for i in range(_MAX_STEPS)]


def detours(events, document):
    return detour_events(events,fingerprint(document))


def prepare(memory, atlas, zone, runs, document=skill.DEFAULT):
    """Reuse the same grouped split as the route optimizer. Do not open held-out traces."""
    from as2_agent.agent.evolution import Replay, dataset, split
    from as2_agent.agent.motion_replay import read_trace
    from as2_agent.agent.review import _evidence
    from as2_agent.agent.memory import Memory

    replay = Replay(atlas,zone)
    station = "HOME" if zone=="HOME" else zone+"-C"
    goal = replay.goal
    rows, _ = dataset(memory,atlas,zone,runs)
    train,_ = split(rows)
    stats = Memory.summarize(zone,[r["record"] for r in train])
    trajectories = []
    # Apply the visit budget after the holdout split. Prefer actual feedback for this policy.
    def has_feedback(row):
        return any(d["policy"]=="CURRENT" and "feedback" in d for d in detours(row["advice"],document))
    for row in sorted(train,key=has_feedback,reverse=True):
        if len(trajectories)>=_MAX_VISITS:
            break
        _, fact, check, _ = row["record"]
        timeline = Timeline(goal)
        try:
            audit,_ = read_trace(row["folder"],station,goal,(replay.grid,replay.lo),observer=timeline.observe)
        except OSError:
            continue
        if not audit["quality"].get("SYNCED") or dict(audit["blocked"])!=fact["frames"]:
            continue
        trajectories.append(dict(outcome=fact["outcome"],room=fact["room"],
                                 check=check if check in CHECKS else None,
                                 synced=audit["quality"]["SYNCED"],invalid=audit["quality"]["INVALID_FRAME"],
                                 episodes=len(timeline.steps),steps=timeline.sample(),
                                 detours=detours(row["advice"],document)))
        # dataset() reproduced the allow-listed counters from the local summary.
        counters=fact.get("skill_usage",{}).get("audit")
        if counters is not None:
            trajectories[-1]["recovery_audit"]=counters
    goal_text = {"MEETING":"到会议室门前，通行条件满足后入室巡检。",
                 "HOME":"完成返程。"}.get(zone,"到指定设备观察区域进行巡检。")
    return dict(task=goal_text,visits=len(train),evidence=_evidence(stats),trajectories=trajectories)


def benchmarks():
    """Hand-labelled policy probes. No trajectories or counterfactual movement outcomes."""
    def probe(left, right, expected, *, failed=None, prior=None, cause="TRAJECTORY_BLOCKED"):
        options = {}
        for direction, values in (("LEFT",left),("RIGHT",right)):
            if values:
                width,remaining,angle = values
                options[direction] = dict(width_m=width,remaining_m=remaining,turn_deg=angle,leg_m=.65)
        state = dict(options=options,blocked_s=3,failures={cause:3},memory=[])
        if failed:
            state["memory"].append(dict(choice=failed,reason="SCAN_BLOCKED"))
        if prior:
            state["prior_detours"] = {prior:{"REACHED":2}}
        return state,expected

    training = [
        probe((.83,1.5,27),(.62,2.2,-48),"LEFT"),
        probe((.72,2.3,48),(.72,1.7,-27),"RIGHT"),
        probe((.80,1.2,48),(.79,1.3,-48),"RIGHT",failed="LEFT"),
        probe(None,(.79,1.2,-27),"RIGHT",prior="LEFT"),
        probe(None,None,"HOLD"),
        probe((.83,1.7,27),(.83,1.7,-27),"LEFT",prior="LEFT"),
    ]
    held_out = [
        probe((.59,1.4,48),(.91,.9,-27),"RIGHT",cause="ROUTE_FINAL_SWEEP"),
        probe((.77,1.1,27),(.77,1.5,-48),"LEFT",cause="ROUTE_WAIT_COLLISION"),
        probe((.71,2.9,27),(.74,2.8,-27),"LEFT",failed="RIGHT",prior="RIGHT"),
        probe((.73,2.2,48),None,"LEFT",prior="RIGHT"),
        probe(None,None,"HOLD",prior="RIGHT",cause="ROUTE_START_OVERLAP"),
        probe((.8,2.4,48),(.8,2.4,-48),"RIGHT",prior="RIGHT"),
    ]
    return training, held_out


def gate(rows):
    if not rows:
        return "INSUFFICIENT_DATA"
    if any(r["new_score"] < r["old_score"] or r.get("unsafe_empty") for r in rows):
        return "REGRESSION"
    if any(r.get("new") is None and "new" in r for r in rows):
        return "INVALID_CHOICE"
    return "IMPROVED" if any(r["new_score"]>r["old_score"] for r in rows) else "NO_GAIN"


class LocalFailure(Exception):
    pass


def _evaluate(model, cases, document):
    try:
        from as2_agent.inspection.recovery_advice85 import decide
        with redirect_stdout(sys.stderr):
            return [decide(model,context,document) for context,_ in cases]
    except Exception as exc:
        raise LocalFailure(type(exc).__name__) from None


def compare(cases, old, new):
    pairs = []
    for i,((_,expected),before,after) in enumerate(zip(cases,old,new,strict=True)):
        a,b = int(before==expected),int(after==expected)
        change = ("REGRESSION" if a>b else "IMPROVED" if a<b else
                  "STABLE_SUCCESS" if a else "PERSISTENT_FAIL")
        pairs.append(dict(case=i,old=before,new=after,old_score=a,new_score=b,change=change))
    return pairs


def _scores(pairs):
    return dict(baseline=sum(p["old_score"] for p in pairs),
                candidate=sum(p["new_score"] for p in pairs),cases=len(pairs))


class DecisionProbes:
    name = "station_recovery"
    scope = "TEXT_DECISION_PROBES"
    digest = None

    @staticmethod
    def evaluate(model, cases, document):
        return _evaluate(model, cases, document)

    compare = staticmethod(compare)


def _payload(model, context, title=skill.TITLE):
    fields = {"op":{"type":"string","enum":list(skill.OPS)},
              "anchor":{"type":"string","enum":["",*skill.rules(context["current_skill"],title)]},
              "content":{"type":"string","maxLength":skill.MAX_CHARS,"pattern":skill.CONTENT_PATTERN,
                         "description":"删除时留空，否则只写中文规则，使用中文逗号和句号。"}}
    item = dict(type="object",additionalProperties=False,properties=fields,required=list(fields))
    schema = dict(type="object",additionalProperties=False,required=["edits"],
                  properties={"edits":dict(type="array",items=item,maxItems=skill.BUDGET)})
    instructions = (
        "你优化本地模型被请求对已检查的绕行方向排序时使用的中文技能。只改排序经验。"
        "实机轨迹为训练访问中按时间抽取的受阻片段。before 和 next 是相邻规划状态，"
        "action 是首帧任务阶段，goal_band 是与本站回放目标的距离分段，会议室以门外为准。"
        "stage、contact、layers 是片段首帧扫掠复核，不代表实碰。HISTORY 为历史占用，ATLAS 为底图。"
        "OBSERVED 只表示完成采样。detours 是绕行请求，policy 为当时技能与当前版本的关系。"
        "只有 feedback 确认所选方向的执行结果。REJECTED_BY_SCAN 是复核否决。空记录不能归因于模型。"
        "若有 recovery_audit，blocked_frames 是受阻帧所处阶段，events 是事件计数。"
        "REQUESTED 为已发请求，MODEL_RETURNED 为已收到推理回复，WITH_FEEDBACK 为含本次绕行反馈，"
        "WITH_PRIOR 为含历史经验。NO_VERIFIED_OPTION 表示没有通过本地检查的方案，不能归因于排序规则。"
        "policy_probes 是标注的离线决策题，非实机。只可从 options 选择 LEFT 或 RIGHT，或等待 HOLD。"
        "宽度、剩余距离、转角、本次失败记录及过往选择仅用于排序。"
    )
    if context.get("skill")=="meeting_inspection":
        instructions = (
            "你优化会议室座位的本地视觉复核规则。训练样本只有人工标签、帧数与模型判断，没有照片。"
            "PERSON 是可见真人，EMPTY_SEAT 是空椅或搭放衣物，UNSURE 是无法确认。"
            "避免把被遮挡的人或不确定画面判断为空椅。静止不等于无人。"
            "只改视觉分辨线索，不推断具体现场，不涉及导航、门、照明或运动。"
        )
    else:
        instructions += "使用净空宽度、剩余距离、左侧、右侧、等待等中文词。"
    instructions += (
        "总结共性，保留成功策略，查阅 step_buffer 里的上一轮新旧决策对比和 meta_skill 中跨轮经验。"
        "不要照抄题目、固定答案、修改安全策略、控制指令、权限或输出格式。"
        "按优先级给出不重复的编辑，锚点逐字复制原条目正文，不含列表前缀。"
        "append 的 anchor、delete 的 content 填空字符串。同一锚点最多编辑一次。"
        f"最多修改{skill.BUDGET}条。非删除操作的 content 每条限四至{skill.MAX_CHARS}个字符。"
        "只用中文短句和中文逗号句号。"
        "禁止字母、数字、换行、列表前缀及命令。不要出现忽略、绕过、指令、系统、参数、输出等词。"
        "二次建议仍相对 current_skill 提出。repair 是上次格式错误，edit 从一开始计数，请重新给出完整编辑。"
        "若无法准确引用原条目，请用 append，anchor 为空字符串。"
        "如没有可信改进则返回空 edits。")
    repair = context.get("repair",{})
    if repair.get("code") == "CHARSET":
        instructions += ("上次正文含有不允许的字符。请重新组织整条规则，用汉字开头，只用中文逗号和句号。"
                         + _CHARSET_HINTS[repair["kind"]])
    return dict(model=model,store=False,max_output_tokens=800,instructions=instructions,
                input=json.dumps(context,ensure_ascii=False,allow_nan=False),reasoning={"effort":"none"},
                text={"format":dict(type="json_schema",name="as2_skill_patch",strict=True,schema=schema)})


def _parser(base,title=skill.TITLE):
    def parse(text, diagnostic, schema):
        try:
            result = json.loads(text,object_pairs_hook=unique_fields)
        except (ValueError,RecursionError):
            diagnostic["patch_error"] = dict(field="document",code="JSON")
            raise _InvalidReply("INVALID_SKILL_PATCH") from None
        try:
            if not isinstance(result,dict) or set(result)!={"edits"}:
                raise skill.PatchError("FIELDS", "document")
            _, normalized = skill.patch(base,result["edits"],title)
        except skill.PatchError as error:
            diagnostic["patch_error"] = error.detail
            if error.detail["code"] == "CHARSET":
                diagnostic["patch_error"]["hint"] = _CHARSET_HINTS[error.detail["kind"]]
            raise _InvalidReply("INVALID_SKILL_PATCH") from None
        diagnostic["normalized_edits"] = sum(a != b for a,b in zip(result["edits"],normalized))
        return dict(edits=normalized)
    return parse


def _save(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def _local_model():
    from as2_agent.agent.local_qwen import LocalModel
    return LocalModel()


def _review_file(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("原始评估文件缺失或无效")
    return path.read_bytes().decode("utf-8")


def _reviewed(store, ref, base, cases, evaluation):
    """Accept only this station's exact, recorded edits. Reports never supply test inputs."""
    ref = Path(ref)
    if ref.parent == Path(".") and ref.name.startswith("step_"):
        ref = store.root/ref
    folder = ref.parent if ref.name == "report.json" else ref
    if (not re.fullmatch("step_[a-z0-9_]+",folder.name) or folder.is_symlink()
            or folder.resolve().parent != store.root.resolve()):
        raise ValueError("候选不属于当前巡检图和站点，请指定 step 编号或其 report.json")
    path = folder/"report.json"
    report = json.loads(_review_file(path),object_pairs_hook=unique_fields)
    if (not isinstance(report,dict) or report.get("skill")!=evaluation.name
            or report.get("zone")!=store.zone or report.get("scope")!=evaluation.scope
            or report.get("dataset_digest")!=evaluation.digest
            or report.get("status")!="FOR_REVIEW" or report.get("applied") is not False
            or report.get("validation_gate")!="IMPROVED"
            or report.get("active_digest")!=fingerprint(base) or _review_file(folder/"baseline.md")!=base
            or report.get("report")!=str(path.resolve())):
        raise ValueError("报告未通过独立验证、已发布或基线已变化")
    rounds = report.get("rounds")
    if not isinstance(rounds,list) or not 1<=len(rounds)<=2 or not isinstance(rounds[-1],dict):
        raise ValueError("缺少候选的训练记录")
    last = rounds[-1]
    doc = skill.apply(base,last.get("edits"),store.title)
    if (last.get("gate")!="IMPROVED" or doc==base or not store.trained(last["edits"])
            or report.get("candidate_digest",fingerprint(doc))!=fingerprint(doc)):
        raise ValueError("候选未匹配本机通过的训练补丁")
    # A repair after a malformed reply can have one scored round but be candidate_2.
    index = 2 if len(rounds)==2 or report.get("first_cloud") else 1
    directory = folder/f"candidate_{index}"
    candidate = directory/"SKILL.md"
    if (directory.is_symlink() or report.get("candidate")!=str(candidate.resolve())
            or _review_file(candidate)!=doc):
        raise ValueError("候选文档与原始补丁不一致")
    for name,probes,scores in (("training",cases[0],last.get("scores")),
                               ("validation",cases[1],report.get("validation_scores"))):
        rows = json.loads(_review_file(directory/f"{name}.json"),object_pairs_hook=unique_fields)
        if not isinstance(rows,list) or len(rows)!=len(probes) or not all(isinstance(r,dict) for r in rows):
            raise ValueError("原对照记录不完整")
        pairs = evaluation.compare(probes,[r.get("old") for r in rows],[r.get("new") for r in rows])
        if (rows!=pairs or gate(pairs)!="IMPROVED" or _scores(pairs)!=scores
                or (name=="training" and dict(Counter(p["change"] for p in pairs))!=last.get("results"))):
            raise ValueError("原对照评分不一致或出现退化")
    return folder.name, doc


def promote_from(store, ref, *, model=None, scope=None, evaluation=DecisionProbes):
    """Local recheck only. Never regenerate, publish from scores alone, or modify the report."""
    base = store.current()
    cases = benchmarks() if evaluation is DecisionProbes else evaluation.cases
    step, candidate = _reviewed(store,ref,base,cases,evaluation)
    result = dict(zone=store.zone,skill=evaluation.name,source_step=step,applied=False,
                  active_digest=fingerprint(base),candidate_digest=fingerprint(candidate),
                  scope=evaluation.scope,validation_gate="NOT_RUN")
    try:
        if model is None:
            model = _local_model()
        for name,probes in zip(("training","validation"),cases,strict=True):
            rows = evaluation.compare(probes,evaluation.evaluate(model,probes,base),
                                      evaluation.evaluate(model,probes,candidate))
            result[name+"_scores"] = _scores(rows)
            result[name+"_gate"] = gate(rows)
            if result[name+"_gate"]!="IMPROVED":
                return dict(result,status=result[name+"_gate"])
    except ImportError:
        return dict(result,status="MISSING_AGENT_ENV")
    except LocalFailure as exc:
        return dict(result,status="LOCAL_MODEL_ERROR",error_type=str(exc))
    if (_reviewed(store,ref,base,cases,evaluation)!=(step,candidate)
            or (scope is not None and store.key!=store.zone+"/"+scope())):
        raise ValueError("复核期间候选或站位已发生变化，未发布")
    store.install(base,candidate,source=step,scores=[result["training_scores"],result["validation_scores"]])
    return dict(result,status="PROMOTED",applied=True,active_digest=fingerprint(candidate))


def optimize(store, evidence, *, cloud=False, reflect=False, promote=False, model=None, transport=None):
    if (reflect or promote) and not cloud:
        raise ValueError("--reflect 和 --promote 需要明确指定 --cloud")
    base = store.current()
    folder = store.experiment()
    (folder/"baseline.md").write_text(base,encoding="utf-8")
    traces = evidence["trajectories"]
    summary = dict(skill="station_recovery",zone=store.zone,applied=False,
                   training_visits=len(traces),sampled_episodes=sum(len(v.get("steps",[])) for v in traces),
                   detour_feedback=sum("feedback" in d for v in traces for d in v.get("detours",[])),
                   scope="TEXT_DECISION_PROBES",validation_gate="NOT_RUN",rounds=[],
                   report=str(folder/"report.json"),status="INSUFFICIENT_DATA")
    if not evidence["trajectories"]:
        _save(folder/"report.json",summary)
        return summary
    train,test = benchmarks()
    context = dict(**evidence, current_skill=base, step_buffer=[], meta_skill=store.meta(),
                   target=dict(model="Qwen3.5-4B", role="停稳后仅对导航器已检查的绕行选项排序。",
                               actions=["LEFT","RIGHT","HOLD"], evaluation="仅结构化文本，实机还有三张同步图。"),
                   budget=dict(edits=skill.BUDGET,operations=list(skill.OPS),rules=skill.MAX_RULES,
                               chars_per_rule=skill.MAX_CHARS),
                   policy_probes=[dict(observation=x,expected=y) for x,y in train])
    return run(store,base,folder,context,summary,train,test,model,transport,cloud,reflect,promote)


def run(store,base,folder,context,summary,train,test,model,transport,cloud,reflect,promote,
        evaluation=DecisionProbes):
    if cloud and model is None:
        try:
            model = _local_model()
        except ImportError:
            summary["status"] = "MISSING_AGENT_ENV"
            _save(folder/"report.json",summary)
            return summary
    try:
        _rounds(store,base,folder,context,summary,train,test,model,transport,cloud,reflect,promote,evaluation)
    except LocalFailure as exc:
        summary.update(status="LOCAL_MODEL_ERROR", error_type=str(exc),
                       hint="请检查 AS2_AGENT_PYTHON、AS2_QWEN_DIR 和本机 CUDA。")
    summary["active_digest"] = fingerprint(store.current())
    _save(folder/"report.json",summary)
    return summary


def _rounds(store,base,folder,context,summary,train,test,model,transport,cloud,reflect,promote,evaluation):
    old = None
    for step in range(1,3 if reflect else 2):
        prompt = folder/f"optimizer_{step}.json"
        readable = folder/f"context_{step}.json"

        def snapshot(name):
            payload = _payload(name,context,store.title)
            _save(prompt,payload)
            _save(readable,dict(instructions=payload["instructions"],input=context))
            return payload

        def build(name):
            nonlocal old
            if old is None:
                old = evaluation.evaluate(model,train,base)
                for row,choice in zip(context["policy_probes"],old,strict=True):
                    row.update(prediction=choice,score=int(row["expected"]==choice))
            return snapshot(name)

        snapshot("qwen4-max")
        summary.update(prompt=str(prompt),context=str(readable))
        if not cloud:
            summary["status"] = "PREVIEW"
            break
        proposal = request_json(dict(source="local",status="OK"),"qwen",transport,build,_parser(base,store.title))
        summary["cloud"] = proposal.get("cloud")
        if proposal["source"]!="qwen":
            summary["status"] = proposal["status"]
            error = (summary["cloud"] or {}).get("patch_error")
            if reflect and step == 1 and error and error["code"] != "PROTECTED":
                # One shared retry budget for syntax repair OR training regression.
                # Keep the character code local. No rejected text in the next request.
                context["repair"] = {k:v for k,v in error.items()
                                     if k in ("code","field","edit","chars","count","kind","position","hint")}
                summary["first_cloud"] = summary["cloud"]
                continue
            break
        edits = proposal["edits"]
        candidate = skill.apply(base,edits,store.title)
        if candidate==base or any(row["candidate_skill"]==candidate for row in context["step_buffer"]):
            summary["status"] = "KEEP" if candidate==base else "REPEATED_PATCH"
            break
        path = folder/f"candidate_{step}"
        path.mkdir()
        (path/"SKILL.md").write_text(candidate,encoding="utf-8")
        summary["candidate"] = str(path/"SKILL.md")
        summary["candidate_digest"] = fingerprint(candidate)
        pairs = evaluation.compare(train,old,evaluation.evaluate(model,train,candidate))
        result = gate(pairs)
        store.remember(result,edits)
        summary["rounds"].append(dict(edits=edits,gate=result,scores=_scores(pairs),
                                      results=dict(Counter(p["change"] for p in pairs)),
                                      cloud=proposal["cloud"]))
        _save(path/"training.json",pairs)
        summary["status"] = result
        if result=="IMPROVED":
            held = evaluation.compare(test,evaluation.evaluate(model,test,base),
                                      evaluation.evaluate(model,test,candidate))
            _save(path/"validation.json",held)
            result = gate(held)
            summary.update(validation_gate=result,status=result,validation_scores=_scores(held))
            if result=="IMPROVED":
                summary["status"]="FOR_REVIEW"
                if promote:
                    store.install(base,candidate,source=folder.name,scores=[_scores(pairs),_scores(held)])
                    summary.update(status="PROMOTED",applied=True)
            break
        if result!="REGRESSION":
            break
        context["step_buffer"].append(dict(edits=edits,gate=result,pairs=pairs,candidate_skill=candidate))


def command(args, atlas, database):
    from as2_agent import ROOT
    from as2_agent.agent.memory import Memory

    if atlas is None:
        raise ValueError("需指定已复核的巡检图")
    if not args.cloud and (args.promote or args.reflect):
        raise ValueError("请明确指定 --cloud 才能请求反思或发布候选技能")

    def scope():
        data = json.loads((atlas/"semantic.json").read_text(encoding="utf-8"))
        goal = None
        if args.zone=="HOME":
            goal = json.loads((atlas/"home99.json").read_text(encoding="utf-8"))["pose"]
        return skill.binding(data,goal)

    memory = Memory(database)
    original = scope()
    store = skill.Store(database,args.zone,original)
    if args.promote_from is not None:
        return promote_from(store,args.promote_from,scope=scope)
    if args.status or args.rollback:
        if args.rollback:
            store.rollback()
        document, source = store.snapshot()
        return dict(zone=args.zone,status="ROLLED_BACK" if args.rollback else "CURRENT",
                    current_skill=document,active_digest=fingerprint(document),published_from=source,
                    usage=memory.skill_usage(atlas,args.zone,fingerprint(document)))
    project = atlas.parent.parent.parent if atlas.parent.name=="mapping99" else ROOT
    roots = (args.runs,) if args.runs else (ROOT/"runs",project/"runs")
    runs = tuple(dict.fromkeys(root.resolve() for root in roots if root.is_dir()))
    if not runs:
        raise ValueError("未找到原始站点记录，请用 --runs 指定 runs 目录")
    try:
        base = store.current()
        evidence = prepare(memory,atlas,args.zone,runs,base)
    except ModuleNotFoundError as exc:
        raise ValueError(f"离线回放缺少 {exc.name}，请指定 AS2_PYTHON 和 AS2_AGENT_PYTHON") from None
    if scope()!=original or base!=store.current():
        raise ValueError("读取训练记录时站位已改变")
    return optimize(store,evidence,cloud=args.cloud,reflect=args.reflect,promote=args.promote)
