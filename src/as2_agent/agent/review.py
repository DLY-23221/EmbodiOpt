"""Post-run review, local unless explicitly enabled. No response goes to the robot or its tools."""
import http.client
import json
import os
import re

from as2_agent.agent.memory import BLOCKED
from as2_agent.agent.tools import unique_fields

# The prompt asks for concise answers. Keep a separate bound for untrusted response fields.
MAX_REVIEW_CHARS = 2048
_SPACES = "\t\n\r\u00a0\u1680\u2028\u2029\u202f\u205f\u3000" + "".join(map(chr, range(0x2000, 0x200b)))
_LAYOUT = str.maketrans(_SPACES, " " * len(_SPACES), "\u00ad\u200b\u200c\u200d\u2060\ufeff")

EXPERIMENTS = {
    "LOCALIZATION_LOST": "按首次定位时间分开复核起点匹配和途中定位中断。",
    "MAP_RESET": "对齐地图重置前后的里程计和采样间隔。",
    "POSE_CONFLICT": "比较相邻帧候选位姿与里程计增量。",
    "NO_ROUTE": "在相同底图和起点离线重放全局规划，核对局部占用。",
    "TURN_BLOCKED": "回放转向前后的机身扫掠、候选退距和侧移空间。",
    "BLOCKED": "对照门外雷达和已标注门框，检查遮挡与开门状态。",
    "INSUFFICIENT_LIDAR": "复核门外视角的有效雷达覆盖和时间同步。",
    "INCOMPLETE": "核对本次门外和室内的取景顺序及各组三帧是否齐全。",
    "UNKNOWN": "复核到站取景、遮挡和多帧判断，保留未核实状态。",
    "MISMATCH": "对照当次画面复核实际数量和登记值，避免假定识别出错。",
    "SCAN_BLOCKED": "比较绕行前后两次扫描，复核新出现的占用。",
    "TIMEOUT": "核对绕行时间窗内的里程计净位移和最新路况。",
}


def _evidence(stats):
    result = {}
    for key, names in (("outcomes", ("LOCALIZATION_LOST", "MAP_RESET", "POSE_CONFLICT", "NO_ROUTE")),
                       ("room", ("BLOCKED", "INSUFFICIENT_LIDAR", "INCOMPLETE")),
                       ("issues", BLOCKED), ("checks", ("UNKNOWN", "MISMATCH")),
                       ("detours", ("SCAN_BLOCKED", "TIMEOUT"))):
        for name in names:
            count = stats[key].get(name)
            if type(count) is int and count > 0:
                result[name] = {"attempts" if key == "detours" else "visits": count}
                frames = stats["frames"].get(name)
                if key == "issues" and type(frames) is int and frames > 0:
                    result[name]["frames"] = frames
    return result


class _InvalidReply(ValueError):
    """Only fixed diagnostic codes may leave the review boundary."""


def _post(payload, key, host, path, diagnostic):
    # No redirects, no logging of headers or remote error bodies.
    conn = http.client.HTTPSConnection(host, timeout=30)
    try:
        conn.request("POST", path, json.dumps(payload).encode(),
                     {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        response = conn.getresponse()
        diagnostic["http_status"] = response.status
        if response.status != 200:
            raise OSError("review unavailable")
        limit = 256 * 1024
        raw = response.read(limit + 1)
        if len(raw) > limit:
            raise _InvalidReply("RESPONSE_TOO_LARGE")
        try:
            return json.loads(raw)
        except (ValueError, RecursionError):
            raise _InvalidReply("RESPONSE_JSON") from None
    finally:
        conn.close()


def _training_deltas(feedback):
    """Allow only dimensionless settings, fixed labels and relative metric changes."""
    from as2_agent.inspection.semantic85 import ShadowTuning
    prev=feedback["previous"]
    tuning=ShadowTuning(prev["clearance_pct"],prev["sigma_cells"])
    labels=("IMPROVED","REGRESSION","TRADEOFF","UNCHANGED","UNVERIFIED")
    counts={k:v for k,v in feedback["counts"].items()
            if k in labels and type(v) is int and 0<=v<=10**8}
    cases=[]
    for case in feedback["cases"][:12]:
        if case.get("change") not in ("LOST_SWEEP","GAINED_SWEEP","IMPROVED","REGRESSION"):
            continue
        item={"change":case["change"]}
        for k in ("RESET_COST","RESET_SMOOTH"):
            if case.get(k) in labels:
                item[k]=case[k]
        delta=case.get("delta")
        if (isinstance(delta,list) and len(delta)==3
                and all(type(v) is int and abs(v)<=10**6 for v in delta)):
            item["delta"]=delta
        cases.append(item)
    return dict(previous=vars(tuning),counts=counts,cases=cases)


def _payload(model, visits, evidence, trials=None, motion=None, feedback=None):
    prose = {"type": "string"}
    if model.startswith("qwen"):
        prose.update(minLength=1, maxLength=MAX_REVIEW_CHARS)
    schema = dict(type="object", additionalProperties=False,
                  properties={"priority": {"type": "string", "enum": list(evidence)},
                              "assessment": dict(prose, description="简体中文，概括证据和局限，200 字以内。"),
                              "experiment": dict(prose, description="简体中文，提出一项离线对照，200 字以内。")},
                  required=["priority", "assessment", "experiment"])
    task = ("请用简体中文复盘以下巡检统计，按指定 JSON 格式回答。仅 priority 保留原始代码。"
            "UNKNOWN 表示巡检结果未核实，MISMATCH 表示数量与登记不符。"
            "BLOCKED 表示门口受阻，INSUFFICIENT_LIDAR 表示雷达证据不足。"
            "frames 是跨访问累计的规划状态帧数，成功到站也可能出现，不代表连续停顿或失败次数。"
            "汇总数据未给出逐次关联、时序、障碍来源或代价地图，不能断言共因。"
            "只列证据与待验证假设，设计一项不改安全参数的离线对照。各项不超过 200 字。\n")
    facts = dict(visits=visits, evidence=evidence)
    if trials is not None:
        from as2_agent.inspection.semantic85 import SHADOW_PROFILES
        counts = {}
        for profile in (*SHADOW_PROFILES, "ADAPTIVE"):
            if profile not in trials:
                continue
            counts[profile] = {k: v for k, v in trials[profile].items()
                               if k in ("IMPROVED", "UNCHANGED", "TRADEOFF", "REGRESSION", "UNVERIFIED")
                               and type(v) is int and 0 <= v <= visits}
        facts["training"] = counts
        schema["properties"]["profile"] = {"type": "string", "enum": ["KEEP", *counts]}
        schema["required"].append("profile")
        if motion is not None:
            from as2_agent.inspection.semantic85 import SHADOW_BOUNDS
            allowed = ("BODY_CENTER","BODY_CELL","BUFFER","SAMPLING","CLEAR","HISTORY_ONLY",
                       "WAIT_BRAKE","REVERSE_BRAKING","UNVERIFIED","SYNCHRONIZED","SNAPSHOTS")
            facts["motion"] = {k:motion[k] for k in allowed
                               if type(motion.get(k)) is int and 0<=motion[k]<=10**8}
            schema["properties"]["profile"]["enum"] = ["KEEP","CUSTOM"]
            for key,(low,high) in SHADOW_BOUNDS.items():
                schema["properties"][key] = dict(type="integer", minimum=low, maximum=high)
                schema["required"].append(key)
            task += ("为离线回放提出一对新的整数参数。CUSTOM 表示试验，KEEP 表示保留原方案并填100和11。"
                     "clearance_pct 是 A* 选路时远离障碍的软代价百分比，范围50到200，当前100。"
                     "sigma_cells 是路线平滑初始标准差，范围6到18，当前11。二者都不修改硬碰撞界限。"
                     "training 是静态对照。MORE_SPACE 使用200和11，WIDER_BENDS 使用100和16，"
                     "SPACE_AND_BENDS 使用200和16，ADAPTIVE 从中逐条择优。"
                     "motion 是训练集按轨迹重建的统计。BODY_CENTER、BODY_CELL 为机身与格中心、格边缘接触，"
                     "BUFFER 仅保护余量触格，SAMPLING 仅采样余量触格，CLEAR 未复现，UNVERIFIED 证据不足。"
                     "HISTORY_ONLY 仅历史层接触。WAIT_BRAKE 和 REVERSE_BRAKING 为等待制动和倒车制动帧，"
                     "各项可能重叠。SYNCHRONIZED 是同步帧数，SNAPSHOTS 是待对照快照数。不要建议缩小保护范围。\n")
            if feedback is not None:
                facts["regression_reflection"]=_training_deltas(feedback)
                task += ("二次反思。previous 为上一轮离线参数，counts 为训练快照对照计数。"
                         "cases 最多12项，优先列退化。delta 是相对原方案的变化，依次为长度毫米、"
                         "累计转向十分之一度、最小中心距毫米。前两项越小越好，第三项越大越好。"
                         "LOST_SWEEP 为原来通过而候选未通过，GAINED_SWEEP 则相反。"
                         "RESET_COST 和 RESET_SMOOTH 分别仅撤销软代价、平滑改动并与原方案对照。"
                         "指出退化可能来源，保留已有改善，只提一对不同参数。证据不足可选 KEEP。\n")
        else:
            task += ("请用 profile 选择一个进入独立验证的全局选路策略。MORE_SPACE 加倍避开障碍的软代价，"
                 "WIDER_BENDS 扩大路径平滑范围，SPACE_AND_BENDS 结合两项，KEEP 保留原策略。"
                 "ADAPTIVE 逐起点比较上述策略与原路线，仅在无指标退化且有改善时选用新路线。"
                 "training 只含静态底图上同起点同终点的训练样本比较次数。IMPROVED 表示几何指标改善，"
                 "UNCHANGED 表示不变，TRADEOFF 有得有失，REGRESSION 退化，UNVERIFIED 未通过。"
                 "没有可靠改进选 KEEP。说明依据并给出验证假设，不能推断实际通行成功率。\n")
    priority_rule = "priority 必须逐字使用 evidence 中的一个键名。"
    if not evidence and (trials or motion is not None):
        priority_rule = "没有历史问题证据。只比较训练结果，priority 固定为 ROUTE_GEOMETRY，不能捏造故障。"
        schema["properties"]["priority"]["enum"] = ["ROUTE_GEOMETRY"]
    return dict(model=model, store=False, max_output_tokens=1400,
                instructions=("你负责复盘移动机器人站点任务。只用提供的汇总数据，选最值得复核的一项。"
                              "visits 是访问次数，frames 是帧数，attempts 是局部绕行次数。指标可能重叠。"
                              "不要把计划受阻帧数当停车次数，不推测人员意图和唯一根因。"
                              f"{priority_rule}"
                              "assessment 用中文解释证据与局限，experiment 给出一个可证伪的离线对照实验。"
                              "两项各限200字。只输出 JSON。禁止给出实机操作、速度、修改安全阈值或执行命令。"),
                input=task + json.dumps(facts),
                text={"format": dict(type="json_schema", name="as2_review", strict=True, schema=schema)})


def _assistant_text(response, diagnostic):
    if not isinstance(response, dict):
        raise _InvalidReply("RESPONSE_FORMAT")
    status = response.get("status")
    if status in ("completed", "failed", "incomplete", "cancelled", "in_progress", "queued"):
        diagnostic["response_status"] = status
    usage = response.get("usage")
    if isinstance(usage, dict) and type(usage.get("output_tokens")) is int and usage["output_tokens"] >= 0:
        diagnostic["output_tokens"] = usage["output_tokens"]
    if status == "failed" or response.get("error"):
        raise _InvalidReply("REMOTE_ERROR")
    details = response.get("incomplete_details")
    if status == "incomplete" or details:
        if isinstance(details, dict) and details.get("reason") == "max_output_tokens":
            raise _InvalidReply("MAX_OUTPUT_TOKENS")
        raise _InvalidReply("INCOMPLETE")
    if status != "completed":
        raise _InvalidReply("RESPONSE_STATUS")
    output = response.get("output")
    if not isinstance(output, list) or not all(isinstance(item, dict) for item in output):
        raise _InvalidReply("RESPONSE_FORMAT")
    messages = [item for item in output if item.get("type") == "message"]
    if len(messages) != 1 or messages[0].get("role") != "assistant":
        raise _InvalidReply("ASSISTANT_MESSAGE")
    message = messages[0]
    if message.get("status", "completed") != "completed":
        raise _InvalidReply("INCOMPLETE")
    parts = message.get("content")
    if not isinstance(parts, list) or not parts or not all(isinstance(p, dict) for p in parts):
        raise _InvalidReply("MESSAGE_CONTENT")
    if any(p.get("type") == "refusal" for p in parts):
        raise _InvalidReply("REFUSAL")
    if any(p.get("type") != "output_text" or not isinstance(p.get("text"), str) for p in parts):
        raise _InvalidReply("MESSAGE_CONTENT")
    # Text boundaries can occur inside a JSON string. Parse the entire message exactly once.
    return "".join(p["text"] for p in parts)


def _review_field(name, value, diagnostic):
    code = name.upper()
    if not isinstance(value, str):
        raise _InvalidReply(code + "_TYPE")
    info = diagnostic[name] = {"chars": len(value)}
    if len(value) > MAX_REVIEW_CHARS:
        raise _InvalidReply(code + "_TOO_LONG")
    # Normalize layout in prose only. Keep keys, priority and the JSON document exact.
    cleaned = value.translate(_LAYOUT)
    if cleaned != value:
        info["normalized"] = sum(ord(ch) in _LAYOUT for ch in value)
    cleaned = cleaned.strip(" ")
    if not cleaned:
        raise _InvalidReply(code + "_EMPTY")
    if not cleaned.isprintable():
        raise _InvalidReply(code + "_CONTROL")
    return cleaned


def _parse(text, diagnostic, schema):
    try:
        record = json.loads(text, object_pairs_hook=unique_fields)
    except (json.JSONDecodeError, RecursionError):
        raise _InvalidReply("OUTPUT_JSON") from None
    except ValueError:
        raise _InvalidReply("DUPLICATE_FIELD") from None
    if not isinstance(record, dict) or set(record) != set(schema["required"]):
        raise _InvalidReply("OUTPUT_FIELDS")
    if "profile" in record and record["profile"] not in schema["properties"]["profile"]["enum"]:
        raise _InvalidReply("INVALID_PROFILE")
    for key,field in schema["properties"].items():
        if field["type"] == "integer":
            value=record[key]
            if type(value) is not int or not field["minimum"] <= value <= field["maximum"]:
                raise _InvalidReply("INVALID_TUNING")
    if record["priority"] not in schema["properties"]["priority"]["enum"]:
        raise _InvalidReply("UNKNOWN_PRIORITY")
    for name in ("assessment", "experiment"):
        record[name] = _review_field(name, record[name], diagnostic)
    return record


def review(stats, *, cloud=False, provider="qwen", transport=None, trials=None, motion=None, feedback=None):
    visits = stats["visits"]
    if type(visits) is not int or visits < 1:
        return dict(source="local", status="NO_HISTORY", evidence={})
    evidence = _evidence(stats)
    local = dict(source="local", status="NO_DIAGNOSIS", evidence=evidence, visits=visits)
    if not evidence and not trials and motion is None:
        return local
    # Compare visits per category, never mix frame counts or per-leg attempts into that ranking.
    priority = max(evidence, key=lambda k: (evidence[k].get("visits", 0), evidence[k].get("attempts", 0)),
                   default="ROUTE_GEOMETRY")
    local.update(status="OK", priority=priority,
                 experiment=EXPERIMENTS.get(priority, "对照受阻前后的全局路线、实时雷达与局部候选轨迹。"))
    if not cloud:
        return local
    return request_json(local,provider,transport,
                        lambda model: _payload(model, visits, evidence, trials, motion, feedback),_parse)


def request_json(local, provider, transport, build, parse):
    """Send one opt-in structured request. Never persist credentials or remote error bodies."""
    # Bind credentials and endpoints together. Never retry on another service.
    if provider == "qwen":
        credential, default_model = "DASHSCOPE_API_KEY", "qwen4-max"
        host, path = "dashscope.aliyuncs.com", "/compatible-mode/v1/responses"
        workspace = os.getenv("DASHSCOPE_WORKSPACE_ID", "").strip()
        if workspace:
            if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", workspace):
                return dict(local, status="INVALID_WORKSPACE")
            host = f"{workspace}.cn-beijing.maas.aliyuncs.com"
    elif provider == "openai":
        credential, default_model = "OPENAI_API_KEY", "gpt-5.4"
        host, path = "api.openai.com", "/v1/responses"
    else:
        return dict(local, status="INVALID_PROVIDER")
    key = os.getenv(credential, "").strip()
    if not key:
        return dict(local, status="MISSING_KEY", credential=credential)
    if not re.fullmatch(r"[!-~]+", key):
        return dict(local, status="INVALID_KEY_FORMAT", credential=credential)
    model = os.getenv("AS2_REVIEW_MODEL", default_model)
    if (not re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", model)
            or model.startswith("qwen") != (provider == "qwen")):
        return dict(local, status="INVALID_MODEL")
    payload = build(model)
    if provider == "qwen":
        # Keep the small output budget for the structured review itself.
        payload["reasoning"] = {"effort": "none"}
    diagnostic = {"provider": provider, "model": model}
    local["cloud"] = diagnostic
    try:
        response = _post(payload, key, host, path, diagnostic) if transport is None else transport(payload, key)
        output = parse(_assistant_text(response, diagnostic), diagnostic, payload["text"]["format"]["schema"])
    except _InvalidReply as exc:
        diagnostic["reason"] = str(exc)
        return dict(local, status="INVALID_RESPONSE")
    except TimeoutError:
        diagnostic["reason"] = "TIMEOUT"
        return dict(local, status="UNAVAILABLE")
    except (OSError, http.client.HTTPException):
        diagnostic["reason"] = "HTTP_ERROR" if diagnostic.get("http_status", 200) != 200 else "CONNECTION_ERROR"
        return dict(local, status="UNAVAILABLE")
    return dict(local, **output, source=provider, model=model)
