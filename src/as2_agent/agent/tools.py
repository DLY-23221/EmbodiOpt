"""Tool schemas and parsing. No model, networking or motion imports."""
import json
import re

VISUAL = ("observe", "find", "patrol", "photo")

ACTIVE = {"active_find": ("target",), "active_patrol": ("target",), "active_approach": ("target",)}

FIELDS = {"observe": (), "find": ("target",), "patrol": ("target",), "maps": (),
          "simulate": (), "follow_preview": ("target",), "done": ("answer",)}


def claims_station_execution(answer, *, no_tools):
    """Check a model reply for unsupported action claims, never infer a user request."""
    text = "".join(answer.split())
    # A real read-only result can justify "已完成地图查询" or "已检查画面".
    if not no_tools and not re.search(
            r"返程|回到|返回(?:区|点|固定|返回|基地)|归位|到站|到达|抵达|巡检|机器人区|小车区|灭火器[ABC]|会议室", text):
        return False
    return bool(re.search(
        r"(?:已(?:经)?|刚刚?|成功)(?:执行|完成|检查|巡检|巡查|核查|到达|抵达|返回|回到|返程|归位|进入返回区)"
        r"|(?:巡检|检查|巡查|返程|任务|返回固定点|返回返回点)(?:已|已经)?(?:完成|完毕|结束|成功|好了)"
        r"|(?:检查|巡检|返回|回到|抵达|到达)(?:了|完了|到位)", text))


def requested_tools(command):
    """Check explicit requests only. Never dispatch an action from text matching."""
    if re.search(r"刚才|上次|之前|如果|假如|除非|若|否则|不|别|怎么|如何|能否|什么是", command):
        return []
    patterns = {"observe": r"观察(?:一下)?(?:画面|环境|周围|视频|首帧)",
                "find": r"(?:^|先|再|然后|最后|帮我|寻找|查)找(?![^，。]*地图)|寻找|找一下(?!.*地图)",
                "patrol": r"巡检", "maps": r"查.{0,10}地图|地图.{0,6}多少格",
                "simulate": r"(?:运行|执行|启动|做|跑).{0,6}仿真"}
    matches = [(m.start(), k) for k, pattern in patterns.items() if (m := re.search(pattern, command))]
    return [k for _, k in sorted(matches)]


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("重复字段")
    return obj


def parse_action(raw, *, allow_active=False, allow_photo=False):
    action = json.loads(raw.strip(), object_pairs_hook=unique_fields)
    if not isinstance(action, dict) or not isinstance(action.get("tool"), str):
        raise ValueError("需要一个带 tool 字段的对象")
    tool = action["tool"]
    fields = FIELDS | ACTIVE if allow_active else FIELDS
    if allow_photo:
        fields = fields | {"photo": ()}
    if tool not in fields:
        raise ValueError("未注册工具")
    relative = tool in ACTIVE and set(action)=={"tool","target","reference","relation"}
    if set(action) != {"tool", *fields[tool]} and not relative and not (tool == "patrol" and len(action) == 1):
        raise ValueError("工具参数不正确")
    if relative and not all(isinstance(action[k],str) for k in ("reference","relation")):
        raise ValueError("位置条件必须使用文字。")
    if tool == "done":
        if not isinstance(action["answer"], str) or not action["answer"].strip():
            raise ValueError("需要文字回答")
    if "target" in action:
        target = action["target"]
        if (not isinstance(target, str) or not 1 <= len(target.strip()) <= 100
                or not target.isprintable() or target.strip().startswith("-") or "<|" in target):
            raise ValueError("目标无效")
        action["target"] = target.strip()
    return action
