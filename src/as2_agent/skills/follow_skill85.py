"""Independent, operator-confirmed AS2 follow session using the existing drive process."""
import os
from pathlib import Path
import re
import subprocess
import sys

from limits6 import FRAME_MAX

from as2_agent import ROOT
TOOL = "follow_described_person"

# Match the entire utterance. No extracting a command from a report or an inspection.
_PREVIEW = r"(?:只读预演|只预演|预演|只读)"
_REQUEST = re.compile(
    rf"(?:笨笨[,，]?)?(?:麻烦你?|请你?)?(?:帮我)?(?:现在)?(?P<before>{_PREVIEW})?"
    rf"(?:开始|启动)?(?:跟随|跟着|跟上)(?:一下)?(?:那位|那名|那个|这位|这名|这个)?"
    rf"(?P<person>.+?)(?:[,，]?(?P<after>{_PREVIEW}))?[。！!]?"
)
# Only visible clothing and accessories. Keep the operator's words for the selector.
_COLOR = r"(?:深|浅|亮|藏|米|天|酒|军)?[黑白灰红橙黄绿蓝紫粉棕褐青]色?"
_PATTERN = r"(?:条纹|格子|格纹|迷彩|牛仔|碎花|纯色)"
_GARMENT = (r"(?:衣服|衣|上衣|外套|夹克|卫衣|衬衫|衬衣|毛衣|[短长]袖(?:上衣|[Tt]恤)?|[Tt]恤|背心|马甲|"
            r"大衣|羽绒服|风衣|运动服|连衣裙|裙子?|长裤|短裤|裤子?|运动鞋|鞋子?)")
_ACCESSORY = r"(?:眼镜|墨镜|口罩|帽子?|棒球帽|安全帽|围巾|双肩包|背包|书包|挎包|包)"
_FEATURE = re.compile(
    rf"(?:身穿|穿着?|戴着?|佩戴|背着?|提着?|拿着?)?(?:一件|一顶|一个|一副|一条)?"
    rf"(?:(?:{_COLOR}){{1,2}}(?:{_PATTERN})?的?{_GARMENT}|{_PATTERN}的?{_GARMENT}|"
    rf"(?:{_COLOR})?{_ACCESSORY}|短袖|长袖|羽绒服|马甲)"
)


def _appearance_target(text):
    # An operator's label is not an appearance feature for the vision model.
    return re.sub(r"的可疑(?:人员|人)$","的人",text)


def _parse(command, description):
    if (not isinstance(command, str) or not command.isprintable() or len(command) > 600
            or not isinstance(description, str) or not description.isprintable()
            or not 1 <= len(description.strip()) <= 100):
        raise ValueError("请用一行文字指定要跟随的人的穿着。")
    request = _REQUEST.fullmatch(command.replace(" ", ""))
    target = description.replace(" ", "")
    if not request or _appearance_target(request["person"]) != target:
        raise ValueError("请单独提出跟随要求，目标须与原话一致。")
    appearance = re.sub(r"(?:的)?(?:人员|男生|女生|男子|女子|男人|女人|人)$", "", target)
    # Consume one feature at a time to keep matching bounded even for malformed input.
    if not appearance or (appearance == target and not re.match(r"身穿|穿|戴|佩戴|背着|提着|拿着", target)):
        raise ValueError("请说明目标的穿着或配饰。")
    while appearance:
        match = _FEATURE.match(appearance)
        if not match:
            raise ValueError("请只描述一人的衣着或配饰，例如穿蓝色上衣的人。")
        appearance = appearance[match.end():]
        if len(appearance) > 1 and appearance[0] in "，,、":
            appearance = appearance[1:]
    return bool(request["before"] or request["after"])


def validate_follow(command, action):
    """Validate the planner proposal before passing its target to run_follow."""
    if not isinstance(action, dict) or set(action) != {"tool", "target"} or action["tool"] != TOOL:
        raise ValueError("跟随工具只接受单一目标描述。")
    target=action["target"]
    if isinstance(target,str):
        target=_appearance_target(target.replace(" ",""))
    _parse(command,target)
    return target


class PersonConfirmation:
    """Bind window F to one fresh panel frame. Call allow before each panel push."""

    def __init__(self):
        self._candidate = None
        self._confirmed = None
        self.cancelled = False

    @property
    def waiting(self):
        return self._candidate is not None and self._confirmed is None and not self.cancelled

    def confirm(self, seen, displayed, now):
        if (not self.waiting or not seen or seen != displayed
                or (seen.get("task"), seen.get("track"), seen.get("seq")) != self._candidate
                or not 0 <= now - seen.get("t", float("-inf")) < FRAME_MAX):
            return False
        self._confirmed = self._candidate[:2]
        return True

    def allow(self, row, plan):
        if self.cancelled:
            return False
        key = row.get("task"), row.get("target_id"), row.get("seq")
        clear = (all(type(v) is int for v in key)
                 and key == (plan.get("task"), plan.get("track"), plan.get("seq"))
                 and row.get("state") == "TRACK" and not row.get("tracking_error66")
                 and row.get("identity_check") in ("SINGLE", "DISTINCT"))
        self._candidate = key if clear else None
        if self._confirmed is None:
            return False
        if not clear or key[:2] != self._confirmed:
            self.cancelled = True
            return False
        return True


def run_follow(agent, command, description) -> dict:
    """Return one unsaved Agent turn. Only the separate live child can authorize movement."""
    readonly = _parse(command, description)
    description = description.strip()
    if getattr(agent, "inspection_active", False):
        raise ValueError("请先暂停巡检并确认停稳，再单独下达跟随指令。")
    if not agent.video.capture or agent.video.source != "as2" or not sys.stdin.isatty():
        raise ValueError("跟随需要 AS2 实机传感器和本地交互终端。")
    if (not re.fullmatch(r"[A-Za-z0-9_.:][A-Za-z0-9_.:-]{0,14}", agent.interface)
            or type(agent.domain) is not int or not 0 <= agent.domain <= 232):
        raise ValueError("网卡或 DDS 域无效。")
    if agent.allow_motion and agent.motion_preview:
        raise ValueError("运动授权和只读预演不能同时启用。")
    live = agent.allow_motion is True and not readonly
    if not live and not (agent.allow_preview or agent.motion_preview):
        raise ValueError("预演请启用 --allow-preview 或 --motion-preview，实机跟随需 --allow-motion。")

    record = dict(command=command, source="as2", source_label="实机跟随" if live else "跟随预演",
                  status="stopped", steps=[], answer="已取消，未启动跟随。")
    flags = ["--preview", "--local-qwen"]
    if live:
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise ValueError("实机跟随需要本地桌面窗口确认目标。")
        phrase = "确认跟随" + description
        try:
            reply = input(f"仅限封闭实验室，确认巡检已暂停、设备停稳并由专人监护。"
                          f"选定目标请输入「{phrase}」，其他输入取消 > ")
        except (EOFError, KeyboardInterrupt):
            return record
        if reply.strip() != phrase:
            return record
        flags = ["--live", "--auto-follow", "--local-qwen", "--confirm-person",
                 "--max-forward", "0.30", "--seconds", "120"]
        print("核对画面中的目标后按 F，确认后可自动起步。接近边界或目标有误请立即停止。", flush=True)

    print("本机选人。窗口 S 或空格停止，Q 退出。", flush=True)
    agent.video.close()
    agent.video.model = None
    agent.model.unload()
    env = os.environ.copy()
    env.pop("DASHSCOPE_API_KEY", None)
    env["AS2_PYTHON"] = str(ROOT / ".venv-agent/bin/python")
    argv = ["bash", "follow.sh", *flags, "--no-qwen-recover", "--map-name", "lab",
            "--interface", agent.interface, "--domain", str(agent.domain), "--command", description]
    # Inherit the terminal and leave stop handling and shutdown to the existing controller.
    code = subprocess.run(argv, cwd=ROOT, env=env).returncode
    result = dict(preview=not live, returncode=code)
    record["steps"].append(dict(action=dict(tool=TOOL, target=description), result=result))
    if code:
        result["error"] = "跟随程序异常退出，请检查终端日志。"
        record["answer"] = result["error"]
    else:
        record.update(status="done", answer="跟随会话已退出。" if live else "只读预演已退出，未下发运动指令。")
    if live:
        record["answer"] += "请用遥控器确认停稳。"
    return record
