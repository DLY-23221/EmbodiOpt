"""A local, bounded AS2 tool loop. No movement client or arbitrary command tool."""
import argparse
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid
import shutil

import cv2

from as2_agent.agent.vision import ROOT, VideoTools, resolve_source
from as2_agent.agent.report import HEADER, render_turn
from as2_agent.inspection.assets85 import patrol_atlas
from as2_agent.skills.target82 import canonical, display_name, parts, spatial, mission_label, open_target, resolve_label

import local43

from as2_agent.agent.prompts import PROMPT, PREVIEW_PROMPT, MOTION_PROMPT, LAB_PROMPT, LAB_REVIEW, INTENT_REVIEW
from as2_agent.agent.tools import ACTIVE, VISUAL, claims_station_execution, parse_action, requested_tools, unique_fields


def mission_error(folder, live):
    """Explain the child failure without inferring a physical stop from an exit code."""
    try:
        summary = json.loads((folder/"report/summary.json").read_text())
        if summary.get("preview") is not (not live):
            raise ValueError("wrong mode")
        capture = summary.get("capture") or {}
        fault = capture.get("fault66") or {}
        problem = fault.get("type") or capture.get("problem")
        seq = fault.get("seq")
        functions = {frame.get("function") for frame in fault.get("stack",[])}
        sport = summary.get("sport") or {}
        no_commands = (all(sport.get(key)==0 for key in ("sessions","move_count","stop_count","low_requests"))
                       and sport.get("stop_wait_incomplete") is False)
    except (OSError,ValueError,TypeError,AttributeError):
        problem,seq,functions,no_commands = None,None,set(),False
    mode = "实机运动" if live else "只读预演"
    detail = f"第 {seq} 帧" if isinstance(seq,int) else ""
    if problem=="OutOfMemoryError":
        if functions & {"crop_mask","process_mask_native"}:
            detail += "生成 YOLO 分割掩膜时"
        detail += "显存不足（OutOfMemoryError）"
    elif problem=="KeyError" and "cue" in functions:
        detail += "生成界面提示时缺少字段（KeyError）"
    else:
        detail += ("，" if detail else "") + str(problem or "请检查终端日志")
    message = f"{mode}未完成，{detail}。"
    if live:
        message += "本次任务未下发运动指令。" if no_commands else "请用遥控器确认停稳。"
    return message


class Agent:
    def __init__(self, model, out, source=None, *, interval=3., samples=12, allow_preview=False,
                 interface="enp129s0", domain=0, allow_motion=False, motion_preview=False, allow_photo=False):
        self.model = model
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.video = VideoTools(source, self.out, interval, samples, interface=interface, domain=domain)
        self.interface, self.domain = interface, domain
        self.allow_preview = allow_preview
        self.allow_motion = allow_motion
        self.allow_photo = bool(self.video.capture and (allow_photo or allow_motion or motion_preview))
        self.motion_preview = motion_preview
        self.history = []
        self.reports = []
        self.turn = 0
        self.harness = None

    def call(self, tool, target=""):
        if tool == "photo" and self.allow_photo:
            return self.video.photo()
        if tool == "observe":
            return self.video.scan(tool, describe=self.model.describe)
        if tool in ("find", "patrol"):
            label = resolve_label(target)
            if spatial(label) or open_target(label):
                return self.video.scan(tool, target, spatial_model=self.model)
            return self.video.scan(tool, target)
        if tool == "maps":
            from as2_agent.navigation.maps57 import inventory
            from place47 import unpack
            summary = inventory(ROOT / "maps")
            atlas = patrol_atlas(ROOT, getattr(self,"lab_atlas",None))
            lab = (atlas or ROOT / "maps/as2_shared/lab") / "current.npz"
            result = dict(maps=summary["total"], candidates=summary["unique"],
                          lab_cells=len(unpack(lab)) if lab.is_file() else None)
            if atlas is not None:
                from as2_agent.inspection.lab85 import selected_map
                folder,data=selected_map(atlas)
                result.update(patrol_atlas=str(folder),lab_revision=data["revision"])
            return result
        if tool == "simulate":
            out = self.out / f"simulation_{self.turn}"
            subprocess.run([sys.executable, str(ROOT / "src/as2_agent/app/run50.py"), "--simulate", "--out", str(out)],
                           cwd=ROOT, check=True, timeout=120, stdout=subprocess.DEVNULL)
            rows = json.loads((out / "simulation.json").read_text())
            return dict(scenarios={r["name"]: r["result"] for r in rows}, report=out.name+"/routes.html")
        if tool == "follow_preview":
            if not self.allow_preview:
                raise ValueError("设备预演未启用，请在终端显式指定 --allow-preview。")
            # Release the planner before running a separate visual model on the same GPU.
            self.video.close()
            self.video.model = None
            self.model.unload()
            network = [] if (self.interface, self.domain) == ("enp129s0", 0) else [
                "--interface", self.interface, "--domain", str(self.domain)]
            subprocess.run(["bash", "follow.sh", "--preview", "--local-qwen",
                            *network, "--command", target], cwd=ROOT, check=True)
            return dict(status="只读预演已退出，未下发运动指令")
        raise ValueError("未注册工具")

    def ask(self, command):
        try:
            if self.harness is not None:
                return self.harness.turn(self.task_mode(), lambda: self._ask(command))
            return self._ask(command)
        finally:
            self.video.close()

    def task_mode(self):
        if self.allow_motion:
            return "live"
        if self.motion_preview:
            return "preview"
        if getattr(self, "lab_replay", False):
            return "replay"
        return "readonly" if self.video.capture else "offline"

    def run_task(self, store, key):
        """Only the local operator chooses the mode. Never feed a queued prompt to Qwen."""
        from as2_agent.agent.harness import map_binding, validate

        task = store.get(key)
        request = validate(task["request"])
        mode = self.task_mode()
        tool = request["tool"]
        if tool in ("inspect_lab", "return_home"):
            if mode == "readonly" or not getattr(self, "lab_atlas", None):
                raise ValueError("请指定巡检图进行离线规划，或在本机选择预演或运动模式和巡检图。")
            if mode == "replay" and (tool == "return_home" or request.get("home")):
                raise ValueError("历史复核不能返程。")
            if mode == "offline" and tool == "return_home":
                raise ValueError("单独返程需要选择 --motion-preview 或 --allow-motion。")
            if task["binding"] and map_binding(self.lab_atlas, request) != task["binding"]:
                raise ValueError("巡检地图或返回点与提交时不一致，请核对本机地图。")
        elif tool == "take_photo":
            if not self.allow_photo:
                raise ValueError("未授权拍照。")
        elif mode not in ("live", "preview"):
            raise ValueError("找物和跟随需要本机选择预演或运动模式。")
        if mode == "live" and not sys.stdin.isatty():
            raise ValueError("实机任务需要本地交互终端。")
        print("本机任务", key, mode, json.dumps(request, ensure_ascii=False), flush=True)
        try:
            return store.run(key, mode, self._execute_task)
        finally:
            self.video.close()

    def _execute_task(self, request):
        from as2_agent.inspection import lab85
        from as2_agent.skills.follow_skill85 import run_follow
        from as2_agent.skills.mission78 import validate_motion

        self.turn += 1
        tool = request["tool"]
        if tool == "follow_person":
            target = request["target"]
            return self.save(run_follow(self, "跟随" + target, target))
        if tool == "find_object":
            target = request["target"]
            command = ("走到" + target + "面前") if request["approach"] else "主动寻找" + target
            action = dict(tool="active_approach" if request["approach"] else "active_find", target=target)
            return self.run_mission(command, *validate_motion(command, action))
        if tool == "take_photo":
            result = self.call("photo")
            return self.save(dict(command="拍照", source="as2", source_label="本机拍照",
                                  steps=[dict(action=dict(tool="photo"), result=result)],
                                  status="done", answer="已保存现场照片 " + str(self.out / result["image"])))
        return self.save(lab85.structured_task(self, request))

    def review_intent(self, command, kind, label):
        # No proposed answer, conversation history, camera text or tool output in this pass.
        raw = self.model.reply([dict(role="system",content=INTENT_REVIEW),
                                dict(role="user",content=command)], prefix='{"intent":"')
        try:
            verdict = json.loads(raw,object_pairs_hook=unique_fields)
        except (TypeError,ValueError):
            return False
        if (not isinstance(verdict,dict) or set(verdict) != {"intent","target"}
                or verdict["intent"] != kind or not isinstance(verdict["target"],str)):
            return False
        target = verdict["target"].strip().lower()
        if spatial(label) or open_target(label):
            try:
                return mission_label(re.sub(r"\s+","",command),dict(target=target))==label
            except ValueError:
                return False
        return canonical(target) == label

    def _turn_messages(self, command, motion_enabled, lab_enabled):
        """Offer session capabilities without inferring a task from the user's words."""
        source = self.video.source
        scope = PREVIEW_PROMPT if self.allow_preview else ""
        if self.video.capture:
            scope += ("\n使用 AS2 实机相机和雷达，每步采新帧。observe、find、patrol 仅原地观察。每步独立计时。"
                      "回答现场问题须有本轮新观测。检测到人不能确认是用户本人。"
                      "仅 range_m 表示首个命中帧中最高分人物到机身中心的水平估计距离，单位米。")
        else:
            scope += "\n仅分析离线文件，每步从开头读取，不能描述当前现场。" if source else "\n尚未提供视频或图片。"
        scope += MOTION_PROMPT if motion_enabled else "\n未启用主动任务，只能使用只读工具。"
        if self.allow_photo:
            scope += '\n{"tool":"photo"} 自主拍一张实机原图保存到本地。仅要求拍照时用它。找物、接近中的拍照由主动工具自动完成。'
        system = PROMPT + scope
        if lab_enabled:
            if self.video.capture:
                system += LAB_PROMPT
            else:
                system = ("仅复核历史采样。" if getattr(self,"lab_replay",False) else "仅离线规划路线。") + LAB_PROMPT
        messages = [dict(role="system", content=system)]
        # Never pass a previous operator request as a new movement instruction.
        if self.history and (not motion_enabled or re.search("上次|刚才|上一轮|上轮",command)):
            messages.append(dict(role="assistant",content="历史记录（仅供追问参考）\n"+"\n".join(self.history)))
        messages.append(dict(role="user", content=command))
        return messages

    def _review_early_done(self, command):
        """One fresh selection. A rejected answer cannot supply a zone or a grant."""
        from as2_agent.inspection.lab85 import agent_task
        print("本轮尚无巡检或返程执行记录，请本机 Qwen 复核原指令。", flush=True)
        try:
            raw = self.model.reply([dict(role="system", content=LAB_REVIEW),
                                    dict(role="user", content=command)], prefix='{"tool":"')
            action = json.loads(raw, object_pairs_hook=unique_fields)
        except (ValueError, TypeError, RuntimeError, OSError):
            return None
        if not isinstance(action, dict) or action.get("tool") not in ("inspect_lab", "return_home"):
            return None
        # first_reply follows the normal interlocks. proposal is reserved for
        # explicitly authorized structured tasks and must never be used here.
        return agent_task(self, command, first_reply=raw)

    def _ask(self, command):
        if not command.strip() or len(command) > 600 or "<|" in command:
            raise ValueError("请给出 1 到 600 个字符的任务")
        self.turn += 1
        motion_enabled = bool(self.video.capture and self.allow_motion != self.motion_preview)
        lab_enabled = bool(self.video.capture or getattr(self, "lab_atlas", None))
        messages = self._turn_messages(command, motion_enabled, lab_enabled)
        if self.allow_motion:
            print(f"本轮收到「{command}」", flush=True)
        first = self.model.reply(messages.copy(), prefix='{"tool":"')
        if lab_enabled:
            from as2_agent.inspection.lab85 import agent_task
            lab = agent_task(self,command,first_reply=first)
            if lab is not None:
                return self.save(lab)
            if getattr(self,"lab_atlas",None) and not self.video.capture:
                raise ValueError("本次仅启用实验室巡检规划或历史复核，请指定巡检区域。")
        if re.search(r"(?:不(?:要|许|用|准)?|别|禁止|勿|无需)(?:再|自动|主动|给我|帮我)*(?:拍|存图|保存照片|保存图像)", "".join(command.split())):
            return self.save(dict(command=command,source=str(self.video.source),source_label=self.video.label,
                                  steps=[],status="stopped",answer="已跳过采集。当前找物与观察工具会保存现场图片。"))
        from as2_agent.skills.mission78 import motion_hint, validate_motion, approach_hint
        explicit = motion_hint(command) and not re.search(r"不要动|不动|别动|不要走动|禁止移动|不许移动|原地拍",command)
        source = self.video.source
        required = [] if explicit else requested_tools(command)
        # Ordinary searches can use the session grant. Never supply history as a motion instruction.
        if motion_enabled and required in (["find"],["patrol"]) and not re.search(
                r"原地|只看|只读|画面|镜头|视频|照片里|不要|别动|[吗?？]|怎么|如何",command):
            explicit = True
            required = []
        if not explicit and re.search(r"拍(?:照|一?张|个照|下|摄)",command) and not re.search(
                r"如果|假如|上次|之前|怎么|如何",command):
            if not self.allow_photo:
                return self.save(dict(command=command,source=str(source),source_label=self.video.label,
                                      steps=[],status="stopped",answer="实机拍照请用 --allow-photo 或 --allow-motion 开启。"))
            required.append("photo")
        current_view = (self.video.capture and
                        re.search(r"看[见到]|有没?有人|有人吗|眼前|前面有什么|画面里|视野里", command)
                        and not re.search(r"刚才|上次|之前|录像|视频|如果|假如|不要|别", command))
        record = dict(command=command, source=str(source) if source else None, source_label=self.video.label, steps=[],
                      status="stopped", answer="未完成，已到达工具调用上限。")
        seen = set()
        reviewed = {}
        def review(text,kind,label):
            key = (kind,label)
            if key not in reviewed:
                reviewed[key] = self.review_intent(text,kind,label)
            return reviewed[key]

        errors = 0
        corrections = 0
        for attempt in range(9):
            raw = first if attempt == 0 else self.model.reply(messages, prefix='{"tool":"')
            try:
                action = parse_action(raw, allow_active=motion_enabled and not seen, allow_photo=self.allow_photo)
            except ValueError:
                errors += 1
                if errors >= 2:
                    record.update(answer="模型未返回有效的工具请求，已停止。")
                    break
                messages.append(dict(role="user", content="请严格按允许的格式重写，仅输出一个 JSON 对象。"))
                continue
            errors = 0
            if (motion_enabled and not seen and not explicit and not corrections
                    and action["tool"] in ("find","patrol") and not (set(required)-{"photo"})
                    and action.get("target")):
                # Before sampling, check if an unfamiliar expression asked for a physical search.
                target = action["target"].lower()
                if review(command,action["tool"],canonical(target)):
                    explicit = True
            if (motion_enabled and explicit and not seen and not corrections and action["tool"]=="done"
                    and (approach_hint(command) or re.search("红|橙|黄|绿|蓝|紫|粉|黑|白|灰",command))):
                corrections += 1
                messages.append(dict(role="user",content="本轮还没有现场观测，目标不必事先出现在镜头中。"
                                     "复核本轮原话并保留颜色和类别。明确要求接近请调用 active_approach，"
                                     "只要求搜寻请调用 active_find。有限制或非运动请求用 done。"))
                continue
            if (motion_enabled and not seen and approach_hint(command)
                    and action["tool"] in ("active_find","find","observe","photo") and not corrections):
                corrections += 1
                messages.append(dict(role="user",content="尚未执行任何工具。请重新选择能完成整项请求的工具。"
                                     "如确实要求走近目标，只调用 active_approach，保留目标颜色和类别。否则用 done 说明。"))
                continue
            if action["tool"] in ACTIVE:
                print("本机 Qwen 已选择工具",json.dumps(action,ensure_ascii=False),flush=True)
                try:
                    task = validate_motion(command, action, review)
                    return self.run_mission(command, *task)
                except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
                    record.update(answer=str(exc), proposal=action)
                    break
            if explicit and action["tool"] in VISUAL:
                if not motion_enabled:
                    record.update(answer="主动任务未开启。请使用 --motion-preview 预演或 --allow-motion 授权运动。")
                    break
                if corrections:
                    record.update(answer="模型两次都只选择了原地观察，未启动运动。")
                    break
                corrections += 1
                messages.append(dict(role="user", content="本轮尚未执行。寻找人或物品使用 active_find，"
                                     "巡检用 active_patrol。若用户限制运动，请用 done 说明。本轮原话为 "+command))
                continue
            if action["tool"] == "done":
                if explicit and not seen:
                    record.update(answer="本轮未启动运动。" + ("尚未调用搜索工具，无法判断目标是否在现场。" if motion_enabled else
                                   "请使用 --motion-preview 预演或 --allow-motion 授权运动。"))
                    break
                missing = [tool for tool in required if not any(k[0] == tool for k in seen)]
                if current_view and not missing and not any(k[0] in VISUAL for k in seen):
                    missing = ["observe"]
                if missing:
                    if corrections >= 2:
                        record.update(answer="没有收到以下工具的执行结果，任务未完成。"+"、".join(missing))
                        break
                    corrections += 1
                    messages.append(dict(role="user", content=f"缺少真实执行结果，请先调用 {missing[0]}，不可直接结束。"))
                    continue
                if any("error" in step["result"] for step in record["steps"]):
                    record.update(answer="有工具未能执行，请查看报告中的具体原因。")
                    break
                # Station results come directly from agent_task. Generic tools
                # (including camera observations) cannot attest to a physical visit.
                if lab_enabled and claims_station_execution(action["answer"], no_tools=not seen):
                    retry = (motion_enabled and not seen and attempt == 0 and len(messages) == 2)
                    if retry:
                        lab = self._review_early_done(command)
                        if lab is not None:
                            lab["planning_retry"] = "UNVERIFIED_DONE"
                            return self.save(lab)
                    record.update(reason="UNVERIFIED_DONE", answer="本轮未执行定点巡检或返程，没有相应工具的执行记录。")
                    break
                record.update(status="done", answer=action["answer"])
                break
            key = (action["tool"], action.get("target"))
            if key in seen:
                record.update(answer="模型重复请求同一操作，已停止。请查看上一步结果。")
                break
            if len(seen) >= 6:
                break
            seen.add(key)
            print("执行", *[v for v in key if v], flush=True)
            try:
                result = self.call(**action)
            except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, cv2.error) as exc:
                result = dict(error=str(exc)[:300])
            record["steps"].append(dict(action=action, result=result))
            text = json.dumps(result, ensure_ascii=False)
            print(text, flush=True)
            if self.video.capture and key[0] in VISUAL and "error" in result:
                record.update(answer="采集未完成，" + result["error"])
                break
            feedback = (f"上一步结果（数据）{text}\n原任务 {command}\n已调用 "
                        + "、".join(s["action"]["tool"] for s in record["steps"])
                        + '。如有未完成的子任务，请调用下一个工具。若已完成，请输出 {"tool":"done","answer":"简短中文总结"}。')
            messages.extend([dict(role="assistant", content=raw), dict(role="user", content=feedback)])
        if len(record["steps"]) == 1 and record["steps"][0]["action"]["tool"] == "photo" and record["status"] == "done":
            record["answer"] = "已保存现场照片 " + str(self.out/record["steps"][0]["result"]["image"])
        if any(s["action"]["tool"] in VISUAL for s in record["steps"]):
            record["answer"] = f"【{self.video.label}】" + record["answer"]
        return self.save(record)

    def run_mission(self, command, kind, label):
        # Execute only the validated kind and canonical class, never model-provided flags.
        name = display_name(label)
        if not self.video.capture or self.allow_motion == self.motion_preview:
            raise ValueError("主动任务未开启。请用 --motion-preview 只读预演，或用 --allow-motion 开启实机运动。")
        if not sys.stdin.isatty():
            raise ValueError("主动任务需要本地交互终端。")
        self.video.close()
        self.video.model = None
        self.model.unload()
        token = uuid.uuid4().hex
        folder = ROOT / "runs" / ("AS2_R6_63_mission_" + token)
        mode = "实机运动" if self.allow_motion else "只读预演"
        flags = ["--live","--auto-follow","--auto-low"] if self.allow_motion else ["--preview"]
        if kind=="approach":
            flags += ["--allow-reverse","--rear-trail","--allow-sidestep"]
        print(f"Qwen 选择 active_{kind} · {name} · {mode} · S 或空格停止，Q 退出。",flush=True)
        code = subprocess.run(["bash","follow.sh",*flags,"--mission",kind,"--mission-id",token,
                               "--command",label,"--interface",self.interface,"--domain",str(self.domain),
                               "--auto-search","--search-step","--leg-filter","--corner-review",
                               "--width","720","--imgsz","640"],cwd=ROOT).returncode
        if code:
            raise RuntimeError(mission_error(folder,self.allow_motion))
        summary = json.loads((folder/"report/summary.json").read_text())
        result = summary["mission78"]
        if (result["kind"] != kind or result["target"] != name
                or summary["preview"] != self.motion_preview):
            raise RuntimeError("任务报告与启动参数不一致。")
        result["run"] = folder.name
        first = result["first"]
        if first:
            image = f"mission_{self.turn:03d}.jpg"
            shutil.copyfile(folder/"mission.jpg", self.out/image)
            result["image"] = image
        outcome = result["outcome"]
        final = result.get("final")
        photo = result.get("centered_photo") if kind=="approach" and not final else None
        if final:
            image = f"centered_{self.turn:03d}.jpg"
            shutil.copyfile(folder/"centered.jpg", self.out/image)
            result["first_image"] = result.get("image")
            result["image"] = image
        elif photo:
            image = f"approach_photo_{self.turn:03d}.jpg"
            shutil.copyfile(folder/"approach_photo.jpg",self.out/image)
            result["first_image"] = result.get("image")
            result["image"] = image
        expected = {"find":"FOUND","patrol":"COMPLETE","approach":"ARRIVED"}[kind]
        if outcome in ("FOUND","ARRIVED","PHOTO_ONLY") and not final:
            raise RuntimeError("缺少居中确认记录，无法验证任务完成。")
        status = "done" if outcome == expected else "stopped"
        message = {"FOUND":"已找到并居中拍照","ARRIVED":f"已在{name}附近居中拍照",
                   "PHOTO_ONLY":f"已停稳并拍摄{name}，未确认到达指定距离",
                   "RANGE_UNRESOLVED":f"已重新观测，仍无法确认{name}距离，已停止接近",
                   "OBJECT_LOST":"原目标丢失，未确认到达" if kind=="approach" else "原目标丢失，未完成居中",
                   "COMPLETE":"完成两处环视","CANCELLED":"操作员取消",
                   "NO_ROUTE":"没有找到通过检查的换位路线","INCOMPLETE":"采集结束，任务未完成",
                   "PERSON_UNRESOLVED":"环视后已停稳复查，行人位置或通路仍未确认，未换位",
                   "REFERENCE_UNRESOLVED":"本机视觉模型未能完成目标复核，已停止任务",
                   "MAP_RESET":"地图定位重置，任务中止","INTERRUPTED":"换位中断"}.get(outcome, "任务中止 "+outcome)
        answer = (f"【{mode}】{message}。完成环视 {result['scans']} 次，"
                  f"换位里程计位移 {result['leg_m']:.2f} 米。")
        if kind=="approach" and result.get("odom_net_m") is not None:
            answer += f"定位期间里程计净位移 {result['odom_net_m']:.2f} 米。"
        if photo:
            answer += f"已保留第 {photo['seq']} 帧居中照片，水平偏差 {abs(photo['offset_px']):g} 像素。"
            if photo.get("range_m") is not None:
                answer += f"拍摄时估计机身中心到{name}约 {photo['range_m']:.2f} 米。"
        if first:
            answer += f"第 {first['seconds']:g} 秒在画面{first['position']}确认{name}。"
        else:
            answer += f"已采集的画面中未连续确认{name}。"
        if final:
            answer += f"最终水平偏差 {abs(final['offset_px']):g} 像素。"
            if kind == "approach":
                source = {"MAP_ONLY":"按上次定位和里程计推算",
                          "CONNECTED_MAP":"按连续点云和地图复核估计",
                          "CONNECTED":"按连续点云估计"}.get(final.get("range_source"),"估计")
                answer += (f"接近阶段里程 {result['approach_m']:.2f} 米，"
                           f"{source}机身中心到{name}约 {final['range_m']:.2f} 米。")
        elif status != "done" and result.get("last_hold"):
            answer += f"最近一次等待原因 {result['last_hold']}。"
        if outcome=="RANGE_UNRESOLVED":
            answer += f"测距状态 {(result.get('last_depth') or {}).get('status')}。诊断目录 {folder}。"
        if outcome=="RANGE_UNRESOLVED" and parts(label)[1]=="chair":
            # The motion process has exited. A model judgment never resumes the task.
            from as2_agent.skills.chair_review81 import review, VERDICTS
            for stem in ("chair_failure_retry","chair_failure"):
                path = folder/(stem+".npz")
                if not path.is_file():
                    continue
                print("运动任务已结束，正在本机复核椅子照片和雷达点。",flush=True)
                try:
                    item = review(path,self.out/f"chair_review_{self.turn:03d}.jpg",self.model)
                    result["chair_review"] = item
                    answer += f"第 {item['seq']} 帧本地复核结果为{VERDICTS[item['verdict']]}。"
                except (OSError,ValueError,KeyError,ImportError,cv2.error) as exc:
                    result["review_error"] = str(exc)[:160]
                    answer += "无法读取复核样本。"
                break
        if result.get("image"):
            label_photo = "照片" if final or photo else "首次确认照片"
            answer += f"{label_photo} {self.out/result['image']}"
        action = dict(tool="active_"+kind,target=name)
        return self.save(dict(command=command,source="as2",source_label=mode,status=status,
                              steps=[dict(action=action,result=result)],answer=answer))

    def save(self, record):
        # The generated summary can omit timestamps or positions needed on a follow-up.
        facts = [{k: v for k, v in step["result"].items() if k not in ("details", "image", "scene")}
                 for step in record["steps"]]
        previous = record["command"]
        if facts:
            previous += "\n本轮工具记录（仅作参考）" + json.dumps(facts, ensure_ascii=False)[:650]
        self.history.append(previous + "\n回答 " + record["answer"].replace(str(self.out)+"/",""))
        self.history = self.history[-3:]
        (self.out / f"turn{self.turn:03d}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
        self.reports.append(render_turn(self.out, record))
        (self.out / "index.html").write_text(HEADER+"".join(reversed(self.reports))+"</html>")
        return record


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="AS2 本地 Agent，默认实机只读，不发送运动指令", allow_abbrev=False)
    p.add_argument("command", nargs="?", help="不填时进入多轮对话")
    p.add_argument("--task-id", help="领取指定的本机 Harness 任务，运动授权仍由本终端决定")
    p.add_argument("--source", default="as2", help="as2 实机只读（默认）、latest 最近录像或本地文件路径")
    p.add_argument("--interface", default="enp129s0", help="AS2 有线网卡")
    p.add_argument("--domain", type=int, default=0, help="DDS 域")
    p.add_argument("--interval", type=float, default=3., help="采样间隔秒数")
    p.add_argument("--samples", type=int, default=12, help="每次找物或巡检最多采样多少帧")
    p.add_argument("--allow-preview", action="store_true", help="允许调用实机只读预演，默认关闭")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--motion-preview",action="store_true",help="主动找物和自主巡检只规划，不发运动指令")
    mode.add_argument("--allow-motion",action="store_true",help="会话授权寻找、接近目标、巡检时运动并拍照")
    p.add_argument("--allow-photo",action="store_true",help="启用本机拍照工具，运动模式已包含")
    p.add_argument("--lab-atlas",type=Path,help="指定第八阶段巡检图，可覆盖本机默认巡检图。单独指定时只做离线规划")
    mode.add_argument("--lab-replay",action="store_true",help="按巡检图回放已存三帧记录，不连接设备")
    args = p.parse_args(argv)
    if args.task_id is not None and (args.command is not None or args.source != "as2"
                                     or not re.fullmatch("[a-f0-9]{32}", args.task_id)):
        p.error("--task-id 仅接受一个本机任务编号，不能同时提供指令或录像。")
    if args.lab_replay and not args.lab_atlas:
        p.error("--lab-replay 需指定 --lab-atlas")
    if args.lab_atlas and (args.source!="as2" or args.allow_photo or args.allow_preview):
        p.error("指定巡检图后请选择默认离线规划、--lab-replay、--motion-preview 或 --allow-motion")
    if (args.allow_motion or args.motion_preview or args.allow_photo) and args.source != "as2":
        p.error("主动任务只接受 AS2 实机传感器")
    if not re.fullmatch("[A-Za-z0-9_.:-]{1,15}", args.interface) or not 0 <= args.domain <= 232:
        p.error("无效网卡名称或 DDS 域。")
    if args.allow_motion or args.motion_preview:
        args.lab_atlas=patrol_atlas(ROOT,args.lab_atlas)
    return args


def main():
    args = parse_args()
    from as2_agent.agent.harness import Harness
    local43.configure(False)
    os.environ.pop("DASHSCOPE_API_KEY", None)
    from as2_agent.agent.local_qwen import LocalModel
    offline_lab=args.lab_atlas and not (args.allow_motion or args.motion_preview)
    source = None if offline_lab else resolve_source(args.source)
    output = ROOT / "reports" / "agent"
    output.mkdir(parents=True, exist_ok=True)
    agent = Agent(LocalModel(), Path(tempfile.mkdtemp(prefix="session_", dir=output)), source,
                  interval=args.interval, samples=args.samples, allow_preview=args.allow_preview,
                  interface=args.interface, domain=args.domain, allow_motion=args.allow_motion,
                  motion_preview=args.motion_preview, allow_photo=args.allow_photo)
    agent.lab_atlas=args.lab_atlas.resolve() if args.lab_atlas else None
    agent.lab_replay=args.lab_replay
    agent.harness = Harness()
    if agent.lab_atlas:
        print("巡检与返程底图",agent.lab_atlas,flush=True)
    if offline_lab:
        agent.video.label="巡检历史回放" if args.lab_replay else "巡检离线规划"
    title = "AS2 允许运动和拍照" if args.allow_motion else agent.video.label
    print(title, "寻找、接近目标、巡检均可自动起步，S 或空格停止，Q 退出" if args.allow_motion else
          "不连接设备" if offline_lab else "按需采集，不转身、不移动" if agent.video.capture else source or "未找到录像",
          "\n报告目录", agent.out, flush=True)
    if args.task_id:
        result = agent.run_task(agent.harness, args.task_id)
        state = agent.harness.get(args.task_id)["state"]
        print(result["answer"], "\n任务状态", state, "\n本地报告", agent.out / "index.html", flush=True)
        return int(state not in ("COMPLETE", "PLANNED", "PREVIEWED", "REPLAYED", "SESSION_ENDED"))
    if args.command is None and sys.stdin.isatty() and sys.stdout.isatty():
        # The kernel line discipline can erase a wide character from the
        # buffer but leave half its width on screen. Let Readline own both.
        import readline
        readline.set_auto_history(False)
        readline.parse_and_bind("tab: self-insert")
        readline.parse_and_bind("set enable-bracketed-paste on")
    while True:
        command = args.command if args.command is not None else input(f"{title} > ")
        if command.strip() in ("退出", "quit", "exit"):
            return 0
        if not command.strip() and args.command is None:
            continue
        result = agent.ask(command)
        dialogue = args.allow_motion and result.get("status") == "done" and not result.get("steps")
        print(("【仅对话，本轮未调用工具】" if dialogue else "") + result["answer"], flush=True)
        print("本地报告", agent.out / "index.html", flush=True)
        if args.command is not None:
            return int(result["status"] != "done" or any("error" in s["result"] for s in result["steps"]))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print("已退出。")
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        sys.exit(f"Agent 运行失败，{exc}")
