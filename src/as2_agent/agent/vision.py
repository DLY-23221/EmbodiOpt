"""Shared AS2 live and file analysis. The model cannot choose the source."""
from collections import Counter
from pathlib import Path
import json
import math

import cv2

from as2_agent import ROOT
STILLS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MOVIES = {".mp4", ".mkv", ".avi", ".mov", ".webm"}
# Only applies to Agent reports. Keep lower scores in the review list.
REPORT_CONF = .60
# The local yolo11s-seg checkpoint uses the COCO class order.
ZH = """
人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 红绿灯 消防栓 停车标志 停车计时器 长椅 鸟 猫 狗 马 羊 牛
大象 熊 斑马 长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 滑雪板 单板滑雪板 球 风筝 棒球棒 棒球手套
滑板 冲浪板 网球拍 瓶子 酒杯 杯子 叉子 刀 勺子 碗 香蕉 苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨
甜甜圈 蛋糕 椅子 沙发 盆栽 床 餐桌 马桶 电视 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱
烤面包机 水槽 冰箱 书 时钟 花瓶 剪刀 泰迪熊 吹风机 牙刷
""".split()
EN = """
person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|
elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|baseball glove|
skateboard|surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|
donut|cake|chair|couch|potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|oven|
toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush
""".replace("\n", "").split("|")
NAMES = dict(zip(EN, ZH, strict=True))
ALIASES = dict(zip(ZH, EN, strict=True))
ALIASES.update(行人="person", 人员="person", 人物="person", 水瓶="bottle", 矿泉水瓶="bottle",
               水杯="cup", 双肩包="backpack", 桌子="dining table", 绿植="potted plant",
               座椅="chair", 电脑椅="chair", 办公椅="chair", 电视机="tv")


def resolve_source(value):
    if value == "as2":
        return value
    if value == "latest":
        files = ROOT.glob("runs/AS2_*/media/first_person.mp4")
        return max((p for p in files if p.stat().st_size), key=lambda p: p.stat().st_mtime, default=None)
    path = Path(value).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in STILLS | MOVIES:
        raise ValueError("请选择本地图片或视频文件。")
    return path


def person_ranges(objects, raw, stamp):
    """Use the existing dual-projection torso estimator only on person masks."""
    from depth43 import estimate, project_pair
    from link43 import xyz
    points = projected = None
    for obj in objects:
        mask = obj.pop("_mask", None)
        if mask is None or obj["label"]!="person":
            continue
        if points is None:
            points = xyz(raw, stamp)
            projected = project_pair(points)
        report, _, _ = estimate(points, mask, projected39=projected)
        obj["depth"] = report["status"]
        if report["status"] == "OK":
            obj["range_m"] = report["range_m"]


class VideoTools:
    def __init__(self, source, out, interval, samples, *, interface="enp129s0", domain=0):
        if not 0.1 <= interval <= 3600 or not 1 <= samples <= 200:
            raise ValueError("抽帧间隔需在 0.1 到 3600 秒之间，采样数需在 1 到 200 之间。")
        self.source, self.out = source, out
        self.interface, self.domain = interface, domain
        self.interval, self.samples = interval, samples
        self.model = None
        self.serial = 0
        self.capture = None
        self.label = "离线文件" if source else "未指定文件"
        if source == "as2":
            from as2_agent.agent.capture import Capture
            self.capture = Capture(interface, domain, out)
            self.label = f"AS2 实机只读 · {interface} · DDS {domain}"

    def close(self):
        if self.capture:
            self.capture.close()

    def frames(self, limit, *, include_jpeg=False):
        if self.capture:
            if include_jpeg:
                yield from self.capture.frames(limit,self.interval,True)
            else:
                yield from self.capture.frames(limit,self.interval)
            return
        if self.source is None:
            raise ValueError("没有找到本机录像，请用 --source 指定本地录像或图片。")
        if self.source.suffix.lower() in STILLS:
            im = cv2.imread(str(self.source))
            if im is None:
                raise ValueError("图片解码失败")
            yield 0., im, {}, None
            return
        cap = cv2.VideoCapture(str(self.source))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise ValueError("无法读取视频帧率")
            last = -1
            for i in range(limit):
                index = max(last + 1, round(i * self.interval * fps))
                if index and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError("视频无法定位到指定帧")
                ok, im = cap.read()
                if not ok:
                    if i == 0:
                        raise ValueError("视频首帧读取失败")
                    break
                last = index
                yield round(index / fps, 3), im, {}, None
        finally:
            cap.release()

    def photo(self):
        """Save one fresh, unannotated camera frame in this session only."""
        if not self.capture:
            raise ValueError("拍照需要 AS2 实机相机。")
        self.serial += 1
        image = f"{self.serial:02d}_photo.jpg"
        for _, frame, meta, _ in self.frames(1):
            if not cv2.imwrite(str(self.out / image), frame):
                raise OSError("保存照片失败")
            return dict(source=self.label, image=image, received_at=meta["received_at"], seq=meta["seq"])
        raise RuntimeError("尚未收到新画面，未拍照。")

    def detect(self, im):
        if self.model is None:
            import torch
            from ultralytics import YOLO
            path = ROOT / "weights/yolo11s-seg.pt"
            if not path.is_file():
                raise ValueError("缺少本地 YOLO 模型")
            self.model = YOLO(str(path))
            self.device = 0 if torch.cuda.is_available() else "cpu"
        result = self.model.predict(im, conf=.40, imgsz=640, device=self.device, verbose=False,
                                    retina_masks=True)[0]
        objects = [dict(label=result.names[int(cls)], confidence=round(float(score), 3),
                     box=[int(v) for v in xyxy])
                for *xyxy, score, cls in result.boxes.data.cpu().tolist()]
        if result.masks is not None:
            for obj,mask in zip(objects,result.masks.data.cpu().numpy()):
                obj["_mask"] = mask
        return objects

    def scan(self, tool, target="", *, describe=None, spatial_model=None):
        from as2_agent.skills.target82 import display_name, resolve_label, observations, parts, spatial, open_target
        label = resolve_label(target)
        color_name,base = parts(label)
        opened = open_target(label)
        if opened and spatial_model is None:
            raise ValueError("未加载用于核对目标的本机视觉模型。")
        if tool == "patrol" and isinstance(self.source, Path) and self.source.suffix.lower() in STILLS:
            raise ValueError("巡检需要一段视频。")
        result = dict(source=self.label, sampled=0, hit_frames=0)
        peaks, review_frames = Counter(), Counter()
        records = []
        self.serial += 1
        prefix = f"{self.serial:02d}_{tool}"
        if label:
            result["target"] = display_name(label)
        frames = self.frames(1 if tool == "observe" else self.samples)
        try:
            for at, im, meta, raw in frames:
                if tool == "observe" and describe is not None:
                    result["scene"] = describe(im.copy())
                all_boxes = self.detect(im)
                detections = [o for o in all_boxes if not label or o["label"]==base
                              or (base=="object" and o["label"]!="person")]
                if color_name or opened:
                    people = [(None,o.get("_mask")) for o in all_boxes if o["label"]=="person"]
                    masks = [o.get("_mask") for o in detections]
                    detections,_ = observations(label,im,detections,masks,people)
                    for obj in detections:
                        obj.setdefault("label","object")
                objects = [o for o in detections if o["confidence"] >= REPORT_CONF]
                if objects and (spatial(label) or opened):
                    from as2_agent.skills.spatial83 import select_in_frame
                    if spatial_model is None:
                        raise ValueError("缺少本机视觉复核模型。")
                    n = select_in_frame(spatial_model,im,[o["box"] for o in objects],
                                        display_name(label) if opened else None) if len(objects)<=8 else 0
                    objects = [objects[n-1]] if n else []
                    if opened and objects:
                        objects[0].update(label=label,verified_by="QWEN")
                        objects[0].pop("signature84",None)
                    detections = objects
                if meta:
                    result.setdefault("first_received", meta["received_at"])
                    result["last_received"] = meta["received_at"]
                    person_ranges(objects, raw, meta["lidar_ns"])
                for obj in detections:
                    obj.pop("_mask",None)
                review = [o for o in detections if o["confidence"] < REPORT_CONF]
                review_frames.update({display_name(o["label"]) for o in review})
                peaks |= Counter(display_name(o["label"]) for o in objects)
                result["sampled"] += 1
                result["last_s"] = at
                image = None
                if detections or tool != "find" or self.capture:
                    image = f"{prefix}_{len(records):03d}.jpg"
                    for obj in detections:
                        x, y, x2, y2 = obj["box"]
                        color = (50,240,120) if obj["confidence"] >= REPORT_CONF else (40,170,250)
                        cv2.rectangle(im, (x,y), (x2,y2), color, 3)
                        cv2.putText(im, f"{obj['label']} {obj['confidence']:.2f}", (x,max(24,y-4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .75, color, 2)
                    if not cv2.imwrite(str(self.out / image), im):
                        raise OSError("保存截图失败")
                if objects:
                    if not result["hit_frames"]:
                        best = max(objects, key=lambda o: o["confidence"])
                        x, _, x2, _ = best["box"]
                        result.update(first_s=at, image=image)
                        if meta:
                            result["hit_received"] = meta["received_at"]
                            if base == "person":
                                result.update({k:best[k] for k in ("depth","range_m") if k in best})
                        if label:
                            side = min(2, int(1.5 * (x+x2) / im.shape[1]))
                            result.update(position=("左侧","中间","右侧")[side], confidence=best["confidence"])
                    result["hit_frames"] += 1
                records.append(dict(seconds=at, objects=objects, review=review, image=image, **meta))
                if tool == "find" and objects:
                    break
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            if not self.capture or not records:
                raise
            result["error"] = f"实机采样中断，已保留 {len(records)} 帧。{exc}"
        finally:
            if hasattr(frames,"close"):
                frames.close()
        result["max_in_one_frame"] = dict(peaks)
        if review_frames:
            result["review_frames"] = dict(review_frames)
        result["details"] = prefix + ".json"
        (self.out / result["details"]).write_text(json.dumps(records, ensure_ascii=False, indent=2))
        return result
