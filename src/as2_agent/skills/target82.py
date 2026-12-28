"""Active target names, detector selection and same-frame appearance evidence."""
import re
import cv2
import numpy as np

from as2_agent.agent.vision import NAMES, ALIASES, EN

COLORS = {"red":"红","orange":"橙","yellow":"黄","green":"绿","blue":"蓝",
          "purple":"紫","pink":"粉","white":"白","black":"黑","gray":"灰"}
BASES = {**NAMES,"object":"物品"}
LABELS = dict(BASES)
for color,word in COLORS.items():
    for key,name in BASES.items():
        LABELS[color+":"+key] = word+"色"+name if key!="person" else "穿"+word+"色上衣的人"
ALIASES82 = {**ALIASES,"消火栓":"fire hydrant","物品":"object","物体":"object","东西":"object",
             "物件":"object","物什":"object","人员":"person","女生":"person","男生":"person"}
NOUNS = {**ALIASES82,**{x.replace(" ",""):x for x in BASES}}
PILLAR = r"(?:柱子|柱|立柱|柱体|支柱)"
FRONT = re.compile(PILLAR+r"的?正?前[方面边]?的?(?=(?:[红橙黄绿蓝紫粉白黑灰]色的?)?(?:绿植|盆栽))")
for key,name in list(LABELS.items()):
    if key.rsplit(":",1)[-1]=="potted plant":
        LABELS["pillar_front/"+key] = "柱子前的"+name


def spatial(label):
    return label.startswith("pillar_front/")


def canonical(name):
    text = " ".join(name.strip().lower().split())
    if text in LABELS:
        return text
    if text in ALIASES82:
        return ALIASES82[text]
    if FRONT.match(text):
        return "pillar_front/"+canonical(FRONT.sub("",text,count=1))
    text = text.removeprefix("穿着").removeprefix("穿")
    for color,word in COLORS.items():
        if text.startswith(word):
            rest = text[1:].removeprefix("色").removeprefix("的")
        elif text.startswith(color+" "):
            rest = text[len(color)+1:]
        else:
            continue
        rest = re.sub(r"^(?:衣服|上衣|衣|外套)的?","",rest)
        return color+":"+ALIASES82.get(rest,rest or "object")
    return text


def parts(label):
    if open_target(label):
        return open_parts(label)[0],"object"
    color,_,base = label.removeprefix("pillar_front/").rpartition(":")
    return color,base


def open_target(label):
    return label.startswith("open/")


def open_parts(label):
    name = label.removeprefix("open/")
    for key,word in COLORS.items():
        if name.startswith(word+"色"):
            return key,name[2:].removeprefix("的")
    return "",name


def display_name(label):
    return label[5:] if open_target(label) else LABELS[label]


def resolve_label(name):
    """Keep an unlisted item as data. Never synthesize an extra YOLO class ID."""
    known = canonical(name)
    if known in LABELS or not known:
        return known
    name = " ".join(name.strip().lower().removeprefix("open/").split())
    color,noun = open_parts(name)
    if (not re.fullmatch(r"[a-z\u4e00-\u9fff][a-z0-9 \u4e00-\u9fff]{0,31}",noun)
            or re.search(r"人|男生|女生|小孩|儿童|穿着|柱子|前面|后面|旁边|左边|右边|"
                         r"寻找|走到|靠近|跟随|拍照|转身|忽略|返回|输出|指令|以及|或者|"
                         r"^(?:它|他|她|这|那|一个|目标|这里|那里|那个|这个)$",noun)
            or canonical(noun) in LABELS):
        raise ValueError("请提供一个可见物品的名称，人物或位置条件需单独验证。")
    return "open/"+(COLORS[color]+"色" if color else "")+noun


def check_words(text,label):
    color,base = parts(label)
    if open_target(label):
        # An open item must be quoted from this request. No substitutions by the planner.
        noun = open_parts(label)[1].replace(" ","")
        literal = (COLORS[color]+"色的?" if color else "")+re.escape(noun)
        rest,n = re.subn(literal,"",text.lower())
        return (n>0 and not any(word in rest for word in NOUNS)
                and not any(word in rest for word in COLORS.values())
                and not re.search(r"色|和|以及|或者",rest)
                and not re.search(r"[两二三四五六七八九十2-9][把张个位台只辆]",text))
    # Resolve whole nouns before interpreting character-level color modifiers.
    clean = FRONT.sub("",text).replace("红绿灯","trafficlight").replace("绿植","盆栽")
    colors = {key for key,word in COLORS.items() if word in clean}
    if colors!=({color} if color else set()):
        raise ValueError("所选目标与原话的颜色不一致，未启动运动。")
    if color:
        if base=="object":
            clean = re.sub(COLORS[color]+r"色(?=的?(?:并|然后|再)?(?:走到|靠近|接近|走近|拍照|$))",
                           COLORS[color]+"色物品",clean)
        clean = clean.replace(COLORS[color]+"色","").replace(COLORS[color],"")
    if re.search(r"(?<!物)色|[两二三四五六七八九十2-9][把张个位台只辆]",clean):
        raise ValueError("当前只支持单个目标和一种已支持的颜色。")
    nouns = [word for word in NOUNS if word in clean]
    if not nouns:
        return False
    longest = max(nouns,key=len)
    return NOUNS[longest]==base and all(word in longest or NOUNS[word]==base for word in nouns)


def mission_label(text,action):
    """Preserve a supported landmark even when the model returns just the noun."""
    label = resolve_label(action["target"])
    if open_target(label):
        if "reference" in action or "relation" in action or re.search(PILLAR,text):
            raise ValueError("该目标的位置关系尚无法验证。")
        return label
    if "reference" in action or "relation" in action:
        if (action.get("reference") not in ("柱子","柱","立柱","pillar")
                or action.get("relation") not in ("前","前面","前方","in_front_of")):
            raise ValueError("当前无法验证这个参照物或位置关系，未启动搜索。")
        label = "pillar_front/"+label.removeprefix("pillar_front/")
    if FRONT.search(text):
        label = "pillar_front/"+label.removeprefix("pillar_front/")
    elif spatial(label) or re.search(PILLAR,text):
        raise ValueError("原话与可验证的位置条件不一致，未启动搜索。")
    if label not in LABELS:
        raise ValueError("当前无法验证该目标与柱子的位置关系，未启动搜索。")
    return label


def configure(vision,label,classes=()):
    _,base = parts(label)
    vision.mission_label = base
    # Only request the target. For an open object search exclude class 0
    # (person). Tracking a person remains available when explicitly requested.
    if base=="person":
        vision.detector_classes = sorted(set(classes) | {0})
    else:
        vision.detector_classes = list(range(1,len(EN))) if base=="object" else [EN.index(base)]


def color_pixels(bgr,color):
    hsv = cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)
    if color=="black":
        return cv2.inRange(hsv,(0,0,0),(179,255,53))
    if color in ("gray","white"):
        lo,hi = (54,184) if color=="gray" else (185,255)
        return cv2.inRange(hsv,(0,0,lo),(179,53,hi))
    lo,hi = {"red":(0,9),"orange":(10,21),"yellow":(22,35),"green":(36,84),
             "blue":(85,128),"purple":(129,149),"pink":(150,169)}[color]
    pixels = cv2.inRange(hsv,(lo,65,54),(hi,255,255))
    if color=="red":
        pixels |= cv2.inRange(hsv,(170,65,54),(179,255,255))
    return pixels


def regions(pixels):
    # Unclassified, saturated items can be detected without a COCO label.
    # Limit the number of full-resolution masks held per frame.
    binary = cv2.morphologyEx(pixels,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    contours,_ = cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    items = []
    for c in sorted(contours,key=cv2.contourArea,reverse=True):
        if cv2.contourArea(c)<550 or len(items)>=6:
            break
        x,y,w,h = cv2.boundingRect(c)
        if min(w,h)<16 or w*h>.45*pixels.size:
            continue
        patch = np.zeros((h,w),np.uint8)
        cv2.drawContours(patch,[c],0,1,-1,offset=(-x,-y))
        patch &= pixels[y:y+h,x:x+w]
        fill = cv2.countNonZero(patch)/(w*h)
        if fill<.35:
            continue
        mask = np.zeros_like(binary)
        mask[y:y+h,x:x+w] = patch
        items.append((dict(box=[x,y,x+w,y+h],confidence=round(fill,4),
                           source="COLOR_REGION",color_fraction=round(fill,4)),mask))
    return items


def observations(label,frame,boxes,masks,people):
    """The upstream detector supplies only the requested class, or all non-person classes."""
    color,base = parts(label)
    if open_target(label):
        from as2_agent.skills.open84 import proposals
        return proposals(frame,boxes,masks,people,color)
    if not color and base!="person":
        return boxes,masks
    pixels = color_pixels(frame,color) if color else None
    if color and base!="person":
        for _,person in people:
            if person is not None:
                pixels[person>0] = 0
    selected = []
    for i,(box,mask) in enumerate(zip(boxes,masks)):
        if mask is None:
            continue
        obs = dict(box)
        if base=="person":
            if i>=len(people) or not np.shares_memory(people[i][1],mask):
                continue
            obs["track_id"] = people[i][0]
            obs["person_index"] = i
        if color:
            l,t,r,b = obs["box"]
            if base=="person":
                height = b-t
                t,b = t+int(.20*height),t+int(.57*height)
            area = mask[t:b,l:r]>0
            count = int(area.sum())
            if count<120:
                continue
            fraction = np.count_nonzero(pixels[t:b,l:r][area])/count
            if fraction<.25:
                continue
            obs["color_fraction"] = round(fraction,4)
        selected.append((obs,mask))
    if (not any(b["confidence"]>=.60 for b,_ in selected)
            and base=="object" and color and color not in ("gray","white","black")):
        selected = regions(pixels)
    return [b for b,_ in selected],[m for _,m in selected]
