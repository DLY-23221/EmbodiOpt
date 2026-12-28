"""Local object proposals. A mask alone never confirms an open-vocabulary item."""
import cv2
import numpy as np

from as2_agent.agent.vision import REPORT_CONF
from identity43 import overlap
from as2_agent.skills.target82 import color_pixels, regions


def silhouettes(frame):
    """Closed contours at reduced resolution for objects missing from the detector."""
    h,w = frame.shape[:2]
    scale = min(1.,640/w)
    gray = cv2.cvtColor(cv2.resize(frame,None,fx=scale,fy=scale),cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),45,120)
    edges = cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_ = cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours,key=cv2.contourArea,reverse=True)[:40]:
        x,y,a,b = cv2.boundingRect(c)
        if min(a,b)<12 or min(x,y)<1 or x+a>=gray.shape[1] or y+b>=gray.shape[0]:
            continue
        area = cv2.contourArea(c)
        if not 160<=area<=.28*gray.size or area/(a*b)<.60:
            continue
        c = np.rint(c/scale).astype(np.int32)
        l,t,dx,dy = cv2.boundingRect(c)
        mask = np.zeros((h,w),np.uint8)
        cv2.drawContours(mask,[c],0,1,-1)
        yield dict(box=[l,t,l+dx,t+dy],source="CONTOUR",confidence=round(area/(a*b),4)),mask


def proposals(frame,boxes,masks,people,color):
    """Mix generic detector masks with independent regions, retaining pixel support."""
    pixels = color_pixels(frame,color) if color else None
    human = np.zeros(frame.shape[:2],np.uint8)
    for _,m in people:
        if m is not None:
            human[m>0] = 1
    if color:
        pixels[human>0] = 0
    selected = []
    def add(box,mask):
        if mask is None or box["confidence"]<REPORT_CONF:
            return
        l,t,r,b = box["box"]
        if min(r-l,b-t)<12 or min(l,t)<0 or r>frame.shape[1] or b>frame.shape[0]:
            return
        if any(overlap(box["box"],other["box"])>.50 for other,_ in selected):
            return
        inside = mask[t:b,l:r]>0
        count = int(inside.sum())
        if count<120 or human[t:b,l:r][inside].any():
            return
        if color and np.count_nonzero(pixels[t:b,l:r][inside])<.25*count:
            return
        # Match the submitted candidate across frames, including while Qwen is busy.
        patch = cv2.resize(frame[t:b,l:r],(16,16),interpolation=cv2.INTER_AREA)
        signature = cv2.resize(patch,(4,4),interpolation=cv2.INTER_AREA).flatten().tolist()
        selected.append((dict(box,signature84=signature),mask))
    for box,mask in sorted(zip(boxes,masks),key=lambda pair:-pair[0]["confidence"]):
        add(box,mask)
        if len(selected)>=4:
            break
    if color:
        extra = regions(pixels)
    else:
        # A name without a colour can also have a strong, unlabelled colour region.
        # Reserve at least two slots for objects with no saturated pixels.
        saturated = cv2.inRange(cv2.cvtColor(frame,cv2.COLOR_BGR2HSV),(0,85,65),(179,255,255))
        saturated[human>0] = 0
        for box,mask in regions(saturated):
            add(box,mask)
            if len(selected)>=6:
                break
        extra = silhouettes(frame)
    for box,mask in extra:
        add(box,mask)
        if len(selected)>=8:
            break
    return [b for b,_ in selected],[m for _,m in selected]
