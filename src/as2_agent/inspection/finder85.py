"""Read-only, paired AS2 viewfinder for stationary lab inspections."""
from functools import lru_cache
import os
import sys
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from as2_agent.inspection.assets85 import ASSETS
from depth43 import project_pair, ROT, TL
from link43 import xyz

TITLE="AS2   /   INSPECTION CAMERA"
FRESH=.40
INK=(237,242,245)
MUTED=(164,184,193)
GREEN=(162,226,69)
AMBER=(65,194,255)
BG=(29,23,17)
LINE=(72,60,42)
# BGR. Near objects in amber, mid-range in mint and distant returns in blue.
COLORS=np.array([AMBER,(181,235,77),(255,168,82)],np.uint8)


class Burst:
    """Require explicit confirmation of a fresh view and three subsequent pairs."""
    def __init__(self):
        self.frames=[]
        self.cancelled=self.armed=False
        self.overlay=True
        self.last=self.after=self.taken=-float("inf")
        self.stamp=0
        self.good=False

    def reset(self):
        self.armed=False
        self.frames.clear()

    def key(self,key,now):
        if key in (27,ord("q"),ord("Q")):
            self.cancelled=True
            self.reset()
        elif key in (ord("l"),ord("L")):
            self.overlay=not self.overlay
        elif key in (ord("r"),ord("R")):
            self.reset()
        elif (key==32 and not self.armed and self.good and 0<=now-self.last<=FRESH):
            self.armed=True
            self.after=now
            self.taken=-float("inf")

    def feed(self,tc,stamp,ok,frame,now):
        if tc-self.last>FRESH+1e-6:
            self.reset()
        self.good=bool(ok and tc>self.last and stamp>self.stamp and 0<=now-tc<=FRESH)
        if not self.good:
            self.reset()
            return
        self.last,self.stamp=tc,stamp
        if self.armed and tc>self.after and tc-self.taken>=.50-1e-6 and len(self.frames)<3:
            self.frames.append(frame)
            self.taken=tc


@lru_cache(maxsize=6)
def _font(size):
    for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/truetype/arphic/uming.ttc","/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
        if Path(path).exists():
            return ImageFont.truetype(path,size)
    return ImageFont.load_default()


@lru_cache(maxsize=64)
def _glyph(text,size):
    face=_font(size)
    x,y,r,b=face.getbbox(text)
    mask=Image.new("L",(r-x,b-y))
    ImageDraw.Draw(mask).text((-x,-y),text,font=face,fill=255)
    return np.asarray(mask,dtype=np.float32)[:,:,None]/255.


def label(canvas,x,y,text,color=INK,size=17):
    alpha=_glyph(text,size)
    view=canvas[y:y+len(alpha),x:x+alpha.shape[1]]
    view[:]=view*(1-alpha)+np.asarray(color,dtype=np.float32)*alpha


def render(zone,image,points,seq,gap,overlay,state,reference=None):
    """The HUD is a separate buffer. The classifier only sees unmarked full frames."""
    hud=np.full((672,1280,3),BG,np.uint8)
    label(hud,20,18,"AS2  /  笨笨    ·    "+zone,INK,22)
    label(hud,365,21,"原地取景    /    只读",MUTED)
    if state:
        label(hud,985,20,state,AMBER if image is None else GREEN,19)
    if image is not None:
        cam=hud[64:586,16:944]
        cv2.resize(image,(928,522),dst=cam,interpolation=cv2.INTER_LINEAR)
        # Show the primary calibrated branch; do not extrapolate the outer FOV.
        _,base,uv,_=project_pair(points)
        visible=(uv[:,0]>=0)&(uv[:,0]<1920)&(uv[:,1]>=0)&(uv[:,1]<1080)
        count=int(visible.sum())
        if overlay and count:
            indices=np.flatnonzero(visible)[::max(1,(count+3499)//3500)]
            u,v=(uv[indices]*29//60).T
            color=COLORS[np.digitize(np.linalg.norm(base[indices,:2],axis=1),[1.5,3.])]
            cam[v,u]=color
            cam[v,np.minimum(927,u+1)]=color
        if zone=="会议室":
            if reference and reference.get("cells"):
                mask=np.zeros((7,12),np.uint8)
                for y,x in reference["cells"]:
                    mask[y+1,x+2]=1
                region=cv2.resize(mask,(928,522),interpolation=cv2.INTER_NEAREST)
                contours,_=cv2.findContours(region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(cam,contours,-1,GREEN,2)
            else:
                cv2.rectangle(cam,(155,75),(773,447),GREEN,2)
        cv2.drawMarker(cam,(464,261),(0,0,0),cv2.MARKER_CROSS,32,4)
        cv2.drawMarker(cam,(464,261),(255,255,255),cv2.MARKER_CROSS,30,2)
        for x in (32,896):
            for y in (30,492):
                cv2.line(cam,(x,y),(x+(24 if x<464 else -24),y),INK,2)
                cv2.line(cam,(x,y),(x,y+(24 if y<261 else -24)),INK,2)
        label(hud,960,71,"雷达俯视    ·    前方 ↑",INK,18)
        plot=hud[110:427,960:1264]
        plot[:]=(41,33,23)
        for x in range(8,304,48):cv2.line(plot,(x,0),(x,316),LINE,1)
        for y in range(298,0,-48):cv2.line(plot,(0,y),(303,y),LINE,1)
        body=points[np.isfinite(points).all(axis=1)]@ROT["CAD_Z90"].T+TL
        front=body[(body[:,0]>=0)&(body[:,0]<6.2)&(np.abs(body[:,1])<3.15),:2]
        x,y=np.rint([152-48*front[:,1],298-48*front[:,0]]).astype(int)
        plot[y,x]=COLORS[np.digitize(np.linalg.norm(front,axis=1),[1.5,3.])]
        cv2.fillConvexPoly(plot,np.array([[152,281],[143,306],[161,306]],np.int32),INK)
        for d in (1,3,5):
            cv2.putText(plot,str(d)+"m",(4,294-48*d),0,.40,INK,1,cv2.LINE_AA)
        label(hud,960,442,"点云距离    ·    每格 1 米",MUTED,15)
        for i,s in enumerate(("< 1.5 m","1.5–3 m","> 3 m")):
            label(hud,960+104*i,469,s,tuple(COLORS[i]),16)
        label(hud,960,505,f"点云 {len(points):,}    /    入画 {count:,}",INK if count else AMBER)
        label(hud,960,539,f"配对间隔  {gap:.1f} ms     #{seq}",MUTED,16)
        if count:
            label(hud,960,570,"相机叠加已开" if overlay else "相机叠加已关",GREEN,14)
        else:
            label(hud,960,570,"没有入画点，请调整视角",AMBER,14)
    else:
        count=0
        label(hud,395,305,"等待新鲜的相机和雷达配对画面",AMBER,26)
    hint="对准两车之间，保留两侧边缘和完整白色底盘" if zone=="小车区" else "对准检查区域，保留目标和周边环境"
    if zone=="会议室" and image is not None:
        from as2_agent.inspection.room85 import brightness
        sample=brightness(image,reference)
        hint=f'绿框对准室内桌椅，避开明窗　亮度 {sample["median"]:.0f} / 255'
    label(hud,18,604,hint,INK,18)
    label(hud,18,641,"十字为画面中心。彩点为投影估计，未确认设备身份。",MUTED,14)
    label(hud,645,609,"空格  拍三帧",GREEN,20)
    label(hud,818,611,"L  切换投影      R  重新取景      Q  取消",INK,18)
    return hud,count


def capture(video,zone,title,reference=None):
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError("实时取景需要本地图形桌面。无窗口自动采样请显式使用 --no-preview。")
    burst=Burst()
    sensor=video.capture
    waiting=True
    def wait_screen():
        cv2.imshow(TITLE,render(title,None,None,0,0,False,"等待配对")[0])
    def pump():
        nonlocal waiting
        now=time.monotonic()
        if not waiting and now-burst.last>FRESH:
            burst.good=False
            burst.reset()
            waiting=True
            wait_screen()
        key=cv2.waitKey(1)
        if cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
            key=27
        burst.key(key,now)
        if burst.cancelled:
            raise KeyboardInterrupt
    cv2.namedWindow(TITLE,cv2.WINDOW_NORMAL|cv2.WINDOW_KEEPRATIO|cv2.WINDOW_GUI_NORMAL)
    try:
        cv2.resizeWindow(TITLE,1152,605)
        print("取景窗只读。空格开始采三帧，L 切换雷达投影，R 重新取景，Q 或 Esc 取消。",flush=True)
        wait_screen()
        sensor.pump=pump
        for _,image,meta,raw in sensor.frames(sys.maxsize,0,True):
            stamp=meta["lidar_ns"]
            gap=meta["pair_gap_ms"]
            points=xyz(raw,stamp)
            frame=dict(image=image,jpeg=meta.get("jpeg"),points=points,station=zone+"-C",pose=None,
                       captured_at=meta["received_at"],sensor_time=stamp)
            screen,n=render(title,image,points,meta["seq"],gap,burst.overlay,None,reference)
            frame["pair"]=dict(seq=meta["seq"],gap_ms=gap,points_total=len(points),projected=n)
            burst.feed(meta["pair_monotonic"],stamp,0<=gap<=50,frame,time.monotonic())
            if burst.good:
                waiting=False
                if not n and zone not in ASSETS:
                    burst.good=False
                    burst.reset()
                    text="无入画点    ·    暂停采样"
                elif burst.armed:
                    text=f"保持静止    {len(burst.frames)} / 3"
                else:
                    text="预览中    ·    待确认"
                label(screen,985,20,text,GREEN if n else AMBER,19)
                cv2.imshow(TITLE,screen)
            else:
                waiting=True
                wait_screen()
            pump()
            if len(burst.frames)==3:
                print("已采集 3 对相机和雷达数据，开始本地识别。",flush=True)
                return burst.frames
        raise RuntimeError("预览意外结束，未采满三帧。")
    finally:
        sensor.pump=None
        try:
            cv2.destroyWindow(TITLE)
            cv2.waitKey(1)
        except cv2.error:
            pass  # Desktop already destroyed the window.
