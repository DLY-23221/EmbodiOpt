"""Survey preview and offline coverage report. Coordinates use +X up, +Y left."""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from as2_agent.localization import map86 as m
from as2_agent.mapping.survey87 import Coverage, loop_for, store

BG=(33,24,14)
ONCE=(166,105,52)
REPEAT=(148,174,34)
STRUCTURE=(248,245,239)
HAZARD=(66,129,253)
PATH=(92,219,255)
LOOP=(245,120,230)


def raster(coverage,poses,side):
    r=coverage.rows
    xy=r[:,:2]*m.CELL
    points=np.vstack([xy,poses[:,:2]])
    center=(points.min(0)+points.max(0))/2
    scale=min(side/4,(side-60)/max(1,np.ptp(points,axis=0).max()))
    def pixel(p):
        return np.rint(side/2+(center-np.asarray(p)[...,:2])[...,::-1]*scale).astype(np.int32)
    img=np.full((side,side,3),BG,np.uint8)
    for i in range(-int(side/scale)-1,int(side/scale)+2):
        x,y=pixel(np.round(center)+i)
        cv2.line(img,(x,0),(x,side),(54,42,30))
        cv2.line(img,(0,y),(side,y),(54,42,30))
    cells=pixel(xy)
    size=max(1,int(np.ceil(m.CELL*scale)))
    for mask,color in ((coverage.ground,ONCE),(coverage.ground&(coverage.counts[:,2]>=2),REPEAT),
                       (r[:,4]>0,HAZARD),(r[:,3]>=3,STRUCTURE)):
        layer=np.zeros((side,side),np.uint8)
        layer[tuple(cells[mask,::-1].T)]=1
        img[cv2.dilate(layer,np.ones((size,size),np.uint8))>0]=color
    return img,pixel,center,float(scale)


def mark(img,coords,poses,loops,joins=()):
    for k,(a,b) in enumerate(zip(coords,coords[1:])):
        if k+1 in joins:
            continue
        color=PATH if math.dist(poses[k,:2],poses[k+1,:2])<=1 else HAZARD
        cv2.line(img,a,b,color,2,cv2.LINE_AA)
    for loop in loops:
        i,j=loop["pair"]
        cv2.line(img,coords[i],coords[j],LOOP,2,cv2.LINE_AA)
        cv2.circle(img,coords[j],10,LOOP,2)
    for i,(p,pose) in enumerate(zip(coords,poses)):
        end=p-np.rint([math.sin(pose[2])*11,math.cos(pose[2])*11]).astype(np.int32)
        cv2.line(img,p,end,PATH,1,cv2.LINE_AA)
        cv2.circle(img,p,3,PATH,-1)
    cv2.circle(img,coords[0],7,(90,248,131),2)


def robot(img,p,yaw):
    tip=p-np.rint([math.sin(yaw)*27,math.cos(yaw)*27]).astype(np.int32)
    cv2.circle(img,p,10,BG,-1)
    cv2.circle(img,p,8,(95,255,142),2,cv2.LINE_AA)
    cv2.arrowedLine(img,p,tip,BG,7,tipLength=.4)
    cv2.arrowedLine(img,p,tip,(95,255,142),3,cv2.LINE_AA,tipLength=.4)


class LocalTrack:
    """Display-only odometry layer. Never insert these cells into the survey."""
    def __init__(self):
        self.origin=self.pose=None
        self.hint=self.candidate=None
        self.path=[]
        self.last_grid=-math.inf
        self.cells=np.zeros((800,800),np.uint8)
        self.center=np.zeros(2,dtype=int)

    def update(self,pose,grid,t):
        if self.origin is None:
            self.origin=pose.copy()
        self.pose=m.relative(pose,self.origin)
        if not self.path or math.dist(self.pose[:2],self.path[-1][:2])>=.04:
            self.path.append(self.pose.copy())
        if not grid or t-self.last_grid<.24:
            return
        self.last_grid=t
        shift=np.rint(self.pose[:2]/m.CELL).astype(int)
        if abs(shift-self.center).max()>300:
            self.center=shift
            self.cells.fill(0)
        R=m.rot(self.pose[2])
        for name,value in (("floor50",1),("weak",2),("distant63",2),("drops",3),("occ",3)):
            points=grid.get(name,())
            if not len(points):
                continue
            idx=np.rint(np.asarray(points)@R.T).astype(int)+shift-self.center+400
            idx=idx[((idx>=0)&(idx<800)).all(axis=1)]
            self.cells[tuple(idx.T)]=value

    def draw(self):
        # Robot-centred 10 m window, north fixed to the first observation.
        c=np.rint(self.pose[:2]/m.CELL).astype(int)
        x,y=c-self.center+400
        if not (100<=x<=700 and 100<=y<=700):
            return np.full((600,600,3),BG,np.uint8)
        cells=self.cells[x-99:x+101,y-99:y+101][::-1,::-1]
        palette=np.array([BG,ONCE,(119,100,86),HAZARD],np.uint8)
        img=cv2.resize(palette[cells],(600,600),interpolation=cv2.INTER_NEAREST)
        for i in range(0,600,60):
            cv2.line(img,(0,i),(599,i),(65,55,44))
            cv2.line(img,(i,0),(i,599),(65,55,44))
        pts=np.rint(300+(self.pose[:2]-np.array(self.path[-2000:])[:,:2])[:,::-1]*60).astype(np.int32)
        cv2.polylines(img,[pts],False,PATH,2,cv2.LINE_AA)
        cv2.circle(img,pts[0],4,PATH,-1)
        robot(img,np.array([300,300]),self.pose[2])
        return img


class Journal:
    """The single survey worker publishes immutable snapshots to the GUI."""
    def __init__(self,folder):
        self.folder=folder
        self.coverage=Coverage()
        self.poses=[]
        self.views={}
        self.loops=[]
        self.snapshot=None
        self.joins=set()
        self.last_draw=0.

    def add(self,path,publish=True,*,restoring=False):
        scans,frame=m.read_sample(path,geometry=True)
        i=len(self.poses)
        self.poses.append(scans[-1][0])
        self.views[i]=frame
        if "anchor_sample" in frame:
            self.joins.add(i)
        self.coverage.add(scans)
        loop=loop_for(self.poses,self.views,i)
        if loop:
            self.loops.append(loop)
        if not publish:
            return
        poses=np.array(self.poses)
        state=dict(provisional=True,saved=len(poses),pose=poses[-1].tolist(),
                   loops=len(self.loops),**self.coverage.metrics())
        img,pixel,_,_=raster(self.coverage,poses,600)
        mark(img,pixel(poses),poses,self.loops,self.joins)
        tmp=self.folder/"preview.tmp.png"
        if not cv2.imwrite(str(tmp),img):
            raise OSError("未能保存建图预览")
        tmp.replace(self.folder/"preview.png")
        store(self.folder/"progress.json",state)
        self.snapshot=(img,pixel,state)
        p=poses[-1]
        if restoring:
            print(f"已加载旧地图的 {i+1} 个关键帧，地面 {state['floor_m2']:.2f} 平方米。本轮尚未采集新帧。",flush=True)
            return
        print(f"关键帧 {i+1} 已存档，地面 {state['floor_m2']:.2f} 平方米，初步回环 {len(self.loops)} 个。",flush=True)
        if i>2 and m.close(p,poses[0]):
            print("接近起始视角，请再换一个已采视角，存档后按 Q 留出验证。",flush=True)

    def restore(self,paths):
        for i,path in enumerate(paths):
            self.add(path,i==len(paths)-1,restoring=True)

    def show(self,pose,phase,local=None,reason="",pending=0,*,part=None):
        if time.monotonic()-self.last_draw<.2:
            return
        self.last_draw=time.monotonic()
        out=np.full((692,600,3),BG,np.uint8)
        def label(y,text,color=STRUCTURE):
            cv2.putText(out,text,(15,y),cv2.FONT_HERSHEY_SIMPLEX,.50,color,1,cv2.LINE_AA)
        snap=self.snapshot
        if local is not None and local.pose is not None:
            out[40:640]=local.draw()
            x,y,yaw=local.pose
            label(663,f"Local   X {x:+.2f} m    Y {y:+.2f} m    yaw {math.degrees(yaw):+.1f} deg",PATH)
            if phase=="MOVING_MATCH" and local.hint is not None:
                reason="LiDAR "+local.hint[3]
            if part is not None:
                label(685,f"1 m grid   /   Part {part}   /   {pending} keyframes   /   Recording")
            else:
                label(685,f"1 m grid   /   Local samples {pending}   /   "+(reason or "Matching saved map"))
            if snap:
                out[46:186,454:594]=cv2.resize(snap[0],(140,140),interpolation=cv2.INTER_AREA)
                title="Keyframes" if part is not None else "Reference"
                if local.candidate is not None and phase!="WAIT_SCAN":
                    point=np.rint(snap[1](local.candidate)*140/600).astype(int)
                    cv2.circle(out[46:186,454:594],point,5,PATH,2,cv2.LINE_AA)
                    title="Candidate only"
                cv2.putText(out,title,(458,181),cv2.FONT_HERSHEY_SIMPLEX,.42,STRUCTURE,1)
        elif snap:
            img,pixel,state=snap
            out[40:640]=img
            label(663,"Saved %d   Floor %.1f m2   Repeat %.1f m2   Loops %d" %
                  (state["saved"],state["floor_m2"],state["repeated_m2"],state["loops"]))
            if pose is not None:
                p=pixel(pose)
                robot(out[40:640],p,pose[2])
        else:
            label(320,"Waiting for stationary keyframe or loading checkpoint")
        status=phase+"   LAST POSE" if phase=="WAIT_SCAN" else phase
        if phase=="WAIT_STILL" and part is not None:
            status="MOVING / STOP TO ADD KEYFRAME"
        label(25,("LOCAL    /    " if local is not None else "SURVEY    /    ")+status+"      [ Q ] finish",PATH)
        if local is None or local.pose is None:
            label(685,"1 m grid    +X up    +Y left    Magenta = provisional loop")
        cv2.imshow("AS2 Survey - odometry preview",out)


def report(folder,coverage,raw,poses,meta):
    loops=meta["loops"]
    lengths=np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1)
    joins=[j for _,j in meta.get("joins",[])]
    for j in joins:
        lengths[j-1]=0.
    gap=(np.flatnonzero(lengths>1)+1).tolist()
    # A short turn at one spot is not evidence of a lab-wide closure.
    revisits=[]
    for loop in loops:
        i,j=loop["pair"]
        if any(i<k<=j for k in joins):
            continue
        if np.linalg.norm(poses[i:j+1,:2]-poses[i,:2],axis=1).max()>=2:
            revisits.append([i,j])
    notes=[]
    if not revisits:
        notes.append("尚无离开至少 2 米后返回的回环。可从其他路线重访已采路口，确保能看到部分相同地标。")
    if gap:
        notes.append("相邻关键帧间距超过 1 米，请检查图中橙色连线附近的覆盖。")
    if not meta["holdout"]["consistent"]:
        notes.append("末帧留出检查未通过，请在先前采过的视角复核。")
    if meta["connected_areas"]!=1:
        notes.append("净空区域未连成单一区域，请检查门口和狭窄通道。")
    metrics=dict(**coverage.metrics(),joins=joins,stations=len(poses),gaps_after=gap,revisits=revisits,
                 sampled_path_m=round(float(lengths.sum()),3),notes=notes,
                 max_shift_m=round(float(np.linalg.norm(poses[:,:2]-raw[:,:2],axis=1).max()),4))
    img,pixel,center,scale=raster(coverage,poses,1000)
    if not cv2.imwrite(str(folder/"coverage.png"),img):
        raise OSError("未能保存覆盖图")
    data=dict(raw=raw.tolist(),poses=poses.tolist(),center=center.tolist(),scale=scale,
              loops=loops,metrics=metrics,holdout=meta["holdout"]["consistent"],
              connected=meta["connected_areas"],clear=meta["largest_clear_m2"])
    store(folder/"trajectory.json",data)
    template=Path(__file__).with_name("survey87.html").read_text()
    (folder/"index.html").write_text(template.replace("/*DATA*/",json.dumps(data,allow_nan=False)))
    return metrics
