"""Display the current detection and the reason a motion proposal was held."""
import cv2
import numpy as np

from ui6 import VIEW_W, VIEW_TOP, VIEW_H, GREEN, BLUE, AMBER, BG, label
from bearing44 import ray
from depth43 import TL

RED = (58,78,255)


def person_color(row,diag):
    if row.get("review") == "LOW_CONF":
        return (160,160,160)
    if row.get("review") in ("SIDE_CLEAR","SIDE_PENDING"):
        return AMBER
    if row["status"] in ("OK","DUPLICATE_OBSERVATION"):
        tid = row.get("duplicate_of",row["id"])
        return RED if tid is not None and tid==diag.get("blocking_person") else BLUE
    return RED


def draw_boxes(hud,job,diag):
    image = hud[VIEW_TOP:VIEW_TOP+VIEW_H,:VIEW_W]
    def box(obj,color,text):
        l,t,r,b = (round(n*VIEW_W/1920) for n in obj["box"])
        cv2.rectangle(image,(l,t),(r,b),color,2)
        text += f' {obj["confidence"]:.2f}'
        width = min(260,cv2.getTextSize(text,0,.5,1)[0][0]+10)
        x,y = min(l,VIEW_W-width),max(20,t)
        cv2.rectangle(image,(x,y-20),(x+width,y),BG,-1)
        label(image,x+4,y-5,text,color,.5,width-6,1)
    for i,row in enumerate(job.get("people",[]),1):
        if "box" in row:
            # Historical reports may carry pedestrian overlays.
            from as2_agent.following.pedestrian_review import review_label
            status=review_label(row)
            if not status and row.get("chair_overlap",0)>=.50:
                status="CHAIR?"
            name = f'P{i} '+(status or row.get("review",row["status"]))
            if "x" in row and "y" in row:
                name+=f" {np.hypot(row['x'],row['y']):.2f}m"
            elif row.get("box_depth"):
                name+=" ?m"
            box(row,person_color(row,diag),name)
    category = job["target"].split("/")[-1].split(":")[-1]
    for item in job.get("candidates") or ():
        box(item,AMBER,category+" ?")
    if job.get("best"):
        box(job["best"],GREEN if job["confirmed"] else AMBER,category)


def draw_people(panel,job,diag,proj):
    for i,row in enumerate(job.get("people",[]),1):
        color = person_color(row,diag)
        if "x" in row:
            point = tuple(proj([(row["x"],row["y"])])[0])
            cv2.circle(panel,point,5,color,2)
        elif row.get("box_depth")=="OUTSIDE_PROJECTION":
            # Show a measured surface, never a fabricated person at 1.2 m.
            if "return_xy_m" in row:
                point=tuple(proj([row["return_xy_m"]])[0])
                cv2.circle(panel,point,4,AMBER,1)
                label(panel,int(point[0])+5,int(point[1])-4,f"R{i}",AMBER,.43,weight=1)
            continue
        elif "box" in row:
            l,t,r,b = row["box"]
            angle = ray((l+r)/2,(t+b)/2)
            if angle is None:
                continue
            a = np.deg2rad(angle)
            start,point = proj([TL[:2],TL[:2]+1.2*np.array([np.cos(a),np.sin(a)])])
            cv2.arrowedLine(panel,tuple(start),tuple(point),color,1,tipLength=.13)
        else:
            continue
        label(panel,int(point[0])+5,int(point[1])-4,f"P{i}",color,.43,weight=1)
