"""Read-only robot-up projection of the reviewed atlas for the HUD and replay."""
import base64
import math

import cv2
import numpy as np

from as2_agent.navigation.grid50 import rot
from place47 import CELL


# OpenCV BGR. The replay derives its palette from the same colors.
FLOOR=(72,55,42)
OCCUPIED=(207,126,173)
WALL=(255,170,213)
JAMB=(247,231,70)
GOAL=(71,220,255)
PANEL=(39,29,17)
PALETTE=(PANEL,FLOOR,OCCUPIED,WALL)


class PatrolLayer:
    """The raster is shared across frames. Only the pose and markers travel with each row."""
    def __init__(self,snapshot,goal):
        self.revision=snapshot.revision
        self.origin=np.array(snapshot.lo,float)*CELL
        self.goal=tuple(goal[:2])
        self.stations=snapshot.data.get("stations",{})
        self.door=np.asarray(snapshot.data["zones"]["MEETING"]["door"],float).reshape(-1,2)
        # Image column is map X, row is map Y. Integer indices denote cell centres.
        grid=np.zeros(snapshot.floor.shape,np.uint8)
        for k,mask in enumerate((snapshot.floor,snapshot.occupied,snapshot.walls),1):
            grid[mask!=0]=k
        self.grid=np.ascontiguousarray(grid.T)
        self.grid.flags.writeable=False

    def view(self,row,point=None):
        """Freeze the binding on the capture thread. No renderer reads mutable robot state."""
        job=row.get("mission78") or {}
        path=row.get("path") or {}
        local=path.get("map47") or {}
        stamp=row.get("stamp_ns")
        pose=job.get("pose85")
        if (job.get("kind")!="station" or pose is None or not path.get("registered")
                or local.get("epoch") is None or local.get("reset") or path.get("pose_only63")
                or path.get("status")=="SELF_REF_UNCERTAIN" or not stamp or path.get("scan_ns")!=stamp
                or job.get("stage") in ("NO_MAP","RELOCALIZING","MAP_RESET","ODOMETRY_GAP","PROCESS_STALE")
                or (point is not None and (point.origin is None or point.stamp!=stamp or point.epoch!=local["epoch"]))):
            return {}
        p=np.asarray(pose,float)
        if p.shape!=(3,) or not np.isfinite(p).all():
            return {}
        # Older traces predate atlas85. Reconstruct their target from that
        # frame's doorway/indoor state, not the final state of the mission.
        if point is None:
            diag=row.get("seek57") or {}
            target=(diag.get("door85") or {}).get("goal",self.stations.get(diag.get("room85"),self.goal))
        else:
            target=point.goal_xy
        body=rot(p[2])
        result=dict(pose=p.tolist(),goal=((np.asarray(target[:2])-p[:2])@body).tolist())
        pending=(row.get("nav50") or {}).get("pending_entry85")
        if pending:
            # The pending path is already in robot axes. It is display-only.
            result["goal"]=list(pending[-1])
        if len(self.door)==2 and np.linalg.norm(self.door[0]-p[:2])<6.:
            result["door"]=((self.door-p[:2])@body).tolist()
        return result

    def transform(self,view):
        """Map source pixels to screen-right and screen-down metres around the robot."""
        x,y,yaw=view["pose"]
        s,c=math.sin(yaw),math.cos(yaw)
        axes=np.array([[s,-c],[-c,-s]])
        return np.column_stack((axes*CELL,axes@(self.origin-[x,y])))

    def raster(self,view,shape,centre,scale):
        matrix=self.transform(view)*scale
        matrix[:,2]+=centre
        return cv2.warpAffine(self.grid,matrix,shape[:2][::-1],flags=cv2.INTER_NEAREST)

    def web(self):
        return dict(revision=self.revision,width=self.grid.shape[1],height=self.grid.shape[0],
                    pixels=base64.b64encode(self.grid.tobytes()).decode("ascii"),
                    colors=[color[::-1] for color in PALETTE])


def markers(panel,view,proj):
    if view.get("door"):
        # Mark only the two surveyed ends. A line across them would look like a wall.
        for xy in proj(view["door"]):
            cv2.circle(panel,tuple(xy),5,PANEL,3,cv2.LINE_AA)
            cv2.circle(panel,tuple(xy),5,JAMB,2,cv2.LINE_AA)
    if view.get("goal") is not None:
        x,y=proj([view["goal"]])[0]
        for color,thickness in ((PANEL,4),(GOAL,2)):
            cv2.drawMarker(panel,(x,y),color,cv2.MARKER_DIAMOND,16,thickness,cv2.LINE_AA)


def caption(panel,view,seq):
    cv2.rectangle(panel,(0,0),(333,48),PANEL,-1)
    def label(x,y,text,color):
        cv2.putText(panel,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.50,color,1,cv2.LINE_AA)
    label(256,18,"#"+str(seq),(221,224,220))
    if "pose" not in view:
        label(7,18,"LIDAR    /    WAIT FOR FIX",(70,182,255))
        label(7,40,"LAB MAP HIDDEN",(198,185,174))
        return
    label(7,18,"LAB MAP",WALL)
    label(92,18,"LIDAR",(82,148,255))
    label(155,18,"GOAL",GOAL)
    if view.get("door"):
        label(207,18,"DOOR",JAMB)
    x,y,yaw=view["pose"]
    label(7,40,f"X {x:+.2f}   Y {y:+.2f} m   {math.degrees(yaw):+.0f} deg",(240,233,222))
