"""Same-visit doorway observations and the surveyed meeting-room crossing."""
import math

import numpy as np
from scipy.spatial import cKDTree

from as2_agent.navigation.grid50 import B, D, L, PASSAGE, rot, wrap
from limits6 import FRAME_MAX
from path6 import MID
from as2_agent.inspection.doorway85 import DoorView, measured_jambs, pending_cells, through_floor
from as2_agent.navigation.tune63 import NARROW_MAX_GAP, NARROW_WIDTH

from as2_agent.inspection.assets85 import MEETING_PATROL, MEETING_SURVEY as ROOM

RIGHT_SHIFT_M=.20
# The exterior heading tolerance does not change the collision envelope.
EXTERIOR_VIEW_RAD=math.radians(15.)
APPROACH_GAP_NS=round(FRAME_MAX*1e9)
TAIL_CLEAR_M=.45
SILL_OBSERVE_S=3.
SILL_MAX_RETREATS=3
APPROACH_FAR_M=1.35
EXIT_BEYOND_M=.75
# Include the farthest oblique ray, alternate starting pose and nose corner.
# This only selects source resolution. Occupied and unknown cells still veto.
DOOR_DETAIL_M=((APPROACH_FAR_M+EXIT_BEYOND_M)/math.cos(EXTERIOR_VIEW_RAD)
               +.20+math.hypot(L,B)+D)


def registration(door,fixed,world,shift,*,compare=None):
    """Validate a measured jamb pair with the surrounding, independent outline."""
    relative=world-door.mid-shift
    use=np.linalg.norm(relative,axis=1)<2.5
    other=abs(relative[use]@door.out)>.30
    if compare is not None:
        # Re-evaluate a stationary solution without treating the measured
        # jamb itself as an independent witness against the surveyed wall.
        other &= abs((world[use]-compare)@door.out)>.30
    result=dict(accepted=False,points=int(use.sum()),outside=int(other.sum()))
    if (fixed is None or not len(fixed) or other.sum()<12
            or not np.isfinite(shift).all() or np.linalg.norm(shift)>.60):
        return result
    tree=cKDTree(fixed)
    before=tree.query(world[use])[0]
    after=tree.query(world[use]-shift)[0]
    a,b=float((before<.14).mean()),float((after<.14).mean())
    c,d=float((before[other]<.14).mean()),float((after[other]<.14).mean())
    small=np.linalg.norm(shift)<=.06
    result.update(before_ratio=round(a,3),after_ratio=round(b,3),
                  other_before=round(c,3),other_after=round(d,3),
                  accepted=bool(b>=.80 and d>=.70 and d>=c-.04 and (small or b-a>=.12)))
    return result


def aligned_opening(door,record):
    """A small jamb-depth bias on an already aligned wall is not pose drift."""
    lock=door.lock
    if (not lock or lock["frames"]<3 or abs(lock["along_m"])>D
            or record.get("outside",0)<12 or record.get("before_ratio",0.)<.90
            or record.get("other_before",0.)<.90):
        return False
    if abs(lock["depth_m"])<=2*D and abs(lock["width_m"]-door.width)<=D:
        return True
    # The jamb detector may have picked the near lip of a recessed opening.
    # A worse translation cannot move the pose. Keep the surveyed frame only
    # within the measured throat and with independent wall support.
    return (abs(lock["depth_m"])<=.30 and abs(lock["width_m"]-door.width)<=.16
            and record.get("after_ratio",1.)<=record["before_ratio"])


def threshold(door,centre,live,pose,evidence=None,*,anchored=False):
    """Measure a fresh scan at the sill, prior to projection of atlas walls."""
    if not all(hasattr(live,k) for k in ("observed63","occupied63","warning63")):
        return dict(state="NO_SCAN")
    base=(pose[:2]-centre)@door.axes
    body=rot(pose[2]).T@door.axes
    def cells(mask):
        return (((np.argwhere(mask)-MID)*D)@body+base).T
    half=door.width/2
    confirmed=cells(live.occupied63).T
    ends=confirmed[abs(confirmed[:,1])<.20,0]
    jambs=[int(np.count_nonzero(abs(ends-a)<.22)) for a in (-half,half)]
    supported=min(jambs)>0
    reused=False
    if not supported and len(pending:=pending_cells(evidence)):
        # Same-scan samples may corroborate a surveyed jamb against the
        # rolling outline. Do not pass them to the occupancy checks below.
        outline=live.relative(live.boundary())@body+base
        samples=np.vstack((confirmed,pending@body+base))
        supported=measured_jambs(door,outline,samples) is not None
        if not supported and anchored:
            reused=measured_jambs(door,outline,samples,anchored=True) is not None
    x,y=confirmed.T
    bins=np.linspace(-half,half,9)
    span=np.histogram(x[abs(y)<.20],bins)[0]
    panel=x[(abs(y)<=D)&(abs(x)<=half)]
    # A single obstruction is not a closed door. Require returns distributed
    # across the plane, including the centre, on repeated registered scans.
    transverse=len(panel)>=10 and np.all(np.histogram(panel,bins)[0]>0)
    x,y=np.vstack((confirmed,cells(live.warning63).T)).T
    busy=int(np.count_nonzero((abs(x)<PASSAGE/2+D)&(abs(y)<.30)))
    x,y=(through_floor(live)@body+base).T
    beyond=x[(abs(x)<half-.06)&(y<-.18)&(y>-.9)]
    width=float(np.ptp(beyond)) if len(beyond) else 0.
    if np.count_nonzero(span)>=7:
        state="SPAN"
    elif busy:
        state="BLOCKED"
    elif not supported:
        state="PARTIAL_FRAME"
    elif len(beyond)<8 or width<.15:
        state="NO_THROUGH_FLOOR"
    else:
        state="OPEN"
    return dict(state=state,jambs=jambs,jambs_verified=supported,strip_hits=busy,
                frame_source="LIVE" if supported else "ANCHOR" if reused else "MISSING",
                panel=bool(transverse),through_cells=len(beyond),
                through_span_m=round(width,3))


def staging(door):
    """An approach normal to the doorway, leaving space for the swept pivot."""
    return np.r_[door.mid+.67*door.out,math.atan2(*(-door.out)[::-1])]


def exterior_view(door,pose):
    """Allow an earlier stop along the door normal, never closer or wider."""
    delta=pose[:2]-staging(door)[:2]
    radius=.20 if delta@door.out>=0 else .12
    return bool(abs(delta@door.along)<=.12 and np.linalg.norm(delta)<=radius)


def approach_area(door,pose):
    """The exterior approach can supply LiDAR evidence before the photo area."""
    delta=pose[:2]-door.mid
    return bool(.55<=delta@door.out<=APPROACH_FAR_M and abs(delta@door.along)<=.20)


def approach_view(door,pose):
    return approach_area(door,pose) and abs(wrap(staging(door)[2]-pose[2]))<=EXTERIOR_VIEW_RAD


def sill_view(door,pose):
    """A stopped exterior start closer than the normal approach window.

    This selects a place to collect evidence. It never authorizes motion.
    """
    delta=pose[:2]-door.mid
    depth=float(delta@door.out)
    return bool(0.<depth<.55 and abs(delta@door.along)<=.20
                and abs(wrap(staging(door)[2]-pose[2]))<=EXTERIOR_VIEW_RAD)


def right_photo_pose(data):
    """Shift toward the entering robot's right regardless of jamb ordering."""
    stations=data["stations"]
    door=DoorView(data["zones"]["MEETING"]["door"],stations[MEETING_PATROL[0]])
    goal=np.array(stations[MEETING_PATROL[1]],float)
    goal[:2]+=RIGHT_SHIFT_M*np.array([-door.out[1],door.out[0]])
    return goal.tolist()


def right_entry(data,grid,lo,goal):
    """Plan the right-camera arc tangent to the surveyed doorway normal."""
    from as2_agent.inspection.semantic85 import in_room
    from as2_agent.mapping.passage99 import clear
    from as2_agent.navigation.tune63 import APPROACH_CURVATURE
    door=DoorView(data["zones"]["MEETING"]["door"],data["stations"][MEETING_PATROL[0]])
    stop=staging(door)
    frame=rot(stop[2])
    mid=np.r_[door.mid,stop[2]]
    if not in_room(data,goal):
        raise ValueError("会议室右侧观察点未在门框内侧留出转弯空间。")
    # Start the tangent at the sill whenever the entire arc fits. Keep the
    # delayed join for maps where bending here would sweep a doorpost.
    for depth in (0.,max(.46,math.hypot(L,B))):
        start=door.mid-depth*door.out
        x,y=(np.asarray(goal[:2])-start)@frame
        if x<=0:
            raise ValueError("会议室右侧观察点未在门框内侧留出转弯空间。")
        bearing=math.atan2(y,x)
        k=2*y/(x*x+y*y)
        if abs(k)>APPROACH_CURVATURE:
            continue
        length=2*bearing/k if abs(k)>1.e-8 else x
        s=np.linspace(0.,length,1+math.ceil(length/.02))
        a=s*k
        xy=start+np.c_[s*np.sinc(a/np.pi),s*np.sinc(a/(2*np.pi))*np.sin(a/2)]@frame.T
        arc=np.c_[xy,stop[2]+a]
        route=np.vstack((stop,mid,arc[1:] if depth==0. else arc,goal))
        if clear(grid,lo,route,PASSAGE):
            return route
    yaw=stop[2]+bearing
    route=np.vstack((stop,mid,[*start,stop[2]],[*start,yaw],[*goal[:2],yaw],goal))
    if not clear(grid,lo,route,PASSAGE):
        raise ValueError("会议室右侧观察点或入室路线未通过底图机身扫掠检查。")
    return route


def plan_entry(data,grid,lo,path):
    """Join the exterior planner to the surveyed indoor route through the sill."""
    from as2_agent.mapping.passage99 import clear
    if len(path)<3:
        return None
    door=DoorView(data["zones"]["MEETING"]["door"],data["stations"][ROOM[0]])
    stop=staging(door)
    # Preserve the indoor approach to the first observation. Aim through
    # the surveyed centre before picking up the curve beyond the doorway.
    inside=np.flatnonzero((path[:-1,:2]-door.mid)@door.out<=-.40)
    if not len(inside):
        return None
    route=np.vstack((stop,np.r_[door.mid,stop[2]],path[inside[0]:-1]))
    if not clear(grid,lo,route,.42):
        return None
    return route


def live_line_clear(live,pose,end,*,envelope=PASSAGE):
    """Check the full remaining line, including both end poses, in scan axes."""
    from as2_agent.navigation.lattice50 import dense
    from as2_agent.navigation.pivot61 import free
    delta=(end[:2]-pose[:2])@rot(pose[2])
    body=dense(np.array([[0.,0.,0.],[*delta,end[2]-pose[2]]]))
    hits=(np.argwhere(live.occupied63|live.warning63)-MID)*D
    return free(hits,body,half_width=envelope/2)


def forward_entry(door,live,pose,scan,evidence,project,grid,lo,*,beyond_m=.50):
    """Test the current heading through an off-centre opening, without clearing cells."""
    from as2_agent.navigation.lattice50 import corridor56, dense
    from as2_agent.mapping.passage99 import clear
    from as2_agent.navigation.recovery57 import assess
    def reject(reason):
        scan["forward_check"]=reason
        return None
    if not evidence.get("registered") or evidence.get("scan_ns")!=scan["stamp_ns"]:
        return reject("STALE_SCAN")
    if scan["through_cells"]<8 or scan["through_span_m"]<.15:
        return reject("NO_THROUGH_FLOOR")
    pose=np.asarray(pose,float)
    axis=rot(pose[2])[:,0]
    depth=float((pose[:2]-door.mid)@door.out)
    approach=float(-axis@door.out)
    if depth<=0 or approach<math.cos(EXTERIOR_VIEW_RAD):
        return reject("BEARING")
    entry=scan["entry85"]
    envelope=entry["envelope_m"]
    offset=float((pose[:2]+axis*(depth/approach)-door.mid)@door.along)
    if envelope is None:
        return reject("TOO_NARROW")
    if abs(offset)+envelope/(2*approach)+D>door.width/2:
        return reject("OFF_AXIS")
    # Require cross-door ground returns on the proposed line itself.
    ground=through_floor(live)
    behind=ground[(ground[:,0]*approach>depth+.18)&(ground[:,0]*approach<depth+.9)]
    distance=(depth+beyond_m)/approach
    end=np.r_[pose[:2]+distance*axis,pose[2]]

    def line_veto(width):
        floor=behind[abs(behind[:,1])<width/2]
        if len(floor)<8 or np.ptp(floor[:,1])<.15:
            return "NO_LINE_FLOOR"
        if not live_line_clear(live,pose,end,envelope=width):
            return "LIVE_OCCUPANCY"
        if not clear(grid,lo,[pose,end],width):
            return "ATLAS"

    if veto:=line_veto(envelope):
        return reject(veto)
    scene=project()
    delta=distance*rot(scene.yaw)[:,0]
    path=dense(np.array([[0.,0.,scene.yaw],[*delta,scene.yaw]]))
    # A measured throat can be wider than the centred corridor along
    # this heading. Never shrink past a live or atlas veto.
    width=float(corridor56(scene,path))
    scan["path_width_m"]=width
    opening=entry["opening_m"]
    status=assess(scene,path,envelope)
    if (status in ("COLLISION","NARROW") and envelope==PASSAGE
            and entry.get("status")=="REGULAR" and opening is not None
            and opening>NARROW_MAX_GAP and NARROW_WIDTH<=width<PASSAGE
            and not scan.get("panel") and scan["frame_source"] in ("LIVE","ANCHOR")):
        scan["regular_check"]=status
        envelope=NARROW_WIDTH
        opening=width
        if veto:=line_veto(envelope):
            return reject(veto)
        status=assess(scene,path,envelope)
    scan["forward_check"]=status
    if status!="CLEAR":
        return None
    if scan["frame_source"]=="MISSING":
        if not max(scan["jambs"]):
            return None
        # An intermittent side must still be present in this scan as well
        # as in the measured local outline, before any atlas projection.
        missing=(-1 if not scan["jambs"][0] else 1)*door.width/2
        def support(points,pad=0.):
            u,v=((points@rot(pose[2]).T+pose[:2]-door.mid)@door.axes).T
            return np.count_nonzero((abs(u-missing)<.10+pad)&(abs(v)<.20+pad))
        # The rolling contour is represented by cell centres. Include
        # intersecting squares for association only, never for clearance.
        if (support(pending_cells(evidence))<3
                or support(live.relative(live.boundary()),D/math.sqrt(2))<3):
            return None
        scan["frame_source"]="CONTOUR"
    return dict(offset_m=round(offset,4),end=end.tolist(),sill=(pose[:2]+axis*(depth/approach)).tolist(),
                opening_m=opening,envelope_m=envelope)


def crossing_line(scans):
    """Keep the latest measured bearing and the strictest of three valid proofs."""
    line=dict(scans[-1]["forward85"])
    narrow=[s["forward85"]["opening_m"] for s in scans
            if s["forward85"]["envelope_m"]==NARROW_WIDTH]
    if narrow:
        line.update(envelope_m=NARROW_WIDTH,opening_m=min(narrow))
    if len(scans)==3:
        # Only the same tangent, independently swept at regular width on
        # every frame, can replace a narrow straight approach.
        common=set.intersection(*(set(s.get("bends85",{})) for s in scans))
        if common:
            width=lambda cm:min(s["bends85"][cm] for s in scans)
            # Enough room for a normal bend: favour the earlier, gentler tangent.
            best=max(common,key=lambda cm:(min(.55,width(cm)),-cm))
            line.update(bend_m=best/100,curve_width_m=width(best),envelope_m=PASSAGE)
    return line


def classify(scans):
    """OPEN means the same forward crossing passed on three distinct scans."""
    if len(scans)!=3 or any(b["stamp_ns"]<=a["stamp_ns"] for a,b in zip(scans,scans[1:])):
        return "INCOMPLETE"
    states=[s["state"] for s in scans]
    if any(s.get("source")!="LIDAR" for s in scans):
        return "INSUFFICIENT_LIDAR"
    panels=[s.get("panel") is True for s in scans]
    if panels[-1] and sum(panels)>=2 and "OPEN" not in states:
        return "CLOSED"
    if "SPAN" in states or "BLOCKED" in states:
        return "BLOCKED"
    # A clear centre strip by itself says nothing about the swept body.
    # Use the same full forward check for both regular and narrow entries.
    if "NO_SCAN" in states or any(not s.get("forward85") for s in scans):
        return "INSUFFICIENT_LIDAR"
    ends=[s["forward85"]["end"][:2] for s in scans]
    if not all(math.dist(a,b)<=.04 for i,a in enumerate(ends) for b in ends[:i]):
        return "INSUFFICIENT_LIDAR"
    return "OPEN"


class DoorRoute(list):
    """The fine-grid crossing replaces only the coarse A* suggestion."""
    departure=None

    def __init__(self,poses,fixed,exit_index=None,crossing=None):
        super().__init__([list(p[:2]) for p in poses])
        self.fixed=fixed
        self.exit_index=exit_index
        self.crossing=crossing
        if exit_index is not None:
            self.axis=rot(poses[exit_index][2])[:,0]

    def crossing_aim(self,pose,index,delta):
        """Keep steering on the line while the rear clears the jambs."""
        if self.exit_index is None or index!=self.exit_index:
            return delta
        remaining=float(delta@self.axis)
        # A short intermediate point can trigger a final pivot inside the
        # frame. Project the steering target, never extend the motion proof.
        reach=min(.55,float((self[-1]-np.asarray(pose[:2]))@self.axis))
        if .04<remaining<reach:
            return delta+(reach-remaining)*self.axis
        return delta

    def aligned_end(self,index,end,pose):
        if self.exit_index is not None and index<=self.exit_index and math.dist(pose[:2],self[self.exit_index])>.10:
            return self.exit_index
        return end

    def local_scene(self,scene,pose):
        from as2_agent.inspection.semantic85 import project_fixed
        projected=project_fixed(scene,pose,self.fixed,detail_m=DOOR_DETAIL_M)
        if self.crossing is not None:
            line=self.crossing
            frame=rot(pose[2]-scene.yaw)
            center=(np.asarray(line["sill"])-pose[:2])@frame
            angle=line["end"][2]-pose[2]+scene.yaw
            # Rebuild in this scan's frame. Never cache a narrower envelope
            # on the controller for later stations or ordinary corridors.
            if center@rot(angle)[:,0]>-TAIL_CLEAR_M:
                target=(np.asarray(self[-1])-pose[:2])@frame
                projected.marked_entry85=(center,angle,D,line["opening_m"],target)
        return projected


class MeetingVisit:
    """One odometry binding, a monitored crossing and the requested camera views."""
    exiting=False
    beyond_m=.50

    views=ROOM

    def __init__(self,data,grid,lo,path,*,patrol=False):
        self.data,self.grid,self.lo=data,grid,lo
        self.path=np.asarray(path,float)
        self.stations=data.get("stations",{})
        if patrol:
            self.views=MEETING_PATROL
            goal=right_photo_pose(data)
            self.stations={**self.stations,self.views[1]:goal}
            self.entry_plan=right_entry(data,grid,lo,goal)
        else:
            self.entry_plan=plan_entry(data,grid,lo,self.path)
        self.reset()

    def reset(self):
        self.index=0
        self.forward=None
        self.anchor=None
        self.scans={}
        self.saved=[]
        self.entries=[]
        self.state="EXTERIOR"
        self.approach=[]
        self.rolling_entry=False
        self.sill_start=False
        self.sill_since=None
        self.withdrawing=False
        self.withdrawals=[]
        self.realign=False
        self.reobserved=False
        self.retries=[]
        self.resume_seq=None
        self.adjustments={}
        self.side_distances={}
        self.aim_yaw=None
        self.exit_aligned=False
        self.bend_start=None
        self.camera_arc=False
        self.bend_rejected_until=-math.inf
        self.photo_alignment=False

    @property
    def station(self):
        return self.views[self.index]

    def can_withdraw(self,door,pose):
        """Only translate backwards into the exterior, never past a mapped jamb."""
        from as2_agent.mapping.passage99 import clear
        from as2_agent.navigation.tune63 import REVERSE_DISTANCE
        if (self.exiting or self.index or not self.sill_start or self.anchor or door.lock
                or len(self.withdrawals)>=SILL_MAX_RETREATS or not sill_view(door,pose)):
            return False
        end=np.array(pose,float)
        end[:2]-=rot(pose[2])[:,0]*REVERSE_DISTANCE
        return bool((end[:2]-pose[:2])@door.out>0
                    and clear(self.grid,self.lo,[pose,end],PASSAGE))

    def plan_approach(self,planner,pose,goal,**options):
        """Plan to the indoor view. Keep the pre-door fallback on coarse maps."""
        try:
            path=planner(pose,self.stations[self.views[1]],**options)
        except ValueError:
            path=None
        # A rolling route can be clipped at the sill before admission. A
        # static path or a forced departure must use the sealed exterior map.
        if hasattr(path,"rolling_path") and path.departure is None:
            return path
        return planner(pose,list(goal),**options)

    def run_in(self,door,pose):
        """Intercept the normal early when approaching across the door face."""
        delta=pose[:2]-door.mid
        depth=float(delta@door.out)
        side=abs(float(delta@door.along))
        if self.anchor and approach_area(door,pose) and depth>.80 and side<=.12:
            # Clip the ray to the sill centre at the exterior plane. Aiming
            # at the old photo coordinate instead would amplify a small
            # lateral error into a large yaw error as the distance shrinks.
            return door.mid+delta*(.67/depth)
        if depth<.67 or side<=.12:
            return None
        # Blend out the intercept as the body approaches the centreline.
        # Never drive backwards to an already passed guide.
        lead=min(.65,depth-.67,1.5*(side-.12))
        if lead<.05:
            return None
        return self.entry_plan[0,:2]+lead*door.out

    def measure(self,door,live,pose):
        """Locate the surveyed throat in the measured contour, before atlas overlays."""
        from as2_agent.navigation.passage65 import measure_gaps
        goal=self.entry_plan[-1,:2] if self.exiting else np.asarray(self.stations[self.views[1]][:2],float)
        frame=rot(pose[2]-live.yaw)
        target=(goal-pose[:2])@frame
        result=dict(goal="EXIT" if self.exiting else self.views[1],goal_xy_m=goal.tolist(),opening_m=None,
                    envelope_m=PASSAGE,status="NO_OPENING")
        if np.linalg.norm(pose[:2]-door.mid)>2.15:
            return result
        for gap in measure_gaps(live,target):
            # Both measured lips must straddle the mapped centre near the
            # sill. The atlas supplies the association, never the free width.
            u,v=((gap.ends@frame.T+pose[:2]-door.mid)@door.axes).T
            if not (min(u)<0<max(u) and max(abs(v))<=.30+D and max(abs(u))<=door.width/2+D):
                continue
            width=float(gap.width)
            result.update(opening_m=width,status="REGULAR",
                          center_xy_m=(gap.center@frame.T+pose[:2]).tolist())
            if width<NARROW_WIDTH:
                result.update(envelope_m=None,status="TOO_NARROW")
            elif width<=NARROW_MAX_GAP:
                result.update(envelope_m=NARROW_WIDTH,status="NARROW")
            break
        return result

    def anchor_pose(self,door,live,pose,fixed):
        from as2_agent.mapping.passage99 import clear
        from as2_agent.inspection.semantic85 import in_room
        shift=door.centre-door.mid
        world=live.relative(live.boundary())@rot(pose[2]).T+pose[:2]
        record=registration(door,fixed,world,shift)
        method="JAMBS"
        if not record["accepted"] and aligned_opening(door,record):
            # Check the map as-is. Never translate an already aligned scene
            # just to make a noisy edge coincide with the surveyed door.
            record=registration(door,fixed,world,np.zeros(2),compare=door.centre)
            if not aligned_opening(door,record):
                return None
            method="ATLAS"
            shift=np.zeros(2)
        corrected=np.r_[pose[:2]-shift,pose[2]]
        stop=self.entry_plan[0].copy() if self.exiting else staging(door)
        if (not record["accepted"] or in_room(self.data,corrected)!=self.exiting
                or not clear(self.grid,self.lo,[corrected],PASSAGE)
                or not clear(self.grid,self.lo,[stop],PASSAGE)):
            return None
        self.anchor=dict(record,method=method,shift_m=shift.tolist(),before=list(pose),after=corrected.tolist())
        door.centre=door.mid.copy()
        door.target=stop
        return corrected

    def sample(self,door,live,pose,stamp,*,evidence,project=None,measurement=None):
        centre=door.centre if door.lock else door.mid
        registered=bool(door.lock and (self.anchor or {}).get("accepted")
                        and not (evidence.get("map47") or {}).get("reset"))
        if (not evidence.get("registered") or evidence.get("scan_ns")!=stamp
                or (self.retries and stamp<=self.retries[-1].get("stamp_ns",0))):
            scan=dict(state="NO_SCAN")
        else:
            scan=threshold(door,centre,live,pose,evidence,anchored=registered)
        scan.update(source="LIDAR",stamp_ns=int(stamp))
        if registered and scan["state"] in ("OPEN","BLOCKED","PARTIAL_FRAME","NO_THROUGH_FLOOR"):
            scan["entry85"]=measurement or self.measure(door,live,pose)
            scene=project() if project else None
            line=forward_entry(door,live,pose,scan,evidence,lambda:scene,self.grid,self.lo,
                               beyond_m=self.beyond_m) if scene is not None else None
            if line is not None:
                scan.update(state="OPEN",centre_state=scan["state"],forward85=line)
                if (not self.exiting and self.views==MEETING_PATROL and not scan.get("panel")
                        and scan["centre_state"] in ("OPEN","PARTIAL_FRAME")
                        and approach_view(door,pose)):
                    from as2_agent.inspection.door_arc85 import inbound_options
                    choices=inbound_options(self,door,np.asarray(pose),scene,live)
                    if choices:
                        scan["bends85"]=choices
            elif scan["entry85"]["envelope_m"] is None or scan.get("forward_check") in (
                    "LIVE_OCCUPANCY","COLLISION","NARROW","ATLAS"):
                scan.update(centre_state=scan["state"],state="BLOCKED")
        self.scans[stamp]=scan
        while len(self.scans)>3:
            self.scans.pop(next(iter(self.scans)))
        return scan

    @staticmethod
    def centre_heading(door,pose):
        normal=staging(door)[2]
        limit=EXTERIOR_VIEW_RAD-math.radians(2.)
        return float(normal+np.clip(wrap(door.heading(pose)-normal),-limit,limit))

    def _alternatives(self,door,pose,scene,centre,width,live,*,resume=None):
        """Rank exterior adjustments only. No candidate grants access to the room."""
        from as2_agent.inspection.departure85 import MOVES
        from as2_agent.navigation.lattice50 import corridor56, dense
        from as2_agent.navigation.tune63 import SIDE_GOAL_TOLERANCE
        from as2_agent.mapping.passage99 import clear
        from as2_agent.navigation.recovery57 import assess
        from as2_agent.navigation.pivot61 import free
        normal=staging(door)[2]
        frame=rot(pose[2]-scene.yaw)
        hits=(np.argwhere(live.occupied63|live.warning63)-MID)*D
        def measured_clear(path,envelope):
            body=np.column_stack((scene.relative(path[:,:2]),path[:,2]-scene.yaw))
            return free(hits,body,half_width=envelope/2)
        def feasible_yaw(mode,delta):
            start=pose[:2]+delta
            if not approach_area(door,np.r_[start,pose[2]]):
                return None
            depth=float((start-door.mid)@door.out)
            desired=wrap(math.atan2(*(centre-start)[::-1])-normal)
            desired=float(np.clip(desired,-EXTERIOR_VIEW_RAD,EXTERIOR_VIEW_RAD))
            current=wrap(pose[2]-normal)
            local=delta@frame
            # Keep the measured heading if it clears after the step. Otherwise
            # try the ray to the live midpoint and the mapped normal.
            for bearing in dict.fromkeys((current,desired,0.)):
                angle=bearing-current
                if abs(bearing)>EXTERIOR_VIEW_RAD or (mode=="TURN" and abs(angle)<=math.radians(2)):
                    continue
                yaw=pose[2]+angle
                axis=rot(yaw)[:,0]
                cos=math.cos(bearing)
                sill=start+axis*(depth/cos)
                if abs((sill-door.mid)@door.along)+width/(2*cos)+D>door.width/2:
                    continue
                end=start+axis*((depth+self.beyond_m)/cos)
                line=dense(np.array([[*local,scene.yaw+angle],[*((end-pose[:2])@frame),scene.yaw+angle]]))
                if not measured_clear(line,width) or assess(scene,line,width)!="CLEAR":
                    continue
                # Keep ordinary clearance for the translation and pivot.
                move=dense(np.array([[0.,0.,scene.yaw],[*local,scene.yaw],[*local,scene.yaw+angle]]))
                if (not measured_clear(move,PASSAGE) or assess(scene,move)!="CLEAR"
                        or not clear(self.grid,self.lo,[pose,[*start,pose[2]],[*start,yaw]],PASSAGE)
                        or not clear(self.grid,self.lo,[[*start,yaw],[*end,yaw]],width)):
                    continue
                return float(yaw),line
            return None

        result={}
        distances={}
        lateral=float((centre-pose[:2])@rot(pose[2])[:,1])
        sides=("LEFT","RIGHT") if lateral>0 else ("RIGHT","LEFT")
        for mode in ("TURN",*sides,"BACKUP"):
            direction,limit,_=MOVES[mode] if mode!="TURN" else ((0,0),0.,0.)
            axis=rot(pose[2])@direction
            lengths=[limit]
            if mode in sides:
                if resume:
                    if mode!=resume["mode"]:
                        continue
                    limit=min(limit,resume["remaining_m"])
                # Prefer centring on the observed gap without overshooting a jamb.
                ideal=lateral*direction[1]
                lengths=sorted((cm/100 for cm in range(3,math.floor(limit*100+1.e-7)+1)),
                               key=lambda m: (abs(m-ideal),m))
            best_width=0.
            for length in lengths:
                candidate=feasible_yaw(mode,axis*length)
                if candidate is None:
                    continue
                yaw,line=candidate
                if mode not in sides:
                    result[mode]=yaw
                    break
                # The gap centre can graze a second corner farther inside.
                # Prefer room for the side controller's stopping tolerance
                # on both sides, without adding a turn or vetoing a tight fit.
                if mode in result and abs(wrap(yaw-pose[2]))>abs(wrap(result[mode]-pose[2])):
                    continue
                available=corridor56(scene,line)
                if available>best_width:
                    result[mode]=yaw
                    distances[mode]=length
                    best_width=available
                if best_width>=width+2*SIDE_GOAL_TOLERANCE:
                    break
        return result,distances

    def retry_entry(self,door,live,pose,project,*,resume=None):
        """Discard a failed burst, keeping only bounded, non-authorizing hints."""
        scans=list(self.scans.values())
        # A stationary repeat does not consume a physical adjustment. Only
        # one new line and one further correction can be attempted, in total.
        adjustments=sum(bool(r.get("choices") or r.get("adjustment")) for r in self.retries)
        if (self.index or self.state=="CLOSED" or len(scans)!=3
                or len(self.retries)>=3 or self.rechecking
                or not (self.anchor or {}).get("accepted") or not door.lock
                or not approach_view(door,pose) or any(s.get("panel") for s in scans)):
            return False
        self.resume_seq=None
        if self.retries:
            last=self.retries[-1]
            stamps=[last.get("stamp_ns",0),*(s["stamp_ns"] for s in scans)]
            if any(b<=a for a,b in zip(stamps,stamps[1:])):
                return False
            step=last.get("adjustment",{}).get("side63",{})
            if not (resume and step.get("result")=="DEVIATION" and step.get("origin_seq")==resume["seq"]
                    and all(s.get("forward_check")=="COLLISION" for s in scans)):
                resume=None
        else:
            resume=None
        pose=np.asarray(pose,float)
        record=dict(state=self.state,stamp_ns=scans[-1]["stamp_ns"],
                    checks=[s.get("forward_check",s["state"]) for s in scans],
                    strip_hits=[s.get("strip_hits") for s in scans])
        self.adjustments={}
        self.side_distances={}
        # Seeing the line clear once warrants a fresh burst, never entry.
        # Preserve normal adjustment attempts until both have been spent.
        recheck=(adjustments>=2 and self.state=="BLOCKED" and scans[-1].get("forward85")
                 and any(c in ("COLLISION","NARROW") for c in record["checks"][:-1])
                 and all(s.get("source")=="LIDAR" and s.get("strip_hits")==0
                         and s.get("forward_check") in ("COLLISION","NARROW","CLEAR")
                         for s in scans))
        if adjustments>=2 and not recheck:
            return False
        if recheck:
            self.aim_yaw=None
            record["reason"]="RECHECK_CLEAR"
        entries=[s.get("entry85",{}) for s in scans]
        # A different view only proposes a pivot. All three scans must be
        # reacquired after the turn, with the door still sealed meanwhile.
        if (not recheck and self.views==MEETING_PATROL and not self.exiting and project
                and all(e.get("envelope_m") for e in entries)
                and all(s.get("through_cells",0)>=8 for s in scans)
                and scans[-1].get("jambs_verified")
                and any(c in ("OFF_AXIS","ATLAS","JOIN_BLOCKED") for c in record["checks"])):
            from as2_agent.inspection.door_arc85 import inbound_options
            scene=project()
            current=pose[2]
            normal=staging(door)[2]
            desired=wrap(door.heading(pose)-current)
            # Aiming through the centre can leave the nose against the
            # far jamb. Also try the bisector with the wall normal.
            perpendicular=wrap(normal-current)
            middle=wrap(perpendicular+.5*wrap(desired-perpendicular))
            for turn in dict.fromkeys((middle,desired,perpendicular,math.radians(-2),math.radians(2))):
                bearing=wrap(current+turn)
                if (abs(turn)<=math.radians(1) or abs(wrap(bearing-normal))>EXTERIOR_VIEW_RAD
                        or any(abs(wrap(bearing-r.get("choices",{}).get("TURN",bearing+1)))<.01 for r in self.retries)):
                    continue
                choices=inbound_options(self,door,pose,scene,live,bearing=bearing)
                if choices:
                    self.aim_yaw=bearing
                    self.realign=True
                    record.update(reason="REVIEW_CURVE",choices={"TURN":bearing},
                                  turn_deg=round(math.degrees(turn),2))
                    self.retries.append(record)
                    self.scans.clear()
                    self.approach.clear()
                    self.state="EXTERIOR"
                    return True
        # The door-centred strip is wider than the swept body. Returns in
        # that strip can be alongside a clear ray. After a rolling-layer
        # collision only, let the actual swept squares decide each alternative.
        if (not recheck and project and not self.sill_start and hasattr(live,"occupied63") and hasattr(live,"warning63")
                and all(s.get("frame_source") in ("LIVE","ANCHOR","CONTOUR")
                            and s.get("through_cells",0)>=8 and s["through_span_m"]>=.15
                            and (s.get("strip_hits")==0 or s.get("forward_check")=="COLLISION") for s in scans)
                and all(e.get("center_xy_m") and e.get("envelope_m") for e in entries)):
            centres=np.array([e["center_xy_m"] for e in entries])
            if np.linalg.norm(np.ptp(centres,axis=0))<=D:
                centre=np.median(centres,axis=0)
                choices,distances=self._alternatives(door,pose,project(),centre,
                                                    max(e["envelope_m"] for e in entries),live,resume=resume)
                if resume and "TURN" not in choices and resume["mode"] in choices:
                    self.resume_seq=resume["seq"]
                    record.update(resume_seq=self.resume_seq,remaining_m=resume["remaining_m"])
                record.update(center_xy_m=centre.tolist(),choices=choices.copy(),side_distances_m=distances.copy())
                if "TURN" in choices:
                    self.aim_yaw=choices["TURN"]
                    record["turn_deg"]=round(math.degrees(wrap(self.aim_yaw-pose[2])),2)
                else:
                    self.adjustments=choices
                    self.side_distances=distances
                if choices:
                    self.realign=True
        # A newly clear last scan after a transient obstruction needs its
        # own clean burst. Never repeat identical stationary failures.
        if not recheck and not record.get("choices") and self.retries:
            if len(self.retries)>=2 or not scans[-1].get("forward85"):
                return False
        self.retries.append(record)
        self.scans.clear()
        self.approach.clear()
        self.state="EXTERIOR"
        return True

    @property
    def rechecking(self):
        return bool(not self.index and self.retries and self.retries[-1].get("reason")=="RECHECK_CLEAR")

    def try_realign(self,door,pose):
        """A good camera bearing can still put the nose against a jamb."""
        if (self.rechecking or self.sill_start or self.realign or not self.anchor
                or not door.lock or len(self.scans)!=3):
            return False
        scans=list(self.scans.values())
        if not all(s.get("jambs_verified") and not s.get("panel")
                   and s.get("entry85",{}).get("envelope_m") is not None
                   and s["through_cells"]>=8 and s["through_span_m"]>=.15 for s in scans):
            return False
        if (self.views==MEETING_PATROL and not self.exiting
                and any(s.get("forward_check") in ("OFF_AXIS","ATLAS","JOIN_BLOCKED") for s in scans)):
            # retry_entry compares checked bearings before committing to a pivot.
            return False
        if abs(wrap(self.centre_heading(door,pose)-pose[2]))<=math.radians(3):
            return False
        self.realign=True
        self.aim_yaw=None
        self.state="EXTERIOR"
        self.scans.clear()
        self.approach.clear()
        return True

    def obstructed(self,door,live,pose,diag,evidence=None):
        # Once the tail has passed the door, both maps still protect the
        # whole trajectory but the jambs need no longer remain in view.
        depth=float((pose[:2]-door.mid)@door.out)
        if self.index!=1 or depth<-TAIL_CLEAR_M:
            return False
        check=threshold(door,door.mid,live,pose,evidence)
        diag["threshold85"]=check
        if self.forward and "bend_m" in self.forward:
            if check["state"] in ("NO_SCAN","SPAN","BLOCKED") or check.get("panel",False):
                return True
            # Check the remaining straight part only. The controller sweeps
            # the actual bend, including the tail, on this same scan.
            remaining=depth+self.forward["bend_m"]
            if remaining>0:
                axis=rot(pose[2])[:,0]
                cosine=-axis@door.out
                if cosine<=0:
                    return True
                end=np.r_[pose[:2]+axis*remaining/cosine,pose[2]]
                check["forward_clear"]=live_line_clear(live,np.asarray(pose),end)
                return not check["forward_clear"]
            return False
        if self.exiting and self.forward and "curvature" in self.forward:
            # The chord is not the swept route. The caller must recheck
            # the entire outstanding arc on this same scan before motion.
            return check["state"] in ("NO_SCAN","SPAN") or check.get("panel",False)
        if self.forward and check["state"] not in ("NO_SCAN","SPAN"):
            clear=live_line_clear(live,np.asarray(pose),np.asarray(self.forward["end"]),
                                  envelope=self.forward["envelope_m"])
            check["forward_clear"]=clear
            return not clear
        return check["state"] in ("NO_SCAN","SPAN","BLOCKED")

    def regular_entry(self,door,check):
        """Require the verified full-width crossing and fresh floor evidence."""
        return (not self.exiting and self.index==1 and self.state=="OPEN" and door is not None
                and bool(door.lock) and bool((self.anchor or {}).get("accepted"))
                and not check.get("panel") and check.get("state") in ("OPEN","PARTIAL_FRAME")
                and check.get("through_cells",0)>=8 and check.get("through_span_m",0.)>=.15
                and (not self.forward or self.forward["envelope_m"]==PASSAGE))

    def can_probe(self,door,pose,check):
        """First inward leg only, with centre across and tail still in the sill."""
        if not self.regular_entry(door,check):
            return False
        delta=pose[:2]-door.mid
        return bool(0.<=-delta@door.out<TAIL_CLEAR_M
                    and abs(delta@door.along)+PASSAGE/2+D<=door.width/2
                    and -rot(pose[2])[:,0]@door.out>=math.cos(EXTERIOR_VIEW_RAD))

    def entry_jambs(self,door,pose,check):
        """Only forward steering may start while the tail is between the jambs."""
        if self.views!=MEETING_PATROL or not self.regular_entry(door,check):
            return None
        if (self.forward and "bend_m" in self.forward and
                (door.mid-pose[:2])@door.out < self.forward["bend_m"]):
            return None
        pairs=[]
        for centre,width in ((door.mid,door.width),(door.centre,door.lock["width_m"])):
            depth=(centre-pose[:2])@door.out
            if depth<0. or abs((pose[:2]-centre)@door.along)+B+D>width/2:
                return None
            pairs.extend((centre-door.along*width/2,centre+door.along*width/2))
        return np.asarray(pairs)

    def indoor_margin(self,door,pose):
        """Space for the whole body beyond both the surveyed and measured sill."""
        from as2_agent.inspection.semantic85 import in_room
        if (not self.index or self.exiting or self.state!="OPEN" or not (self.anchor or {}).get("accepted")
                or not door or not door.lock or not in_room(self.data,pose)):
            return 0.
        depth=min(float((centre-pose[:2])@door.out) for centre in (door.mid,door.centre))
        return depth-max(TAIL_CLEAR_M,math.hypot(L,B))

    def recovery_space(self,door,pose,scene):
        """Keep general recovery on the current side of the verified sill."""
        if self.withdrawing or (self.sill_start and not self.index):
            return False
        if not self.index:
            # Before verification the entire room boundary is sealed in
            # planning_scene. A distant door lock need not disable recovery.
            return not approach_area(door,pose) and not sill_view(door,pose)
        margin=self.indoor_margin(door,pose)
        if not margin>0:
            return False
        scene.recovery_plane85=(door.out@rot(pose[2]-scene.yaw),margin)
        return True

    def exit_turn(self,door,pose,blocked=False):
        """Pick up the indoor bearing once, beyond the surveyed door plane."""
        from as2_agent.inspection.pose85 import ARRIVAL_RAD,CART_FACE_RADIUS_M,HOME_ADJUST_RADIUS_M
        if self.index!=1 or self.indoor_margin(door,pose)<=0:
            return None
        goal=self.stations[self.views[1]]
        delta=np.asarray(goal[:2])-pose[:2]
        # A crossing bearing is useful only on the way in. Never re-arm it
        # if an in-place camera turn later carries us away from the station.
        distance=np.linalg.norm(delta)
        if distance<=HOME_ADJUST_RADIUS_M:
            self.exit_aligned=True
        if self.exit_aligned:
            # A short forward approach can fail its braking check. Try the
            # saved camera heading if it still points into the arrival area.
            if distance<=CART_FACE_RADIUS_M and (blocked or self.photo_alignment):
                angle=wrap(goal[2]-pose[2])
                if abs(angle)>ARRIVAL_RAD and delta@rot(goal[2])[:,0]>0:
                    self.photo_alignment=True
                    return angle
            return None
        angle=wrap(math.atan2(*delta[::-1])-pose[2])
        if abs(angle)<=.12:
            self.exit_aligned=True
            return None
        return angle

    def advance(self,samples,entry,*,rolling=False):
        if not self.index:
            scans=[self.scans.get(stamp) for *_,stamp in samples]
            self.state=classify([scan for scan in scans if scan])
            if self.state!="OPEN":
                return None
            if not (self.anchor or {}).get("accepted"):
                self.state="NO_ANCHOR"
                return None
            self.rolling_entry=rolling
            line=crossing_line(scans)
            if (rolling or self.sill_start or self.realign or "bend_m" in line or line["envelope_m"]==NARROW_WIDTH
                    or any(s.get("centre_state")=="BLOCKED" for s in scans)):
                self.forward=line
        if self.index+1>=len(self.views):
            return None
        self.entries.append(entry)
        self.saved.extend(samples)
        self.index+=1
        return np.asarray(self.stations[self.station],float)

    def route(self,pose,goal,fixed):
        """Only join the forward part of the surveyed entry. Recheck the join."""
        from as2_agent.inspection.semantic85 import in_room
        if self.state!="OPEN" or not self.index or not in_room(self.data,goal):
            raise ValueError("本轮未确认入口")
        return self._join(pose,goal,fixed,self.index,self.forward)

    def stopped_approach(self,door,pose,fixed):
        """Preflight before committing the photos, opening the portal or changing goals."""
        scans=list(self.scans.values())
        if self.exiting or self.index or self.views!=MEETING_PATROL or not (self.anchor or {}).get("accepted") or not door or not door.lock:
            return None
        if classify(scans)=="OPEN":
            try:
                return self._join(pose,self.stations[self.views[1]],fixed,1,crossing_line(scans))
            except ValueError:
                for sample in scans:
                    sample.update(state="BLOCKED",forward_check="JOIN_BLOCKED")
                    sample.pop("forward85",None)
        return None

    def checked_approach(self,pose,fixed):
        """Preflight the full route without opening the portal or saving photos."""
        from as2_agent.inspection.semantic85 import in_room
        if self.index or not (self.anchor or {}).get("accepted") or len(self.approach)!=3:
            return None
        scans=[self.scans[stamp] for *_,stamp in self.approach]
        goal=self.stations[self.views[1]]
        if classify(scans)!="OPEN" or not in_room(self.data,goal):
            return None
        return self._join(pose,goal,fixed,1,crossing_line(scans))

    def _join(self,pose,goal,fixed,index,forward):
        from as2_agent.mapping.passage99 import clear
        if index==1 and forward and "bend_m" in forward:
            from as2_agent.inspection.door_arc85 import inbound_path
            door=DoorView(self.data["zones"]["MEETING"]["door"],self.data["stations"]["MEETING-C"])
            candidate=inbound_path(door,np.asarray(pose),np.asarray(goal),forward["bend_m"])
            if candidate is not None:
                path,_=candidate
                if clear(self.grid,self.lo,path,PASSAGE):
                    return DoorRoute(path,fixed,1)
            # A fresh replan after the bend must not steer back to the sill.
            if (door.mid-np.asarray(pose[:2]))@door.out<forward["bend_m"]:
                raise ValueError("入室弧线已失效")
            forward=None
        # The leading point is the old camera stop. Never go back to it.
        path=self.path[1:-1] if index==1 else self.path[-2:]
        if index==1 and self.entry_plan is not None:
            path=self.entry_plan[1:]
        exit_index=None
        if index==1 and forward:
            end=np.asarray(forward["end"])
            axis=rot(end[2])[:,0]
            if (end[:2]-pose[:2])@axis>.10:
                # Hold the checked bearing until the rear has cleared the
                # frame. Never snap back to a nearer point before the sill.
                path=np.vstack((end,path[(path[:,:2]-end[:2])@axis>.10]))
                exit_index=1
        nearest=0 if exit_index is not None else int(np.argmin(np.linalg.norm(path[:,:2]-pose[:2],axis=1)))
        joined=np.vstack((pose,path[nearest:]))
        crossing=None
        if exit_index and forward["envelope_m"]==NARROW_WIDTH:
            crossing=forward
        split=exit_index if crossing else 0
        if (math.dist(joined[-1],goal)>1.e-6
                or (crossing and not clear(self.grid,self.lo,joined[:split+1],NARROW_WIDTH))
                or not clear(self.grid,self.lo,joined[split:],PASSAGE)):
            raise ValueError("本次站位无法接入已复核的穿门路线")
        return DoorRoute(joined,fixed,exit_index,crossing)

    def result(self):
        record={} if self.exiting else dict(views=list(self.views))
        if not self.exiting and self.views==MEETING_PATROL:
            record.update(indoor_goal=self.stations[self.views[1]],right_shift_m=RIGHT_SHIFT_M)
        return dict(record,state=self.state,anchor=self.anchor,scans=list(self.scans.values()),
                    entries=self.entries.copy(),view=self.station,rolling_entry=self.rolling_entry,
                    realigned=self.realign,sill_start=self.sill_start,withdrawals=self.withdrawals.copy(),
                    retries=self.retries.copy())


class ExitApproach(DoorRoute):
    """The motion controller follows a moving lookahead on the sealed side."""
    def ahead(self,index,pose,limit):
        for i in range(index+1,len(self)):
            if math.dist(pose[:2],self[i])>=min(.80,limit):
                return i
        return len(self)-1


class MeetingExit(MeetingVisit):
    """Reverse the surveyed normal, never an earlier observation or permission."""
    exiting=True
    beyond_m=EXIT_BEYOND_M

    def __init__(self,template,selected=None):
        from as2_agent.inspection.semantic85 import in_room
        from as2_agent.inspection.door_arc85 import outdoor_goals
        self.data,self.grid,self.lo=template.data,template.grid,template.lo
        ends=self.data["zones"]["MEETING"]["door"]
        normal=DoorView(ends,self.data["stations"]["MEETING-R"])
        self.goals={key:q for key,q in outdoor_goals(normal,self.grid,self.lo,self.beyond_m)
                    if not in_room(self.data,q)}
        if not self.goals:
            raise ValueError("底图上未找到可用的门外目标")
        self.select(selected if selected in self.goals else next(iter(self.goals)))

    def select(self,key):
        """A new target invalidates every previous scan and crossing proof."""
        self.selected=key
        self.entry_plan=self.goals[key][None,:].copy()
        self.door=DoorView(self.data["zones"]["MEETING"]["door"],self.goals[key],exiting=True)
        self.arc_review=None
        self.reset()

    @property
    def station(self):
        return "EXIT_CROSSING" if self.index else "EXIT_APPROACH"

    def goal_context(self,pose,final,live=None):
        """Describe mapped approaches to one door. Never grant passage here."""
        from as2_agent.inspection.door_arc85 import approach_arc
        from as2_agent.mapping.passage99 import clear
        pose=np.asarray(pose,float)
        door=self.door
        hits=None
        if live is not None:
            hits=live.relative(live.boundary())@rot(pose[2]).T+pose[:2]
        candidates={}
        for key,goal in self.goals.items():
            arc=approach_arc(door,pose,goal)
            if arc is None or not clear(self.grid,self.lo,np.vstack((pose,arc.path)),PASSAGE):
                continue
            first=wrap(arc.path[0,2]-pose[2])
            record=dict(xy_m=goal[:2].round(3).tolist(),length_m=round(arc.length,3),
                        initial_turn_deg=round(math.degrees(first),1),
                        curvature=round(arc.curvature,3),
                        remaining_straight_m=round(math.dist(goal[:2],final[:2]),3))
            if hits is not None and len(hits):
                record["nearest_boundary_to_axis_m"]=round(float(cKDTree(hits).query(arc.path[::5,:2])[0].min()),3)
            candidates[key]=record
        return dict(current=self.selected,pose_m_rad=pose.round(3).tolist(),
                    door_xy_m=door.mid.round(3).tolist(),width_m=round(door.width,3),
                    final_xy_m=list(final[:2]),candidates=candidates)

    def plan_approach(self,planner,pose,goal,fixed,**options):
        """Preview an entire outbound curve. Keep the execution scene sealed."""
        from as2_agent.inspection.door_arc85 import approach_arc
        from as2_agent.mapping.passage99 import clear
        if not np.array_equal(goal,self.entry_plan[0]):
            raise ValueError("出门目标与已选路线不一致")
        arc=approach_arc(self.door,np.asarray(pose),np.asarray(goal))
        if (arc is not None and not options
                and clear(self.grid,self.lo,np.vstack((pose,arc.path)),PASSAGE)):
            return ExitApproach(arc.path,fixed)
        return planner(pose,list(goal),**options)

    def run_in(self,door,pose):
        return None

    def advance(self,samples,entry,*,rolling=False):
        from as2_agent.inspection.semantic85 import in_room
        scans=[self.scans.get(sample[-1]) for sample in samples]
        self.state=classify([s for s in scans if s])
        if (self.index or rolling or self.state!="OPEN" or not self.door.lock
                or not (self.anchor or {}).get("accepted")):
            return None
        stamps=[s["stamp_ns"] for s in scans]
        line=crossing_line(scans)
        if any("curvature" in s["forward85"] for s in scans):
            if ("curvature" not in line or any(
                    "curvature" not in s["forward85"]
                    or abs(s["forward85"]["curvature"]-line["curvature"])>1.e-6
                    or math.dist(s["forward85"]["sill"],line["sill"])>.04
                    or s["frame_source"] not in ("LIVE","ANCHOR") for s in scans)):
                self.state="EXIT_UNVERIFIED"
                return None
        end=np.array(line["end"],float)
        if (max(np.diff(stamps))>500_000_000 or any(s.get("panel") for s in scans)
                or in_room(self.data,end) or (end[:2]-self.door.mid)@self.door.out>-.70):
            self.state="EXIT_UNVERIFIED"
            return None
        self.forward=line
        self.saved=list(samples)
        self.last_clear_ns=stamps[-1]
        self.index=1
        return end

    def route(self,pose,goal,fixed):
        from as2_agent.mapping.passage99 import clear
        if (self.state!="OPEN" or not self.index or not self.forward
                or "curvature" in self.forward
                or not np.array_equal(goal,self.forward["end"])
                or not clear(self.grid,self.lo,[pose,goal],self.forward["envelope_m"])):
            raise ValueError("出门路线未通过")
        narrow=self.forward if self.forward["envelope_m"]==NARROW_WIDTH else None
        return DoorRoute([pose,goal],fixed,1,narrow)

    def exit_turn(self,door,pose,blocked=False):
        return None


def arrival(batch,info,data):
    """Verify actual poses and timestamps again in the report process."""
    from as2_agent.inspection.pose85 import ARRIVAL_RAD,arrival_radius,station_error
    from as2_agent.inspection.semantic85 import in_room
    room=info["room85"]
    entered=room.get("state")=="OPEN"
    views=room.get("views",list(ROOM))
    if views not in (list(ROOM),list(MEETING_PATROL)):
        return None
    patrol=views==list(MEETING_PATROL)
    if patrol and entered and room.get("indoor_goal")!=right_photo_pose(data):
        return None
    sites=views if entered else views[:1]
    entries=[*room.get("entries",[]),info.get("station_entry_m")]
    expected_outcome="OBSERVED" if entered else "EXTERIOR_ONLY"
    if (info.get("outcome")!=expected_outcome or info.get("station")!=ROOM[0]
            or info.get("revision")!=data["revision"] or room.get("view")!=sites[-1]
            or len(batch)!=info.get("samples") or len(batch)!=3*len(sites)
            or len(entries)!=len(sites) or len(room.get("scans",[]))!=3
            or classify(room["scans"])!=room["state"]):
        return None
    door=DoorView(data["zones"]["MEETING"]["door"],data["stations"][ROOM[0]])
    if not door.restore(info.get("door85")) or (room.get("anchor") or {}).get("accepted") is not True:
        return None
    anchor=room["anchor"]
    shift=anchor.get("shift_m")
    expected=door.centre-door.mid
    if anchor.get("method")=="ATLAS":
        if not aligned_opening(door,anchor):
            return None
        expected=np.zeros(2)
    if (not isinstance(shift,list) or len(shift)!=2 or not np.allclose(shift,expected)
            or np.linalg.norm(shift)>.60):
        return None
    stop=staging(door)
    rolling=room.get("rolling_entry",False)
    sill=room.get("sill_start",False)
    if sill and (rolling or room.get("realigned")):
        return None
    if rolling and (not entered or any(b["stamp_ns"]-a["stamp_ns"]>APPROACH_GAP_NS
                                        for a,b in zip(room["scans"],room["scans"][1:]))):
        return None
    last=0
    for i,f in enumerate(batch):
        view=sites[i//3]
        t=f.get("sensor_time")
        pose=f.get("pose")
        if (f.get("station")!=view or type(t)!=int or t<=last or not f.get("captured_at")
                or not f.get("jpeg") or pose is None or len(pose)!=3 or not np.isfinite(pose).all()
                or in_room(data,pose)!=(i>=3)):
            return None
        last=t
        if i<3:
            valid_view=(sill_view(door,pose) if sill else
                        approach_view(door,pose) if rolling or room.get("realigned")
                        else exterior_view(door,pose))
            if t!=room["scans"][i]["stamp_ns"] or not valid_view:
                return None
            errors=station_error(pose,stop)
            if abs(errors[1])>EXTERIOR_VIEW_RAD:
                return None
        else:
            goal=right_photo_pose(data) if patrol else data["stations"][view]
            radius=arrival_radius(ROOM[0],entries[i//3],atlas=True)
            errors=station_error(pose,goal)
            if errors[0]>radius or abs(errors[1])>ARRIVAL_RAD:
                return None
    return batch[-1],errors


def describe(item,room):
    state=room["state"]
    opened=("前方通行检查通过，已在门外和室内右侧取景"
            if room.get("views")==list(MEETING_PATROL) else "前方通行检查通过，已进入会议室并在室内两个方向取景")
    note={"OPEN":opened,"CLOSED":"雷达检测到横贯门洞的门板，未进入",
          "BLOCKED":"门口通道受阻，未进入","INSUFFICIENT_LIDAR":"雷达未能确认前方路线可通行",
          "NO_ANCHOR":"门口位置尚未核实"}.get(state,"门口待复核")
    if state=="BLOCKED" and any(s.get("entry85",{}).get("status")=="TOO_NARROW"
                                for s in room.get("scans",())):
        note=f"雷达估计门口净宽不足 {NARROW_WIDTH*100:.0f} 厘米，未进入，门扇状态待核实"
    if state!="OPEN":
        checks={s.get("forward_check") for s in room.get("scans",[])}
        if "TOO_NARROW" not in checks and state!="CLOSED":
            for reason,detail in (("LIVE_OCCUPANCY","当帧占用或地面警告侵入机身路径"),
                                  ("COLLISION","叠加局部历史边界后机身扫掠冲突"),
                                  ("ATLAS","实验室底图未通过机身扫掠检查"),
                                  ("NO_THROUGH_FLOOR","门内地面观测不足"),
                                  ("NO_LINE_FLOOR","穿门方向地面观测不足"),
                                  ("OFF_AXIS","机身朝向偏离开口")):
                if reason in checks:
                    note=detail+"，未进入"
                    break
            else:
                if any(s.get("frame_source")=="MISSING" for s in room.get("scans",[])):
                    note="门框定位缺少当帧支持，未进入"
        if state=="BLOCKED" and room.get("retries"):
            retry=room["retries"][-1]
            adjustment=retry.get("adjustment",{})
            if not adjustment.get("direction"):
                for mode,side in (("LEFT","左"),("RIGHT","右")):
                    distance=retry.get("side_distances_m",{}).get(mode)
                    reason=adjustment.get("checks",{}).get(mode)
                    if distance and reason:
                        note+=f"。上次尝试向{side}移 {distance*100:.0f} 厘米未起步（{reason}）"
        item.update(status="UNREACHED",people="UNKNOWN",light="UNKNOWN",light_source="NONE")
    item.update(entrance=room,door_source="LIDAR",door=state if state in ("OPEN","CLOSED") else "UNKNOWN")
    item["reason"]=note+"。"+item.get("reason","")
