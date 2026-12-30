"""Same-visit doorway observations and the surveyed meeting-room crossing."""
import math

import numpy as np
from scipy.spatial import cKDTree

from as2_agent.navigation.grid50 import B, D, L, PASSAGE, rot, wrap
from limits6 import FRAME_MAX
from path6 import MID
from as2_agent.inspection.doorway85 import DoorView, measured_jambs, pending_cells, through_floor
from as2_agent.navigation.tune63 import NARROW_MAX_GAP, NARROW_WIDTH

ROOM=("MEETING-C","MEETING-L","MEETING-R")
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


def registration(door,fixed,world,shift):
    """Validate a measured jamb pair with the surrounding, independent outline."""
    relative=world-door.mid-shift
    use=np.linalg.norm(relative,axis=1)<2.5
    other=abs(relative[use]@door.out)>.30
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
    return bool(lock and abs(lock["along_m"])<=D and abs(lock["depth_m"])<=2*D
                and abs(lock["width_m"]-door.width)<=D and lock["frames"]>=3
                and record.get("outside",0)>=12 and record.get("before_ratio",0.)>=.90
                and record.get("other_before",0.)>=.90)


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
    from as2_agent.navigation.lattice50 import dense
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
    behind=ground[(ground[:,0]*approach>depth+.18)&(ground[:,0]*approach<depth+.9)
                  &(abs(ground[:,1])<envelope/2)]
    if len(behind)<8 or np.ptp(behind[:,1])<.15:
        return reject("NO_LINE_FLOOR")
    distance=(depth+beyond_m)/approach
    end=np.r_[pose[:2]+distance*axis,pose[2]]
    if not live_line_clear(live,pose,end,envelope=envelope):
        return reject("LIVE_OCCUPANCY")
    if not clear(grid,lo,[pose,end],envelope):
        return reject("ATLAS")
    scene=project()
    delta=distance*rot(scene.yaw)[:,0]
    path=dense(np.array([[0.,0.,scene.yaw],[*delta,scene.yaw]]))
    scan["forward_check"]=assess(scene,path,envelope)
    if scan["forward_check"]!="CLEAR":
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
                opening_m=entry["opening_m"],envelope_m=envelope)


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
    """One odometry binding, a monitored crossing and two indoor views."""
    exiting=False
    beyond_m=.50

    def __init__(self,data,grid,lo,path):
        self.data,self.grid,self.lo=data,grid,lo
        self.path=np.asarray(path,float)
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
        self.retries=[]
        self.adjustments={}
        self.side_distances={}
        self.aim_yaw=None
        self.exit_aligned=False
        self.photo_alignment=False

    @property
    def station(self):
        return ROOM[self.index]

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
            path=planner(pose,self.data["stations"][ROOM[1]],**options)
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
        goal=self.entry_plan[-1,:2] if self.exiting else np.asarray(self.data["stations"][ROOM[1]][:2],float)
        frame=rot(pose[2]-live.yaw)
        target=(goal-pose[:2])@frame
        result=dict(goal="EXIT" if self.exiting else ROOM[1],goal_xy_m=goal.tolist(),opening_m=None,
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
            record=registration(door,fixed,world,np.zeros(2))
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
        if not evidence.get("registered") or evidence.get("scan_ns")!=stamp:
            scan=dict(state="NO_SCAN")
        else:
            scan=threshold(door,centre,live,pose,evidence,anchored=registered)
        scan.update(source="LIDAR",stamp_ns=int(stamp))
        if registered and scan["state"] in ("OPEN","BLOCKED","PARTIAL_FRAME","NO_THROUGH_FLOOR"):
            scan["entry85"]=measurement or self.measure(door,live,pose)
            line=forward_entry(door,live,pose,scan,evidence,project,self.grid,self.lo,
                               beyond_m=self.beyond_m) if project else None
            if line is not None:
                scan.update(state="OPEN",centre_state=scan["state"],forward85=line)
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

    def _alternatives(self,door,pose,scene,centre,width,live):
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
                # Prefer centring on the observed gap without overshooting a jamb.
                ideal=lateral*direction[1]
                lengths=sorted((cm/100 for cm in range(3,round(limit*100)+1)),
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

    def retry_entry(self,door,live,pose,project):
        """Discard a failed burst, keeping only bounded, non-authorizing hints."""
        scans=list(self.scans.values())
        if (self.index or self.state=="CLOSED" or len(scans)!=3 or len(self.retries)>=2
                or not (self.anchor or {}).get("accepted") or not door.lock
                or not approach_view(door,pose) or any(s.get("panel") for s in scans)):
            return False
        pose=np.asarray(pose,float)
        record=dict(state=self.state,stamp_ns=scans[-1]["stamp_ns"],
                    checks=[s.get("forward_check",s["state"]) for s in scans],
                    strip_hits=[s.get("strip_hits") for s in scans])
        self.adjustments={}
        self.side_distances={}
        entries=[s.get("entry85",{}) for s in scans]
        # The door-centred strip is wider than the swept body. Returns in
        # that strip can be alongside a clear ray. After a rolling-layer
        # collision only, let the actual swept squares decide each alternative.
        if (project and not self.sill_start and hasattr(live,"occupied63") and hasattr(live,"warning63")
                and all(s.get("frame_source") in ("LIVE","ANCHOR","CONTOUR")
                            and s.get("through_cells",0)>=8 and s["through_span_m"]>=.15
                            and (s.get("strip_hits")==0 or s.get("forward_check")=="COLLISION") for s in scans)
                and all(e.get("center_xy_m") and e.get("envelope_m") for e in entries)):
            centres=np.array([e["center_xy_m"] for e in entries])
            if np.linalg.norm(np.ptp(centres,axis=0))<=D:
                centre=np.median(centres,axis=0)
                choices,distances=self._alternatives(door,pose,project(),centre,
                                                    max(e["envelope_m"] for e in entries),live)
                record.update(center_xy_m=centre.tolist(),choices=choices.copy(),side_distances_m=distances.copy())
                if "TURN" in choices:
                    self.aim_yaw=choices["TURN"]
                    record["turn_deg"]=round(math.degrees(wrap(self.aim_yaw-pose[2])),2)
                else:
                    self.adjustments=choices
                    self.side_distances=distances
                if choices:
                    self.realign=True
        # Repeat a stationary observation once. A second retry requires
        # a different line to try, not another identical stop at the sill.
        if self.retries and not record.get("choices") and not scans[-1].get("forward85"):
            return False
        self.retries.append(record)
        self.scans.clear()
        self.approach.clear()
        self.state="EXTERIOR"
        return True

    def try_realign(self,door,pose):
        """A good camera bearing can still put the nose against a jamb."""
        if self.sill_start or self.realign or not self.anchor or not door.lock or len(self.scans)!=3:
            return False
        scans=list(self.scans.values())
        if not all(s.get("jambs_verified") and not s.get("panel")
                   and s.get("entry85",{}).get("envelope_m") is not None
                   and s["through_cells"]>=8 and s["through_span_m"]>=.15 for s in scans):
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
        if self.forward and check["state"] not in ("NO_SCAN","SPAN"):
            clear=live_line_clear(live,np.asarray(pose),np.asarray(self.forward["end"]),
                                  envelope=self.forward["envelope_m"])
            check["forward_clear"]=clear
            return not clear
        return check["state"] in ("NO_SCAN","SPAN","BLOCKED")

    def recovery_space(self,door,pose,scene):
        """Keep general recovery on the current side of the verified sill."""
        from as2_agent.inspection.semantic85 import in_room
        if self.withdrawing or (self.sill_start and not self.index):
            return False
        if not self.index:
            # Before verification the entire room boundary is sealed in
            # planning_scene. A distant door lock need not disable recovery.
            return not approach_area(door,pose) and not sill_view(door,pose)
        if (self.exiting or self.state!="OPEN" or not (self.anchor or {}).get("accepted")
                or not door.lock or not in_room(self.data,pose)):
            return False
        # The verified entrance remains open in the route map. A free
        # manoeuvre must not send a corner back through it. Work in the
        # current rolling frame and check the shifted live plane as well.
        depth=min(float((centre-pose[:2])@door.out) for centre in (door.mid,door.centre))
        margin=depth-max(TAIL_CLEAR_M,math.hypot(L,B))
        if not margin>0:
            return False
        scene.recovery_plane85=(door.out@rot(pose[2]-scene.yaw),margin)
        return True

    def exit_turn(self,door,pose,blocked=False):
        """Pick up the indoor bearing once, beyond the surveyed door plane."""
        from as2_agent.inspection.pose85 import ARRIVAL_RAD,CART_FACE_RADIUS_M
        if self.index!=1 or not self.forward or (pose[:2]-door.mid)@door.out>=-TAIL_CLEAR_M:
            return None
        goal=self.data["stations"][ROOM[1]]
        delta=np.asarray(goal[:2])-pose[:2]
        if self.exit_aligned:
            # Near the view, the forward braking probe may touch a wall.
            # Try the final camera bearing once, without changing arrival
            # distance or allowing a shorter braking probe.
            if np.linalg.norm(delta)<=CART_FACE_RADIUS_M and (blocked or self.photo_alignment):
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
            if rolling or self.sill_start or self.realign or any(s.get("centre_state")=="BLOCKED" or
                   s.get("entry85",{}).get("envelope_m")==NARROW_WIDTH for s in scans):
                self.forward=scans[-1]["forward85"]
        if self.index>=2:
            return None
        self.entries.append(entry)
        self.saved.extend(samples)
        self.index+=1
        return np.asarray(self.data["stations"][self.station],float)

    def route(self,pose,goal,fixed):
        """Only join the forward part of the surveyed entry. Recheck the join."""
        from as2_agent.inspection.semantic85 import in_room
        if self.state!="OPEN" or not self.index or not in_room(self.data,goal):
            raise ValueError("本轮未确认入口")
        return self._join(pose,goal,fixed,self.index,self.forward)

    def checked_approach(self,pose,fixed):
        """Preflight the full route without opening the portal or saving photos."""
        from as2_agent.inspection.semantic85 import in_room
        if self.index or not (self.anchor or {}).get("accepted") or len(self.approach)!=3:
            return None
        scans=[self.scans[stamp] for *_,stamp in self.approach]
        goal=self.data["stations"][ROOM[1]]
        if classify(scans)!="OPEN" or not in_room(self.data,goal):
            return None
        return self._join(pose,goal,fixed,1,scans[-1]["forward85"])

    def _join(self,pose,goal,fixed,index,forward):
        from as2_agent.mapping.passage99 import clear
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
        return dict(state=self.state,anchor=self.anchor,scans=list(self.scans.values()),
                    entries=self.entries.copy(),view=self.station,rolling_entry=self.rolling_entry,
                    realigned=self.realign,sill_start=self.sill_start,withdrawals=self.withdrawals.copy(),
                    retries=self.retries.copy())


class MeetingExit(MeetingVisit):
    """Reverse the surveyed normal, never an earlier observation or permission."""
    exiting=True
    beyond_m=EXIT_BEYOND_M

    def __init__(self,template):
        from as2_agent.inspection.semantic85 import in_room
        from as2_agent.mapping.passage99 import clear
        self.data,self.grid,self.lo=template.data,template.grid,template.lo
        ends=self.data["zones"]["MEETING"]["door"]
        normal=DoorView(ends,self.data["stations"]["MEETING-L"])
        yaw=staging(normal)[2]
        self.entry_plan=np.array([[*(normal.mid+d*normal.out),yaw] for d in (.60,0.,-self.beyond_m)])
        if (not in_room(self.data,self.entry_plan[0]) or in_room(self.data,self.entry_plan[-1])
                or not clear(self.grid,self.lo,self.entry_plan[0:1],PASSAGE)):
            raise ValueError("门内复核点不可达")
        self.door=DoorView(ends,self.entry_plan[0])
        self.reset()

    @property
    def station(self):
        return "EXIT_CROSSING" if self.index else "EXIT_STAGING"

    def plan_approach(self,planner,pose,goal,fixed,**options):
        """Allow a short 2 cm grid approach when coarse A* overstates a corner."""
        from as2_agent.mapping.passage99 import clear
        from as2_agent.inspection.semantic85 import in_room
        delta=np.asarray(goal[:2])-pose[:2]
        yaw=math.atan2(*delta[::-1])
        path=np.array([pose,[*pose[:2],yaw],[*goal[:2],yaw],goal])
        if (not options and np.linalg.norm(delta)<=1.5 and clear(self.grid,self.lo,path,PASSAGE)
                and all(in_room(self.data,q) for q in np.linspace(pose,goal,50))):
            return DoorRoute(path[[0,-1]],fixed)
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
        line=scans[-1]["forward85"]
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
    sites=ROOM if entered else ROOM[:1]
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
            goal=data["stations"][view]
            radius=arrival_radius(ROOM[0],entries[i//3],atlas=True)
            errors=station_error(pose,goal)
            if errors[0]>radius or abs(errors[1])>ARRIVAL_RAD:
                return None
    return batch[-1],errors


def describe(item,room):
    state=room["state"]
    note={"OPEN":"前方通行检查通过，已进入会议室并在室内两个方向取景","CLOSED":"雷达检测到横贯门洞的门板，未进入",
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
