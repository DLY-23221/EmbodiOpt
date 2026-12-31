"""One navigation leg per Station. Atlas visits use a fixed odometry goal."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from copy import copy
from datetime import datetime,timezone,timedelta
import math
import time
import cv2
import numpy as np
from follow17 import zero
from as2_agent.navigation.grid50 import D,PASSAGE,wrap,rot
from as2_agent.navigation.tune63 import REVERSE_PROBE
from place47 import CELL
from as2_agent.inspection.semantic85 import NoRoute,StartBlocked,project_fixed
from as2_agent.inspection import route_recovery85
from limits6 import MAX_V
from as2_agent.skills.mission_route80 import TargetRoute
from as2_agent.inspection.turn_recovery85 import PivotTravel,TurnRecovery
from as2_agent.inspection.rolling85 import StationApproach
from as2_agent.inspection.doorway85 import DoorView
from as2_agent.inspection.meeting85 import (APPROACH_FAR_M, APPROACH_GAP_NS, DOOR_DETAIL_M, EXTERIOR_VIEW_RAD, SILL_OBSERVE_S, TAIL_CLEAR_M, MeetingExit,
                                             approach_area, approach_view, exterior_view, sill_view)
from as2_agent.inspection.visit_scan85 import VisitScan
from as2_agent.inspection.route_review85 import RouteReview
from as2_agent.navigation.proof57 import mission_clear
from as2_agent.navigation.recovery57 import Search,assess,yaw_path
from as2_agent.inspection.pose85 import (EQUIPMENT_STATIONS, HOME_ADJUST_RADIUS_M,
                                       arrival_radius, blocked_view, heading_limit as station_heading, station_error)
from as2_agent.inspection.assets85 import POINT_GOALS, ZONE_NAMES, MEETING_PATROL

TZ = timezone(timedelta(hours=8))


def valid_pose(row, revision):
    from as2_agent.inspection.pose85 import valid_pose as validate
    return validate(row,"lab",map_revision=revision or None)


def continuous_turn(rows,start,end,origin):
    """Check only the odometry link between two scans of a read-only demonstration."""
    return origin is not None and feedback_chain(rows,start,end,turn_origin=origin)


def feedback_chain(rows,start,end,*,turn_origin=None):
    """Shared clock, gyro and endpoint checks. Walking needs a separate velocity test."""
    from limits6 import check_state,XY_WIRE_LIMIT,VZ_WIRE_LIMIT
    if len(rows)<2:
        return False
    try:
        previous=None
        integrated=0.
        for row in rows:
            state=check_state(row,row["t"])
            if state not in ("OK","FEEDBACK_LIMIT") or not (0<=row["speed"]<=XY_WIRE_LIMIT
                    and abs(row["vz"])<=VZ_WIRE_LIMIT and row["source_ns"]>0):
                return False
            xy=row["position"][:2]
            if len(xy)!=2 or not all(math.isfinite(v) for v in xy):
                return False
            if turn_origin is not None and math.dist(xy,turn_origin[:2])>.30:
                return False
            if previous is not None:
                dt=(row["source_ns"]-previous["source_ns"])*1e-9
                if not (0<dt<=.12 and 0<row["t"]-previous["t"]<=.15):
                    return False
                step=wrap(row["heading"]-previous["heading"])
                prediction=.5*dt*(row["gyro"]+previous["gyro"])
                if (abs(step)>.35 or abs(step-prediction)>.05
                        or (turn_origin is not None and math.dist(xy,previous["position"][:2])>.055)):
                    return False
                integrated+=step-prediction
            previous=row
        return abs(integrated)<=.10 and all(
            math.dist(row["position"][:2],pose[:2])<.001 and abs(wrap(row["heading"]-pose[2]))<.001
            for row,pose in ((rows[0],start),(rows[-1],end)))
    except (KeyError,TypeError,ValueError,OverflowError):
        return False


def next_leg(route,pose):
    """Follow straight sections only. Stop at a bend or at 0.8 m."""
    start = np.asarray(pose[:2],float)
    delta = np.asarray(route,float)[:,:2]-start
    target = None
    for i,vec in enumerate(delta):
        d = np.linalg.norm(vec)
        if d<.045:
            continue
        axis = vec/d
        earlier=delta[:i]
        if np.any(earlier@axis < -.04) or np.any(abs(earlier[:,0]*axis[1]-earlier[:,1]*axis[0])>.04):
            break
        target = vec*min(1.,.80/d)
        if d>=.80:
            break
    if target is None:
        raise ValueError("路径过短")
    return target


def checked_entry_turn(scene,angle,diag,indoor_goal,room,now,yaw):
    """Return a checked pivot, or let local planning seek a bend to the camera."""
    arc=yaw_path(scene,angle)
    full=assess(scene,arc)
    if indoor_goal is not None:
        bend=diag["indoor_bend85"]=dict(bearing_rad=round(angle,4),full=full)
        if now<room.bend_rejected_until:
            bend["step"]="FINAL_VETO"
            scene.indoor_goal85=indoor_goal
            return angle,None
    if full=="CLEAR":
        return angle,arc
    if indoor_goal is None:
        return angle,None
    # Beyond both sill planes the rear corner may only have room for
    # the next ordinary pivot horizon. Recompute from pose on every scan.
    step=math.copysign(TargetRoute.PIVOT_RAD_S*TargetRoute.PIVOT_PROBE_S,angle)
    # One window per entry. Replanning and repeated clear prefixes must
    # not ratchet a rear corner into a wall. Use odometry, not atlas yaw.
    if room.bend_start is None:
        room.bend_start=now,yaw
    started,origin=room.bend_start
    if not (0<=now-started<TargetRoute.PIVOT_PROBE_S and abs(wrap(yaw-origin))<abs(step)):
        bend["step"]="SPENT"
        scene.indoor_goal85=indoor_goal
        return angle,None
    arc=yaw_path(scene,step)
    bend["step"]=assess(scene,arc)
    if bend["step"]=="CLEAR":
        return step,arc
    scene.indoor_goal85=indoor_goal
    return angle,None


class PointVisit:
    """Project a map goal into odometry and rebind on verified corrections."""
    standoff=0.
    hint_seconds=1.35  # Match the local path cache interval. Ranking only.
    retreat_seconds=15.  # Remember a confirmed obstruction across a turn.

    def __init__(self,room=()):
        self.room=np.asarray(room,float).reshape(-1,2)
        self.portal=None
        self.inside=False
        self.origin=None
        self.index=0
        self.target=None
        self.range_m=None
        self.bypass_side=0
        self.failed_approaches=deque(maxlen=3)
        self.pivot=PivotTravel()
        self.registration=RouteReview()
        self.approach=StationApproach()
        self.failed_departures={}
        self.feedback=()
        self.link={}
        self.bridges=0
        self.pose_only=0

    def bind(self,pose,odom,epoch,stamp,goal,*,state_t=None):
        self.pivot.reset()
        self.registration.restart(keep_cooldown=True)
        self.failed_approaches.clear()
        self.failed_departures.clear()
        self.origin=np.asarray(odom,float).copy()
        self.start=np.asarray(pose,float).copy()
        self.rotation=rot(self.start[2]-self.origin[2])
        self.epoch=epoch
        self.stamp=stamp
        self.state_t=state_t
        self.last_odom=self.origin
        self.goal_xy=np.array(goal[:2],float)
        self.destination=self.to_odom(self.goal_xy)
        self.bypass_side=0
        self.rejected=()
        self.reject_until=-math.inf
        self.retreat_scan=None
        self.retreat_areas=deque(maxlen=3)
        self.room_odom=self.to_odom(self.room)
        self.portal=None

    def set_portal(self,ends):
        """Use the surveyed perimeter with exactly one opening in this binding."""
        from as2_agent.inspection.semantic85 import _entrance
        vertices=self.room.tolist()
        edge,door=_entrance(vertices,ends)
        if edge is None:
            raise ValueError("缺少会议室门框")
        chain=[door[1],*vertices[edge+1:],*vertices[:edge+1],door[0]]
        self.portal=self.to_odom(np.array(chain))

    def to_odom(self,xy):
        return self.origin[:2]+(xy-self.start[:2])@self.rotation

    def planning_scene(self,scene,odom):
        """Overlay a closed room unless this visit has verified the entrance."""
        if not len(self.room_odom):
            return scene
        cells=scene.cells(scene.local(self.room_odom,odom))
        if np.any(cells.max(0)<0) or np.any(cells.min(0)>=scene.occ.shape):
            return scene
        overlay=copy(scene)
        occupied=np.zeros_like(scene.occ,np.uint8)
        if self.portal is None:
            if self.inside:
                occupied.fill(1)
                cv2.fillPoly(occupied,[cells[:,::-1].astype(np.int32)],0)
                cv2.polylines(occupied,[cells[:,::-1].astype(np.int32)],True,1,1)
            else:
                cv2.fillPoly(occupied,[cells[:,::-1].astype(np.int32)],1)
        else:
            line=scene.cells(scene.local(self.portal,odom))
            cv2.polylines(occupied,[line[:,::-1].astype(np.int32)],False,1,1)
        overlay.room_mask85=occupied.astype(bool)
        overlay.occ=scene.occ|overlay.room_mask85
        overlay.known=scene.known & ~overlay.occ
        overlay.refresh70()
        return overlay

    def check_interval(self,state_t,odom):
        """Validate only the measured SDK trajectory, never a motion command."""
        from limits6 import check_state
        from as2_agent.mapping.survey87 import survey_link
        if self.state_t is None or state_t is None or state_t<=self.state_t:
            return dict(ok=False,reason="MISSING_ENDPOINT")
        rows=[s for s in self.feedback if self.state_t<=s["t"]<=state_t]
        if not rows or rows[0]["t"]!=self.state_t or rows[-1]["t"]!=state_t:
            return dict(ok=False,reason="MISSING_ENDPOINT",states=len(rows))
        if any(check_state(s,s["t"])!="OK" for s in rows):
            return dict(ok=False,reason="BAD_FEEDBACK",states=len(rows))
        # Strict endpoint, dual-clock, gyro and displacement checks only.
        # Never use the relaxed manual survey fallback on a visit.
        return survey_link(rows,self.last_odom,odom)

    def estimate(self,odom,epoch,stamp,*,state_t=None):
        dt=stamp-self.stamp
        self.link=dict(scan_ms=round(dt*1e-6,3))
        if (epoch!=self.epoch or dt<=0 or odom.shape!=(3,) or not np.isfinite(odom).all()):
            self.link.update(ok=False,reason="INVALID_ODOMETRY")
            return None
        elapsed=None if self.state_t is None or state_t is None else state_t-self.state_t
        if elapsed is not None:
            if not math.isfinite(elapsed) or elapsed<=0:
                self.link.update(ok=False,reason="STATE_CLOCK")
                return None
            self.link["feedback_ms"]=round(elapsed*1000,3)
        if dt>350_000_000 or (elapsed is not None and elapsed>.35):
            self.link.update(self.check_interval(state_t,odom))
            if not self.link["ok"]:
                return None
            self.bridges+=1
        self.stamp=stamp
        self.state_t=state_t
        self.last_odom=odom.copy()
        xy=self.start[:2]+self.rotation@(odom[:2]-self.origin[:2])
        return np.r_[xy,wrap(self.start[2]+odom[2]-self.origin[2])]

    def reject_curve(self,pose,hits,now):
        if len(hits):
            self.rejected=(np.asarray(hits,float)*CELL)@rot(pose[2]).T+pose[:2]
            self.reject_until=now+self.hint_seconds

    def live_guide(self,path,pose,odom,scene,now,limit,via=None,station_yaw=None):
        from as2_agent.inspection.rolling85 import shortcut
        rejected=self.rejected if now<self.reject_until else ()
        scan=getattr(scene,"confirmed85",getattr(scene,"occupied63",False))
        self.rolling=dict(confirmed_cells=int(np.count_nonzero(scan)),
                          rejected_cells=len(rejected),status="NO_GRID_PATH")
        solved=None
        avoided=()
        if self.retreat_areas:
            self.refresh_retreat(scene,pose,now)
            avoided=self.avoided
        if via is not None:
            solved=path.rolling_path(pose,via,scene,rejected,self.bypass_side,avoided)
            if solved is not None:
                self.rolling["alignment_xy"]=via.tolist()
        if solved is None and len(avoided):
            solved=path.rolling_path(pose,self.goal_xy,scene,rejected,self.bypass_side,avoided)
        if len(avoided):
            self.rolling.update(retreat_cells=len(avoided),alternative=solved is not None)
        if solved is None:
            solved=path.rolling_path(pose,self.goal_xy,scene,rejected,self.bypass_side)
        if solved is None:
            if self.approach.via is not None:
                self.approach.finish()
            # A blocked centre grid has no polyline to publish. The local
            # lattice can still check a real exit, side step or retreat.
            if path.clear_chord(pose[:2],self.goal_xy):
                ray=self.destination-odom[:2]
                self.range_m=min(limit,float(np.linalg.norm(ray)))
                self.target=odom[:2]+ray*(self.range_m/np.linalg.norm(ray))
                self.guide_mode="LOCAL_RECOVERY"
                self.index=self.aim_index=0
                self.remaining=[]
                return True
            return False
        xy,room,cost=solved
        if (station_yaw is not None and via is None and not len(avoided) and not len(rejected)
                and cost is None and len(xy)==2 and room is not None and self.portal is None
                and not self.registration.ambiguous and not self.registration.relocate):
            bend=self.approach.guide(path,pose[:2],self.goal_xy,station_yaw,room)
            if bend is not None:
                # Do not let shortcut() discard a deliberate final bend.
                xy=np.array([pose[:2],bend,self.goal_xy])
                cost=None
                self.rolling["alignment_xy"]=bend.tolist()
        elif self.approach.via is not None:
            self.approach.finish()
        i=1 if cost is None else shortcut(xy,room,cost,path.lo,limit)
        keep_line=i is None
        if keep_line:
            # A swept narrow link can be usable even when no centre-grid
            # shortcut is valid. Keep its direction and the entire live
            # polyline. Never fall back to a chord on the empty atlas.
            self.index=0
            offsets=xy-pose[:2]
            distances=np.linalg.norm(offsets,axis=1)
            # Allow only the sub-cell offset of the measured start. Do not
            # steer at the first cell beyond a turn in the narrow link.
            i=self.straight_end(offsets,distances,limit,offset=CELL*math.sqrt(.5))
            if i is None:
                usable=np.flatnonzero(distances>.10)
                if not len(usable):
                    return False
                i=int(usable[0])
            self.rolling["kept_live_path"]=True
        # The local window is a command horizon. The planned route always
        # ends at the station, including after leaving the original aisle.
        delta=xy[i]-pose[:2]
        best=delta*min(1.,limit/np.linalg.norm(delta))
        self.target=self.to_odom(pose[:2]+best)
        self.range_m=float(np.linalg.norm(self.target-odom[:2]))
        self.index=0
        self.aim_index=1
        self.guide_mode="DIRECT" if not keep_line and i==len(xy)-1 else "LIVE_DETOUR"
        axis=self.goal_xy-pose[:2]
        lateral=(axis[0]*delta[1]-axis[1]*delta[0])/np.linalg.norm(axis)
        self.bypass_side=int(np.sign(lateral)) if abs(lateral)>CELL else 0
        line=xy if keep_line else np.vstack((pose[:2],xy[i:]))
        self.rolling.update(status=self.guide_mode,
                            length_m=round(float(np.linalg.norm(np.diff(line,axis=0),axis=1).sum()),3))
        self.remaining=((line-pose[:2])@rot(pose[2])).round(3).tolist()
        return True

    def guide(self,path,pose,odom,*,scene=None,now=0.,via=None,station_yaw=None):
        """Aim at the station first. Only use the A* bends behind occlusions."""
        limit=2.70
        self.rolling=None
        if scene is not None and hasattr(path,"rolling_path") and path.departure is None:
            if self.live_guide(path,pose,odom,scene,now,limit,via,station_yaw):
                return True
            if self.portal is None and math.dist(path[-1],self.goal_xy)>.01:
                # A conditional indoor path must never become an unchecked
                # shortcut when the exterior rolling solver cannot connect.
                return False
        # Measured departures, narrow links, and configurations where a
        # centre-cell path is unavailable still use the body-aware recovery.
        delta=np.asarray(path,float)[:,:2]-pose[:2]
        distances=np.linalg.norm(delta,axis=1)
        # Move the cursor forward without jumping to a nearby parallel aisle.
        while self.index+1<len(delta) and (distances[self.index+1]<=distances[self.index]
                                            or distances[self.index]<.12):
            self.index+=1
        if getattr(path,"departure",None) is not None:
            # The station remains the target for mission proofs. The selected
            # translation is the only permitted first leg, even with direct sight.
            self.guide_mode="START_"+path.departure.mode
            i=len(path)-1
            self.remaining=[[0.,0.],(delta[1]@rot(pose[2])).round(3).tolist()]
        elif (hasattr(path,"direct_to_goal") and distances[-1]>.10
                and path.direct_to_goal(pose[:2])):
            self.guide_mode="DIRECT"
            i=len(path)-1
            self.remaining=[[0.,0.],(delta[-1]@rot(pose[2])).round(3).tolist()]
        else:
            self.guide_mode="MAP_DETOUR"
            i=path.ahead(self.index,pose,limit) if hasattr(path,"ahead") else self.index
            if i==self.index or distances[i]<=.10:
                # Narrow passage links are verified by a body sweep rather
                # than ordinary floor clearance. Keep their original heading.
                i=self.straight_end(delta,distances,limit)
                if i is not None and hasattr(path,"aligned_end"):
                    i=path.aligned_end(self.index,i,pose)
            if i is None:
                return False
            self.remaining=(delta[self.index:]@rot(pose[2])).round(3).tolist()
        if self.rolling and self.rolling["status"]=="NO_GRID_PATH":
            # Keep the bearing for a verified passage but don't draw a
            # static line through the return that just closed the opening.
            self.remaining=[]
            self.guide_mode="LOCAL_RECOVERY"
        self.aim_index=i
        # Only the local collision window is clipped. Recompute it from the
        # current pose every scan, without a waypoint completion event.
        best=delta[i]*min(1.,limit/distances[i])
        if hasattr(path,"crossing_aim"):
            best=path.crossing_aim(pose,i,best)
        self.target=self.to_odom(pose[:2]+best)
        self.range_m=float(np.linalg.norm(self.target-odom[:2]))
        return True

    def preview_bend(self,scene,odom,previous):
        """Look past a short waypoint only along a checked arc on this detour."""
        from as2_agent.navigation.nav50 import passage_curves, rollout, STATION_PREVIEW
        from as2_agent.navigation.passage_plan65 import live_cells
        from as2_agent.navigation.pivot61 import free
        from as2_agent.navigation.tune63 import APPROACH_CURVATURE
        if self.guide_mode!="LIVE_DETOUR" or self.range_m>=.85 or len(self.remaining)<3:
            return
        line=np.asarray(self.remaining)
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        if line[1,0]<=0. or arc[-1]<=STATION_PREVIEW:
            return
        look=np.array([np.interp(STATION_PREVIEW,arc,u) for u in line.T])
        if look[0]<.85:
            return
        curves=passage_curves(scene,look@rot(scene.yaw).T,previous,station=True)
        # If there is no beneficial offset, preview the direct pursuit arc.
        k=curves[0][0] if curves else 2.*look[1]/(look@look)
        if abs(k)>APPROACH_CURVATURE:
            return
        probe=rollout(scene,.16,.16*k,STATION_PREVIEW)
        body=probe.copy()
        body[:,:2]=scene.relative(probe[:,:2])
        body[:,2]-=scene.yaw
        # Never jump around a corner into a different aisle.
        travel=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(body[:,:2],axis=0),axis=1))]
        expected=np.column_stack([np.interp(travel,arc,u) for u in line.T])
        if (np.max(np.linalg.norm(body[:,:2]-expected,axis=1))>.15
                or assess(scene,probe)!="CLEAR"
                or not free(scene.relative(live_cells(scene)),body)):
            return
        self.target=odom[:2]+look@rot(odom[2]).T
        self.range_m=float(np.linalg.norm(look))
        self.rolling.update(preview_m=STATION_PREVIEW,preview_curvature=round(k,3))

    def next_departure(self,route):
        """Try an unplanned direction first, then cycle cached routes with fresh scans."""
        mode=route.departure.mode
        self.failed_departures.pop(mode,None)
        self.failed_departures[mode]=route
        if any(other not in self.failed_departures for other in route.alternatives):
            return None
        return next(iter(self.failed_departures.values()))

    @property
    def avoided(self):
        return np.vstack([a for a,_ in self.retreat_areas]) if self.retreat_areas else ()

    def refresh_retreat(self,scene,pose,now):
        """Only confirmed returns from this scan can renew an earlier obstruction."""
        from path6 import MID
        from scipy.spatial import cKDTree
        cells=getattr(scene,"occupied63",None)
        tree=None
        for _ in range(len(self.retreat_areas)):
            area,until=self.retreat_areas.popleft()
            if now>=until:
                continue
            if cells is not None and until-now<=self.retreat_seconds-1.:
                if tree is None:
                    xy=(np.argwhere(cells)-MID)*CELL
                    tree=cKDTree(xy@rot(pose[2]).T+pose[:2])
                distances=tree.query(area,distance_upper_bound=.08)[0]
                if np.isfinite(distances).sum()>=max(5,.35*len(area)):
                    until=now+self.retreat_seconds
            self.retreat_areas.append((area,until))

    def begin_retreat(self,scene,pose,leg):
        """Record the actual near returns before the turn or retreat hides them."""
        from path6 import MID
        if self.retreat_scan is not None and self.retreat_scan[0]==leg:
            return
        cells=getattr(scene,"occupied63",None)
        if cells is None:
            return
        xy=(np.argwhere(cells)-MID)*CELL
        ahead=xy[(xy[:,0]>=.20)&(xy[:,0]<=1.60)&(abs(xy[:,1])<=1.)]
        if len(ahead):
            self.retreat_scan=(leg,ahead@rot(pose[2]).T+pose[:2])

    def remember_retreat(self,path,pose,*,scene=None,now=0.,leg=None):
        """Carry the observed extent across a retreat without persisting occupancy."""
        if scene is not None:
            from as2_agent.inspection.rolling85 import obstacle_points
            self.begin_retreat(scene,pose,leg)
            if self.retreat_scan is not None and self.retreat_scan[0]==leg:
                self.retreat_areas.append((self.retreat_scan[1],now+self.retreat_seconds))
            self.retreat_scan=None
            points=obstacle_points(scene,pose)
            if len(points):
                self.rejected=points
                self.reject_until=now+self.hint_seconds
            return
        # Legacy, map-only callers have no live observations.
        if not hasattr(path,"arc"):
            return
        # A return leg can pass beside an earlier aisle. Search near the
        # current cursor so we penalize the approach we just attempted.
        lo,hi=np.searchsorted(path.arc,path.arc[self.index]+np.array([-.80,.80]))
        here=int(lo+np.argmin(np.linalg.norm(path.xy[lo:hi]-pose[:2],axis=1)))
        # End of a 20 cm retreat plus the 40 cm front half of the envelope.
        i=int(np.searchsorted(path.arc,path.arc[here]+.60))
        if i<len(path)-1:
            self.failed_approaches.append(tuple(path[i]))

    def straight_end(self,delta,distances,limit,*,offset=.06):
        # Measure bends on the route itself. Measuring from the displaced body
        # would pull a detouring robot straight back into the same obstacle.
        segment=delta[self.index:]-delta[self.index]
        best=None
        for i in range(self.index,len(delta)):
            d=distances[i]
            if d<=.10:
                continue
            j=i-self.index
            if j>1:
                length=np.linalg.norm(segment[j])
                if length<1e-6:
                    break
                axis=segment[j]/length
                earlier=segment[1:j]
                along=earlier@axis
                if (np.any(along<-.04) or np.any(along>length+.04)
                        or np.any(np.abs(earlier[:,0]*axis[1]-earlier[:,1]*axis[0])>offset)):
                    break
            best=i
            if d>=limit:
                break
        return best

    def avoid_endpoint(self,path,pose,odom,scene):
        """A clipped point can be inside a new obstacle. Try both flanks."""
        from as2_agent.navigation.nav50 import direct_clear
        from as2_agent.navigation.grid50 import L,D
        if self.range_m<2.69 or not hasattr(path,"clear_chord"):
            return
        delta=self.target-odom[:2]
        local=scene.local(self.target,odom)
        # Away from the horizon the regular lattice can route all the way
        # around an object. Do not invent a different physical arrival point.
        if (np.linalg.norm(self.target-self.destination)<.10 or
                scene.dist[tuple(scene.cells(local))]>L+2*D or direct_clear(scene,local)):
            self.bypass_side=0
            return
        side=self.bypass_side or 1
        for offset in (.50,.75,1.00):
            for sign in (side,-side):
                angle=sign*math.asin(offset/self.range_m)
                ray=rot(angle)@delta
                end=pose[:2]+self.rotation@ray
                if (not path.clear_chord(pose[:2],end)
                        or not direct_clear(scene,scene.local(odom[:2]+ray,odom))):
                    continue
                self.bypass_side=sign
                self.target=odom[:2]+ray
                self.range_m=float(np.linalg.norm(ray))
                self.guide_mode="LIVE_DETOUR"
                return


class Station(Search):
    kind = "station"
    person = color = open_item = high_resolution = False
    candidate_review = jpeg = final_jpeg = None

    def __init__(self,cfg,station,operation,goal_pose,planner,revision="",sample_dir=None,*,starts=None,multi=None):
        super().__init__(cfg,step=True)
        self.label,self.operation,self.goal_pose=station,operation,goal_pose
        self.planner,self.revision,self.sample_dir=planner,revision,sample_dir
        self.starts=starts
        self.multi=multi if operation=="teach-turn" else None
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="lab-route")
        self.review_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="lab-localization")
        self.obstacles=VisitScan() if operation=="visit" else None
        self.motion_scene=None
        self.ready=self.settled=0
        self.settle_phase=None
        self.blocked_photo=False
        self.route=self.future=self.outcome=self.last_pose=self.observed_pose=None
        self.phase="LOCATING"
        self.started=self.first_fix=None
        self.recovery=None
        self.recovery_log=[]
        self.samples=[]
        self.history=[]
        self.allowed=None
        self.bad_legs=0
        self.turn_progress=None
        self.teach_origin=self.teach_last=None
        self.teach_still=0
        self.teach_state_t=None
        self.turn_rows=deque(maxlen=2048)
        self.turn_issues=set()
        self.turn_updates=0
        self.teach_view=None
        self.station_scans=[]
        self.station_fix=None
        self.station_peak=0
        self.cart_fix=None
        self.wall_map=None
        self.previous_floor85=self.stopped_floor85=None
        self.rear_atlas85=None
        self.advice=None
        self.request_fix=False
        self.reverse_limits=[]
        self.point_visit=None
        self.door_view=None
        self.meeting=None
        self.exit_template=self.exit_log=self.exit_choice=None
        self.exit_prompted=False
        self.exit_unroutable=set()
        self.route_retry=self.retry_origin=None
        self.retry_modes=set()
        self.corrections=[]
        self.entry_m=None
        self.home_retried=False

    def start_point_visit(self,fix,room=(),*,max_forward=MAX_V):
        if self.operation!="visit" or self.label not in POINT_GOALS or self.goal_pose is None:
            raise ValueError("固定点导航只用于已配置的门外巡检观察点和返回点")
        self.cart_fix=fix
        self.point_visit=PointVisit(room)
        self.turn_recovery=TurnRecovery(fix.reference)
        self.exit_drift_used=False
        self.exit_drift_pending=self.exit_drift_leg=None
        if self.label=="MEETING-C" and fix.reference is not None:
            self.reset_door_view()
        self.route80=TargetRoute(point_goal=True,max_forward=max_forward)

    def reset_door_view(self):
        if self.meeting and self.meeting.exiting:
            self.meeting=MeetingExit(self.exit_template,self.exit_choice)
            self.door_view=self.meeting.door
            return
        data=self.cart_fix.reference[4]
        door=data["zones"]["MEETING"]["door"]
        info=data.get("station_info",{}).get(self.label,{})
        self.door_view=DoorView(door,self.goal_pose,source_pose=info.get("source_pose")) if door else None

    def verify_still(self,g,catalogue):
        """A short independent check of the accepted base transform for read-only teaching.

        Never publish this estimate to the drive layer, terrain or archive.
        """
        self.station_fix=None
        c=catalogue
        pub,prior,hyp=c.published,c.prior,c.hyp
        stamp=g.diag.get("scan_ns")
        meta=g.diag.get("map47") or {}
        if (self.operation not in ("teach","teach-turn","locate") or not stamp or
                not g.diag.get("registered") or meta.get("reset") or not pub or not prior or not hyp
                or c.status!="ALIGNED" or not (c.explicit==pub[4]=="lab")
                or c.source!="as2_shared/lab/current.npz" or hyp[0]!=c.base
                or hyp[2].hex()!=self.revision or c.conflicts70 or c.disputed76 is not None
                or c.history76 is not None or c.inconsistent76 is not None
                or not (meta.get("epoch")==pub[0]==c.local_epoch==prior[3])
                or not np.isfinite(g.twist).all() or np.linalg.norm(g.twist[:2])>.035 or abs(g.twist[2])>.045):
            self.station_scans.clear()
            return
        odom=np.asarray(g.diag["odom30"],float)
        if not np.isfinite(odom).all():
            self.station_scans.clear()
            return
        scans=self.station_scans
        if scans and (scans[-1][0] is not prior or not 0<stamp-scans[-1][1]<=350_000_000):
            scans.clear()
        scans[:]=[s for s in scans if stamp-s[1]<=1_500_000_000]
        if scans and (math.dist(scans[0][2][:2],odom[:2])>.025 or abs(wrap(scans[0][2][2]-odom[2]))>.025):
            scans.clear()
        origin,tf,tree,_=prior
        delta=odom[2]-origin[2]
        shift=(odom[:2]-origin[:2])@rot(origin[2])/CELL
        pts=np.asarray(g.place_features).reshape(-1,2)
        pts=pts[(abs(pts)<48).all(axis=1)]
        cells=np.unique(np.rint(pts@rot(delta).T+shift).astype(int),axis=0)
        scans.append((prior,stamp,odom.copy(),cells))
        if len(scans)<5 or not len(cells):
            return
        landmarks,n=np.unique(np.vstack([s[3] for s in scans]),axis=0,return_counts=True)
        live=landmarks[n>=2]
        self.station_peak=max(self.station_peak,len(live))
        if len(live)<36:
            return
        dist,idx=tree.query(live@rot(tf[2]).T+tf[:2])
        good=dist<=1.7
        if (good.sum()<26 or good.mean()<.70 or np.median(dist)>1.
                or len(np.unique(idx[good]))<.50*len(live)
                or np.linalg.eigvalsh(np.cov(live[good].T))[0]<9
                or c.published is not pub or c.prior is not prior or c.status!="ALIGNED"):
            return
        xy=(shift@rot(tf[2]).T+tf[:2])*CELL
        self.station_fix=(stamp,[*xy.tolist(),wrap(tf[2]+delta)],int(good.sum()))

    def close(self):
        try:
            if self.operation=="survey":
                self.survey.finish()
        finally:
            self.review_pool.shutdown(wait=True,cancel_futures=True)
            self.pool.shutdown(wait=True,cancel_futures=True)

    def observe(self,r,boxes,jpeg,*,masks=(),points=None,pedestrians=(),person_info=()):
        self.allowed=None
        self.motion_scene=None
        if self.operation in ("survey","track"):
            r["survey_boxes"]=[b["box"] for b in boxes if b.get("category")=="person"]
        self.pair=(jpeg,points,datetime.now(TZ).isoformat(timespec="milliseconds"),r["stamp_ns"])
        self.excluded=() if self.operation=="visit" else tuple(tuple(p["box"]) for p in person_info if "box" in p)
        r["mission78"]=dict(kind=self.kind,target=self.label,stage=self.phase,scans=0,
                            confirmed=False,people=[],best=None,range_m=None)
        if self.operation=="visit":
            r["mission78"]["obstacle_source"]="LIDAR"

    def sample_survey(self,r,g,rows):
        if self.operation!="survey" or self.outcome:
            return
        self.phase=self.survey.feed(r,g,self.pair,rows)
        if self.phase=="ODOM_BREAK":
            if self.survey.pause_for_anchor():
                self.phase="AUTO_LOCATING" if self.survey.relocating else "NEW_SUBMAP"
            else:
                self.outcome=self.phase
        r["survey86"]=dict(phase=self.phase,count=self.survey.count)
        if self.survey.relocating and self.survey.local is not None:
            r["survey86"].update(frame="LOCAL",pose=self.survey.local.pose.tolist(),
                                 segment=self.survey.segment,pending=self.survey.pending_count)
            if self.survey.local.hint is not None and self.phase!="WAIT_SCAN":
                local=self.survey.local
                r["survey86"]["motion_hint"]=dict(reason=local.hint[3],candidate_only=True,
                    sample_t=local.hint[0],pose=None if local.candidate is None else local.candidate.tolist())
        elif self.survey.current is not None:
            r["survey86"].update(frame="SURVEY",part=self.survey.part,pose=self.survey.current.tolist())
        if self.survey.alignment:
            r["survey86"]["alignment"]=self.survey.alignment
        if self.survey.link:
            r["survey86"]["link"]=self.survey.link
        if g is not None and "pose" in r["survey86"] and "map17" in r:
            if hasattr(g,"down"):
                r["survey86"]["drops_full"]=(np.argwhere(g.down)-np.array(g.down.shape)//2).tolist()
            r["survey86"]["structure"]=([] if r.get("survey_boxes") else
                np.asarray(getattr(g,"place_features",[])).reshape(-1,2).tolist())

    def hold(self,diag,phase):
        self.phase=diag["phase"]=phase

    def invalidate(self,*,keep_departures=False):
        self.exit_drift_pending=None
        if self.route_retry is not None:
            self.route_retry.prediction.cancel()
            self.route_retry=None
        if self.advice is not None:
            self.advice.reset()
        self.bypass=self.route=None
        self.pass_moving=False
        if self.meeting:
            self.meeting.approach.clear()
        if self.point_visit is not None:
            self.point_visit.index=0
            self.turn_recovery.active=None
            if not keep_departures:
                self.point_visit.failed_departures.clear()
            self.route80.reset_leg()
        if self.future:
            self.future.cancel()
            self.future=None

    def pin_view(self):
        # Keep only a coarse descriptor for checking the lighting calibration.
        if self.label=="MEETING-C" and self.pair[0]:
            import cv2
            from as2_agent.inspection.room85 import brightness
            image=cv2.imdecode(np.frombuffer(self.pair[0],np.uint8),cv2.IMREAD_COLOR)
            if image is not None:
                self.teach_view=brightness(image,features=True)

    def note_turn(self,rows,issue):
        # StateHistory drains the SDK stream even when the scan is rejected.
        # Keep the intermediate samples across multiple skipped camera frames.
        if self.operation!="teach-turn" or self.outcome:
            return
        if issue:
            self.turn_issues.add(issue)
        for row in rows:
            if not self.turn_rows or row["t"]>self.turn_rows[-1]["t"]:
                self.turn_rows.append(row)

    def resume_turn(self,g,epoch,diag):
        meta=g.diag["map47"]
        cause=meta.get("reset")
        if (self.operation!="teach-turn" or self.teach_origin is None
                or self.teach_state_t is None or not epoch>self.epoch
                or cause not in ("INVALID_INPUT","POSE_JUMP")
                or self.turn_issues-{"FEEDBACK_LIMIT"}
                or (cause=="INVALID_INPUT" and "FEEDBACK_LIMIT" not in self.turn_issues)):
            return False
        state_t=g.diag.get("state_t")
        stamp=g.diag.get("scan_ns")
        last,prev=self.teach_last
        if not state_t or not stamp or stamp<=prev:
            return False
        rows=[v for v in self.turn_rows if self.teach_state_t<=v["t"]<=state_t]
        odom=g.diag.get("odom30")
        if (not rows or rows[0]["t"]!=self.teach_state_t or rows[-1]["t"]!=state_t
                or abs((stamp-prev)*1e-9-(state_t-self.teach_state_t))>.15
                or not continuous_turn(rows,last,odom,self.teach_origin)
                or not any(abs(v["gyro"])>.3 for v in rows)):
            return False
        # Only completed views in the verified odometry frame survive the reset.
        if self.multi:
            self.multi.interrupt()
            self.multi.turned=True
        self.invalidate()
        self.station_scans.clear()
        self.samples.clear()
        self.station_fix=self.last_pose=self.observed_pose=None
        self.ready=self.settled=self.teach_still=0
        self.epoch=epoch
        self.teach_last=(np.array(odom,float),stamp)
        self.teach_state_t=state_t
        self.turn_issues.clear()
        self.turn_updates+=1
        self.hold(diag,"WAIT_STILL")
        diag["turn_feedback85"]=len(rows)
        if self.turn_updates==1:
            print("已记录遥控转向，初始取景已保留。请停稳，等待重新定位。",flush=True)
        return True

    def manual_turn(self,g,diag):
        """Remember the view before an operator turns the robot for localization."""
        odom=np.asarray(g.diag.get("odom30"),float)
        stamp=g.diag.get("scan_ns")
        if odom.shape!=(3,) or not np.isfinite(odom).all() or not stamp:
            self.outcome="ODOM_UNCERTAIN"
            return
        if self.teach_origin is not None:
            last,prev=self.teach_last
            if not 0<stamp-prev<=750_000_000:
                self.outcome="ODOM_UNCERTAIN"
                return
            if (math.dist(odom[:2],last[:2])>.12 or abs(wrap(odom[2]-last[2]))>.35
                    or math.dist(odom[:2],self.teach_origin[:2])>.30):
                self.outcome="POSE_JUMP"
                return
        self.teach_last=(odom.copy(),stamp)
        self.teach_state_t=g.diag.get("state_t")
        self.turn_issues.clear()
        if (not np.isfinite(g.twist).all() or np.linalg.norm(g.twist[:2])>.035
                or abs(g.twist[2])>.045 or not self.pair[0]):
            self.teach_still=0
            self.ready=self.settled=0
            self.last_pose=None
            self.hold(diag,"WAIT_STILL")
            return
        self.teach_still+=1
        if self.teach_still<5:
            self.hold(diag,"WAIT_STILL")
            return
        if self.teach_origin is None:
            self.teach_origin=odom.copy()
            self.pin_view()
            print("已记住初始取景。若仍未定位，可在周围留空时用遥控器缓慢原地转向开阔处，再停稳。程序只读。",flush=True)
        elif self.teach_still==5:
            degrees=math.degrees(wrap(odom[2]-self.teach_origin[2]))
            print(f"已停稳，相对初始取景转动 {degrees:+.1f}°，正在匹配实验室底图。",flush=True)
        return True

    def wait_still(self,g,diag,phase):
        """Do not mix samples from inside the photo area with an exit check."""
        self.invalidate()
        if self.settle_phase!=phase:
            self.settle_phase=phase
            self.settled=0
            self.samples.clear()
        self.hold(diag,phase)
        if (np.linalg.norm(g.twist[:2])>.035 or abs(g.twist[2])>.045
                or not np.isfinite(g.twist).all() or not self.pair[0] or self.pair[1] is None):
            self.settled=0
            self.samples.clear()
            return False
        self.settled+=1
        return self.settled>=5

    def retry_arrival(self,diag):
        """Bound full turn-and-approach retries after losing the settled radius."""
        if self.home_retried or diag["home_adjust85"]["turn_away"]:
            self.outcome="HOME_ADJUST_BLOCKED" if self.label=="HOME" else "BLOCKED"
            self.hold(diag,self.outcome)
            return False
        self.home_retried=True
        self.entry_m=None
        for key in ("home_entry_m","cart_entry_m","station_entry_m"):
            if key in diag:
                diag[key]=None
        return True

    def station_pivot(self,r,diag,angle,arc):
        cmd=[0.,0.,math.copysign(TargetRoute.PIVOT_RAD_S,angle)]
        if not self.obstacles.clearance(r,diag,cmd,"station",reach=0.):
            return self.hold(diag,diag["phase"])
        self.allowed="SCAN"
        self.hold(diag,"STATION_FACE")
        return "SCAN",cmd,arc

    def door_projector(self,g,pose,diag,live):
        """Test the open perimeter on a copy. Keep the executing scene sealed."""
        room=self.meeting
        def entry_scene():
            point=copy(self.point_visit)
            point.set_portal(room.data["zones"]["MEETING"]["door"])
            scene=self.wall_map.reconcile(live,pose,diag) if self.wall_map is not None else live
            bound=point.planning_scene(scene,np.asarray(g.diag["odom30"]))
            return project_fixed(bound,pose,self.turn_recovery.fixed,detail_m=DOOR_DETAIL_M)
        return entry_scene if self.turn_recovery.fixed is not None else None

    def exit_context(self,pose,live):
        context=self.meeting.goal_context(pose,self.goal_pose,live)
        for key in self.exit_unroutable:
            context["candidates"].pop(key,None)
        context["unroutable"]=sorted(self.exit_unroutable)
        return context

    def select_exit_goal(self,choice):
        room=self.meeting
        point=self.point_visit
        if (not room or not room.exiting or room.index or point.portal is not None
                or choice not in room.goals or room.selected==choice):
            return
        room.select(choice)
        self.exit_choice=choice
        self.door_view=room.door
        self.set_destination(room.entry_plan[0])
        self.exit_log.update(goal=choice,target=room.entry_plan[0].tolist())

    def exit_arc_step(self,r,g,pose,diag,live):
        """Look through the opening on a copy. Keep the execution mask closed until verified."""
        from as2_agent.inspection.door_arc85 import exit_arc,floor_beyond
        from as2_agent.inspection.meeting85 import threshold
        point,room,door=self.point_visit,self.meeting,self.door_view
        odom=np.asarray(g.diag["odom30"],float)
        stamp=r["stamp_ns"]
        crossing=bool(room.index)
        review=room.arc_review
        local=self.route80.local
        if (not door.lock or not (room.anchor or {}).get("accepted")
                or point.registration.ambiguous or point.registration.relocate
                or not g.diag.get("registered") or g.diag.get("scan_ns")!=stamp or self.pair[3]!=stamp
                or self.turn_recovery.fixed is None or self.turn_recovery.active
                or local.back is not None or local.turn_start is not None or local.door_turn is not None
                or self.route80.side.anchor is not None or self.route80.rescan.anchor is not None
                or self.exit_drift_pending is not None or getattr(self.route,"departure",None)
                or (self.advice is not None and self.advice.active is not None)):
            if crossing:
                return True,self.stop_exit(diag,"EXIT_UNVERIFIED")
            return False,None
        check=threshold(door,door.mid,live,pose,g.diag,anchored=True)
        detail=diag["exit_arc85"]=dict(frame_source=check.get("frame_source"))
        if check["state"] in ("SPAN","NO_SCAN") or check.get("panel"):
            detail["state"]="OCCLUDED"
            if crossing:
                return True,self.stop_exit(diag,"EXIT_BLOCKED")
            return False,None
        bound=self.obstacles.bind(r,g,live)
        if bound is None:
            return True,self.hold(diag,"LIDAR_UNAVAILABLE")
        opened=self.door_projector(g,pose,diag,bound)()
        prior=room.forward if crossing else review
        lateral=abs((pose[:2]-door.mid)@door.along)
        arc=exit_arc(room,pose,opened,previous=prior) if (
            prior or lateral>.12 or room.selected!="EXIT_CENTER") else None
        # From the side, a long lookahead can point straight at a jamb.
        # Use the tangent of the outbound curve while the door stays sealed.
        if (prior is None and lateral>.12 and (arc is None or arc.width<.50)
                and local.passage.narrow is None and local.passage.world is None
                and check["frame_source"] in ("LIVE","ANCHOR") and check["through_cells"]>=8
                and not self.samples and not live.reverse_hold63 and not getattr(live,"retry63",None)):
            from as2_agent.inspection.door_arc85 import approach_arc
            guide=approach_arc(door,np.asarray(pose),room.entry_plan[0])
            if guide is not None:
                normal=math.atan2(*(-door.out)[::-1])
                turn=wrap(guide.path[0,2]-normal)
                # A grazing tangent can leave the nose pointing at the jamb.
                # Aim for at least half the forward component along the door
                # normal, including pivot tolerance. Recheck the measured arc.
                tolerance=math.radians(3.)
                limit=math.acos(.5)-tolerance
                aim=normal+np.clip(turn,-limit,limit)
                angle=wrap(aim-pose[2])
                if tolerance<abs(angle)<math.pi/2:
                    sealed=project_fixed(point.planning_scene(bound,odom),pose,
                                         self.turn_recovery.fixed,detail_m=DOOR_DETAIL_M)
                    pivot=yaw_path(sealed,angle)
                    if assess(sealed,pivot)=="CLEAR":
                        self.invalidate()
                        self.motion_scene=sealed
                        detail.update(state="TURN_TO_ARC",turn_rad=float(angle))
                        return True,self.station_pivot(r,diag,angle,pivot)
        if arc is None:
            detail["state"]="NO_CLEAR_ARC"
            if crossing:
                return True,self.stop_exit(diag,"EXIT_BLOCKED")
            return False,None
        plan=arc.record(door)
        detail.update(plan)
        scene=opened
        path=arc.path
        if not crossing:
            measurement=diag["entry85"]
            if (measurement["envelope_m"]!=.42 or check["through_cells"]<8
                    or check["through_span_m"]<.15 or not floor_beyond(live,pose,arc)):
                detail["state"]="NO_THROUGH_PROOF"
                return False,None
            if check["frame_source"] in ("LIVE","ANCHOR"):
                if review is None:
                    room.arc_review=plan
                    self.samples.clear()
                    room.scans.clear()
                    self.settled=0
                detail["state"]="REVIEW"
                if not self.wait_still(g,diag,"EXIT_ARC_REVIEW"):
                    return True,None
                if self.samples and stamp-self.samples[-1][-1]<250_000_000:
                    return True,None
                check.update(state="OPEN",stamp_ns=stamp,source="LIDAR",forward85=plan,
                             entry85=measurement,forward_check="CLEAR",path_width_m=arc.width)
                room.scans[stamp]=check
                self.samples.append((r["t_s"],list(pose),*self.pair))
                detail["samples"]=len(self.samples)
                if len(self.samples)==3:
                    target=room.advance(self.samples,None)
                    if target is None:
                        return True,self.stop_exit(diag,"EXIT_UNVERIFIED")
                    room.arc_review=None
                    point.set_portal(room.data["zones"]["MEETING"]["door"])
                    self.set_destination(target)
                    detail["state"]="VERIFIED"
                    print("门内三帧弧线复核通过，沿实测可用空间出门。",flush=True)
                return True,None
            # A missing jamb may guide the approach only. Rebuild with the
            # room completely sealed and never follow a preview across it.
            if review is not None:
                return False,None
            path=path[(path[:,:2]-door.mid)@door.out>=.55]
            if len(path)<2 or math.dist(path[0,:2],path[-1,:2])<.16:
                return False,None
            scene=project_fixed(point.planning_scene(bound,odom),pose,self.turn_recovery.fixed,
                                detail_m=DOOR_DETAIL_M)
        target=copy(point)
        target.target=point.to_odom(path[-1,:2])
        target.range_m=math.dist(target.target,odom[:2])
        scene.door_curve85=(arc.curvature,float((pose[:2]-door.mid)@door.out))
        scene.protected_door85=True
        self.motion_scene=scene
        detail["state"]="CROSSING" if crossing else "SEALED_APPROACH"
        diag["guide85"]=detail["state"]
        r["nav50"]["station_route85"]=((path[:,:2]-pose[:2])@rot(pose[2])).round(3).tolist()
        r["mission78"].update(confirmed=True,range_m=target.range_m,target_odom_m=target.target.tolist(),
                              dock_odom_m=point.destination.tolist(),epoch=point.epoch)
        action=self.route80.approach(r,g,bound,odom,diag,target,self.obstacles,scene=scene)
        self.phase=diag["phase"]
        if action:
            self.allowed=action[0]
        return True,action

    def door_sample(self,g,pose,diag,live):
        room=self.meeting
        project=self.door_projector(g,pose,diag,live)
        return room.sample(self.door_view,live,pose,self.pair[3],evidence=g.diag,
                           project=project,measurement=diag.get("entry85"))

    def withdraw_sill(self,r,g,live,bound,pose,odom,diag):
        """Re-use the measured retreat controller. No pivot, sidestep or entry."""
        room=self.meeting
        action=self.turn_recovery.step(self.route80,r,g,live,bound,pose,odom,diag,
            self.point_visit,self.obstacles,0.,allow_exit=True,entry_modes={"BACKUP":pose[2]})
        self.phase=diag["phase"]
        if action:
            if action[0]!="BACKUP":
                self.invalidate()
                self.outcome="DOOR_UNVERIFIED"
                return self.hold(diag,self.outcome)
            self.allowed=action[0]
            self.motion_scene=self.route80.scene
            return action
        if r["nav50"].get("completed_leg67") is not None:
            room.withdrawals.append(dict(seq=r["seq"],pose=list(pose)))
            room.withdrawing=False
            room.sill_since=r["t_s"]
            self.turn_recovery.reset()
            self.reset_door_view()
            self.invalidate()
            return self.hold(diag,"STATION_REPLAN")
        if not self.turn_recovery.active and r["t_s"]-room.sill_since>=2*SILL_OBSERVE_S:
            self.invalidate()
            self.outcome="DOOR_UNVERIFIED"
            return self.hold(diag,self.outcome)

    def crossing_in_motion(self,r,g,pose,diag,live):
        """Join the approach to the indoor route on the third clear scan."""
        room=self.meeting
        burst=room.approach
        stamp=self.pair[3]
        if (not room.anchor or not self.door_view.lock or room.adjustments or self.samples
                or not self.pair[0] or self.pair[1] is None or not np.isfinite(g.twist).all()
                or g.twist[0]<=.035 or not approach_view(self.door_view,pose)
                or self.turn_recovery.active or self.route80.local.back is not None
                or self.route80.side.anchor is not None or getattr(self.route,"departure",None)):
            burst.clear()
            return None
        if burst and not 0<stamp-burst[-1][-1]<=APPROACH_GAP_NS:
            burst.clear()
        scan=self.door_sample(g,pose,diag,live)
        if not scan.get("forward85"):
            burst.clear()
            diag["entry_progress85"]=dict(count=0,state=scan["state"])
            return None
        burst.append((r["t_s"],list(pose),*self.pair))
        del burst[:-3]
        status=diag["entry_progress85"]=dict(count=len(burst),state="CHECKING")
        if len(burst)<3:
            return None
        try:
            route=room.checked_approach(pose,self.turn_recovery.fixed)
        except ValueError:
            status["state"]="JOIN_BLOCKED"
            return None
        if route is None:
            status["state"]="INCONSISTENT"
            return None
        entry=math.dist(pose[:2],self.door_view.target[:2])
        target=room.advance(burst,entry,rolling=True)
        status["state"]="OPEN"
        self.point_visit.set_portal(room.data["zones"]["MEETING"]["door"])
        self.set_destination(target)
        self.route=route
        diag["room85"]=room.station
        print("行进中三帧穿门复核通过，沿已检查路线前往室内观察点。",flush=True)
        return target

    def floor_fix85(self,r,g):
        """Only a current, registered scan in this visit's atlas can transfer ground."""
        point=self.point_visit
        meta=g.diag.get("map47") or {}
        return (self.wall_map is not None and self.cart_fix is not None
                and point is not None and point.origin is not None and self.recovery is None
                and not point.registration.ambiguous and not point.registration.relocate
                and g.diag.get("registered") and not meta.get("reset")
                and meta.get("epoch")==point.epoch
                and point.stamp==r["stamp_ns"]==g.diag.get("scan_ns"))

    def stop_exit(self,diag,reason):
        self.invalidate()
        self.allowed=None
        self.samples.clear()
        self.point_visit.portal=None
        self.outcome=reason
        self.exit_log=dict(status=reason,door=self.meeting.result() if self.meeting else None)
        return self.hold(diag,reason)

    def capture(self,r,g,pose,diag,live=None):
        equipment=self.operation=="visit" and self.label in EQUIPMENT_STATIONS
        if self.blocked_photo:
            diag["blocked_view85"]=True
        still=self.wait_still(g,diag,"STATION_SETTLE")
        if equipment:
            diag["equipment_frames85"]=len(self.samples)
        if not still:
            return
        self.observed_pose=pose
        if self.operation=="teach":
            self.pin_view()
        if self.operation=="teach-turn":
            # map_T_initial = map_T_current * inverse(odom_T_current) * odom_T_initial
            current=self.teach_last[0]
            angle=wrap(pose[2]-current[2])
            c,s=math.cos(angle),math.sin(angle)
            dx,dy=self.teach_origin[:2]-current[:2]
            self.observed_pose=[float(pose[0]+c*dx-s*dy),float(pose[1]+s*dx+c*dy),
                                float(wrap(angle+self.teach_origin[2]))]
        if self.operation in ("teach","teach-turn","locate"):
            self.outcome="LOCATED"
        elif self.operation=="visit" and self.label=="HOME" and not self.meeting:
            self.outcome="RETURNED"
        else:
            room=self.meeting
            collect=len(self.samples)<3
            if collect:
                if self.samples and r["t_s"]-self.samples[-1][0]<.25:
                    return
                self.samples.append((r["t_s"],pose,*self.pair))
                if equipment:
                    diag["equipment_frames85"]=len(self.samples)
            if collect and room and not room.index:
                room.approach.clear()
                self.door_sample(g,pose,diag,live)
            if len(self.samples)>=3:
                if room:
                    checked=None
                    if not room.exiting and not room.index and room.views==MEETING_PATROL:
                        scans=list(room.scans.values())
                        if (not room.reobserved and not room.sill_start and len(scans)==3
                                and not any(scan.get("panel") for scan in scans)
                                and any(scan.get("frame_source")=="MISSING" for scan in scans)
                                and scans[-1].get("jambs_verified") and not room.retries):
                            room.reobserved=True
                            self.samples.clear()
                            room.scans.clear()
                            diag["entry_retry85"]=dict(reason="FRESH_JAMBS")
                            return self.hold(diag,"STATION_SETTLE")
                        checked=room.stopped_approach(self.door_view,pose,self.turn_recovery.fixed)
                    target=room.advance(self.samples,self.entry_m)
                    if target is not None:
                        # Two bearings at one physical stop share the measured entry.
                        # Changing the camera heading still requires a fresh photo burst.
                        same_stop=(not room.exiting and room.index==2
                                   and np.array_equal(target[:2],self.point_visit.goal_xy))
                        entry=self.entry_m
                        self.point_visit.set_portal(room.data["zones"]["MEETING"]["door"])
                        self.set_destination(target)
                        if checked is not None:
                            self.route=checked
                        if same_stop:
                            self.entry_m=entry
                        if room.exiting:
                            print("门内三帧通行复核通过，沿已检查路线出门。",flush=True)
                        else:
                            print("门口复核通过，前往室内观察点",room.station,flush=True)
                        return self.hold(diag,"STATION_REPLAN")
                    if room.index:
                        self.samples=room.saved+self.samples
                    elif (room.try_realign(self.door_view,pose)
                          or room.retry_entry(self.door_view,live,pose,self.door_projector(g,pose,diag,live),
                              resume=self.route80.side.entry_remainder(
                                  (r["task"],None,g.diag["map47"]["epoch"]),np.asarray(g.diag["odom30"])))):
                        self.samples.clear()
                        if room.realign or room.adjustments:
                            self.settled=0
                        diag["entry_retry85"]=room.retries[-1] if room.retries else dict(state="REALIGN")
                        if room.rechecking:
                            print("门口最新一帧恢复通行，保持停稳，重新采集三帧复核。",flush=True)
                        turn=diag["entry_retry85"].get("turn_deg")
                        if turn is not None:
                            side="左" if turn>0 else "右"
                            print(f"原穿门方向受阻，尝试向{side}微调 {abs(turn):.2f}°，停稳后重新采三帧复核。",flush=True)
                        return self.hold(diag,"STATION_REPLAN")
                    if room.exiting:
                        unverified=not room.anchor or room.state in ("INCOMPLETE","EXIT_UNVERIFIED")
                        return self.stop_exit(diag,"EXIT_UNVERIFIED" if unverified else "EXIT_BLOCKED")
                    print("会议室门口复核",room.state,"已取景",len(self.samples),"帧",flush=True)
                self.outcome="EXTERIOR_ONLY" if room and not room.index else "OBSERVED"
                if (self.outcome=="OBSERVED" and live is not None and self.floor_fix85(r,g)
                        and hasattr(live,"floor_clock85")):
                    from as2_agent.following.trail58 import stopped_floor
                    self.stopped_floor85=stopped_floor(live,pose,g.diag["odom30"],live.floor_clock85,
                                                       r["stamp_ns"],self.revision)
                if equipment:
                    print(f"{self.label} 已到达观察区，已停稳拍摄 3 帧，等待核对数量。",flush=True)

    def set_destination(self,target):
        self.invalidate()
        self.turn_recovery.reset()
        self.point_visit.approach=StationApproach()
        self.point_visit.pivot.reset()
        self.route80.local.reset_advance()
        self.point_visit.goal_xy=np.asarray(target[:2],float).copy()
        self.point_visit.destination=self.point_visit.to_odom(self.point_visit.goal_xy)
        self.point_visit.failed_approaches.clear()
        self.entry_m=self.settle_phase=self.observed_pose=None
        self.home_retried=False
        self.settled=self.bad_legs=0
        self.samples.clear()

    def record_pose(self,pose,now):
        pose=list(map(float,pose))
        if self.last_pose is not None and (math.dist(pose[:2],self.last_pose[:2])>.15
                or abs(wrap(pose[2]-self.last_pose[2]))>.13):
            return False
        self.last_pose=pose
        if self.first_fix is None:
            self.first_fix=now
        if not self.history or now-self.history[-1][0]>=.5:
            self.history.append([round(now,3),*pose])
        return True

    def review_guard(self,yaw_rate):
        """Keep each active manoeuvre in its original frame until it finishes."""
        local=self.route80.local
        if (self.meeting and self.meeting.index) or (self.door_view and self.door_view.lock
                and (not self.meeting or self.meeting.anchor)):
            return "DOOR"
        if self.turn_recovery.active is not None:
            return "RECOVERY"
        if local.back is not None:
            return "BACK"
        if self.route80.side.anchor is not None:
            return "SIDE"
        if local.passage.narrow is not None:
            return "NARROW"
        if local.turn_start is not None or self.route80.rescan.anchor is not None or abs(yaw_rate)>.24:
            return "TURN"
        return None

    def begin_recovery(self,r,g,diag,cause):
        """Retain the station goal only. Never bridge a broken map transform."""
        self.previous_floor85=None
        if self.meeting and self.meeting.exiting:
            # No crossing permission survives an odometry or registration break.
            if self.meeting.index:
                return self.stop_exit(diag,"EXIT_UNVERIFIED")
            self.meeting=self.door_view=None
        meta=g.diag.get("map47") or {}
        point=self.point_visit
        if self.recovery is None:
            self.recovery=dict(cause=cause,reset=meta.get("reset"),seq=r["seq"],
                               started_s=r["t_s"],status="WAITING")
            if cause=="TASK_RELOCALIZE" and point is not None and point.inside:
                self.recovery["must_be_inside"]=True
            if cause=="ODOMETRY_GAP" and point is not None:
                self.recovery["odometry85"]=point.link.copy()
            self.recovery_log.append(self.recovery)
            print(f"巡检途中定位中断 {meta.get('reset') or cause}，停车后重新定位，保留目标 {self.label}。",flush=True)
        self.recovery["after_ns"]=r["stamp_ns"]
        self.epoch=meta.get("epoch")
        self.allowed=self.motion_scene=None
        self.invalidate()
        self.samples.clear()
        self.ready=self.settled=0
        self.settle_phase=self.turn_progress=None
        self.blocked_photo=False
        self.last_pose=self.observed_pose=self.entry_m=None
        self.pass_checked=False
        if point is not None:
            point.origin=point.target=point.range_m=None
            self.route80.local.reset_advance()
            point.pivot.reset()
            point.approach=StationApproach()
            point.registration.restart()
            point.portal=None
            self.turn_recovery.reset()
            if self.door_view is not None:
                self.reset_door_view()
            if self.meeting:
                self.meeting.reset()
        if self.cart_fix is not None:
            self.cart_fix.reacquire(r["stamp_ns"])
        diag["recovery85"]=self.recovery.copy()
        self.hold(diag,"RELOCALIZING")

    def advance_odometry(self,r,g,diag):
        """After the global fix, consume registered scans even without an image."""
        point=self.point_visit
        meta=g.diag.get("map47") or {}
        stamp=g.diag.get("scan_ns")
        if meta.get("reset") or meta.get("epoch")!=point.epoch:
            return "MAP_RESET"
        if not stamp or stamp!=r["stamp_ns"] or not np.isfinite(g.twist).all():
            point.link=dict(ok=False,reason="INVALID_SCAN_OR_TWIST")
            pose=None
        else:
            pose=point.estimate(np.asarray(g.diag.get("odom30"),float),meta["epoch"],
                                stamp,state_t=g.diag.get("state_t"))
        diag["odometry85"]=point.link.copy()
        self.cart_fix.last_check={}
        self.cart_fix.reason=diag["cart99"]="ROUTE_ODOMETRY" if pose is not None else "ODOMETRY_GAP"
        if pose is None:
            return "ODOMETRY_GAP"
        if not self.record_pose(pose,r["t_s"]):
            return "POSE_JUMP"
        # applied_turn61 is present only for acknowledged pure turns.
        if r.get("applied57") or self.route80.side.anchor is not None:
            point.pivot.reset()
            self.exit_drift_pending=None
        note=point.pivot.update(point.last_odom,stamp,r.get("applied_turn61"))
        if note is not None:
            diag["pivot85"]=note

    def exit_drift_step(self,r,g,scene,diag,odom,point,door,eligible):
        """Recover an observed pivot offset once, without granting door passage."""
        if self.exit_drift_used:
            return False
        travel=point.pivot
        if (not eligible or point.portal is not None or point.registration.ambiguous
                or point.registration.relocate or not r.get("trail58") or not r.get("back57")
                or r.get("reverse_hold63") or r.get("reverse_replan63")
                or self.turn_recovery.fixed is None or self.route80.local.back is not None
                or (self.advice is not None and (self.advice.pending or self.advice.active is not None))):
            self.exit_drift_pending=None
            return False
        now=r["t_s"]
        braking=self.exit_drift_pending is not None
        if braking:
            origin,started=self.exit_drift_pending
            if not 0<now-started<=2.:
                self.exit_drift_used=True
                self.exit_drift_pending=None
                diag["exit_drift85"]=dict(status="BRAKE_TIMEOUT")
                return True
        else:
            if "pivot85" not in diag or travel.origin is None:
                return False
            origin=travel.origin.copy()

        # The body can coast or settle back during braking. Re-evaluate
        # the entire trigger against the measured pose before requesting a leg.
        axis=rot(odom[2])[:,0]
        along=float((odom[:2]-origin[:2])@axis)
        length=min(3*D,along-D/2)
        distance=np.linalg.norm(odom[:2]-point.destination)
        away=distance-np.linalg.norm(origin[:2]-point.destination)
        gain=distance-np.linalg.norm(odom[:2]-axis*length-point.destination)
        if (along+1e-9<3*D or abs(wrap(odom[2]-origin[2]))<.20 or away<D or gain<D
                or (self.last_pose[:2]-door.mid)@door.out<=TAIL_CLEAR_M+REVERSE_PROBE):
            if braking:
                self.exit_drift_used=True
                self.exit_drift_pending=None
                diag["exit_drift85"]=dict(status="CANCELLED",forward_m=round(along,4),
                                          away_m=round(float(away),4))
            return False
        # The stop may outlast the live turn acknowledgement. Remember the
        # displacement even when the rear sweep later rejects the correction.
        self.route80.local.remember_pivot(odom,along)
        diag["exit_drift85"]=dict(status="BRAKE",forward_m=round(along,4),away_m=round(float(away),4))
        if not braking:
            self.exit_drift_pending=origin,now
            self.route80.reset_leg()
            return True
        if np.linalg.norm(g.twist)>.04:
            return True
        self.exit_drift_pending=None
        self.exit_drift_used=True
        # The standard retreat controller still requires the current rear
        # strip, verified floor, whole-body sweep and its own braking reserve.
        scene.departure85="BACKUP"
        scene.reverse_limit85=round(length,4)
        scene.reverse_goal85=point.destination.copy()
        scene.short_probe85=True
        diag["exit_drift85"].update(status="CHECK",limit_m=scene.reverse_limit85)
        return False

    def replan_limited_reverse(self,r,scene,pose,diag):
        """Consume one stopped leg, keeping the destination and any verified portal."""
        limit=r.get("reverse_limit63")
        if not limit or limit["task"]!=r["task"]:
            return False
        scene.reverse_hold63=True
        diag["reverse_limit85"]=limit
        if limit["after"] is None or r["seq"]<=limit["after"]:
            self.allowed=None
            self.hold(diag,"BACKUP_SETTLE")
            return True
        now=r["t_s"]
        if self.reverse_limits and self.reverse_limits[-1]["leg"]==limit["leg"]:
            # The supervisor clears the latch on acknowledged non-reverse
            # motion. Bound a stationary failure even if no detour can be offered.
            if now-self.reverse_limits[-1]["t_s"]>=30.:
                self.allowed=None
                self.invalidate()
                self.outcome="RETREAT_BLOCKED"
                self.hold(diag,self.outcome)
                return True
            return False
        self.reverse_limits.append(dict(limit,t_s=now,pose=list(pose)))
        self.point_visit.remember_retreat(self.route,pose,scene=scene,now=now,leg=limit["leg"])
        self.invalidate()
        self.turn_recovery.retreat=None
        self.allowed=None
        self.hold(diag,"STATION_REPLAN")
        print(f"倒车段 {limit['leg']} 已达执行上限，净后退 {limit['back_m']:.2f} 米，已停稳，从当前位姿重新规划。",flush=True)
        return True

    def inspect57(self,r,g,s):
        diag=r["seek57"]=dict(phase="LOCATING",state=r["state"])
        if self.operation in ("survey","track"):
            return self.hold(diag,self.phase)
        now=r["t_s"]
        if self.started is None:
            self.started=now
        if self.outcome:
            return None
        timeout=90 if self.operation=="teach-turn" else 30
        if self.recovery is not None:
            if now-self.recovery["started_s"]>=timeout:
                self.recovery["status"]="EXPIRED"
                if self.cart_fix is not None:
                    self.cart_fix.reset_burst()
                    self.cart_fix.expired=True
                self.outcome="LOCALIZATION_LOST"
                diag["recovery85"]=self.recovery.copy()
                return self.hold(diag,self.outcome)
            diag["recovery85"]=self.recovery.copy()
            self.hold(diag,"RELOCALIZING")
        elif now-self.started>=timeout and (self.operation=="teach-turn" or self.last_pose is None):
            self.outcome="LOCALIZATION_LOST"
            return None
        point=self.point_visit
        underway=point is not None and point.origin is not None
        if self.request_fix:
            self.request_fix=False
            if underway and g and g.diag.get("registered") and self.recovery is None:
                return self.begin_recovery(r,g,diag,"TASK_RELOCALIZE")
        if underway and g and g.diag.get("registered"):
            cause=self.advance_odometry(r,g,diag)
            if cause:
                return self.begin_recovery(r,g,diag,cause)
            if r.get("station_query99")=="LATE":
                # Preserve the fixed destination and global path, never the local
                # command, obstacle layer or a partially captured photo set.
                self.allowed=None
                if getattr(self.route,"departure",None) is not None:
                    # A restarted local step must not extend the old endpoint.
                    self.invalidate()
                else:
                    self.route80.reset_leg()
                    self.turn_recovery.active=None
                self.settled=0
                self.samples.clear()
                if self.meeting:
                    self.meeting.approach.clear()
                point.pose_only+=1
                return self.hold(diag,"PROCESS_STALE")
        late_query=(r.get("station_query99")=="LATE" and self.cart_fix is not None
                    and (not self.cart_fix.fixes or self.cart_fix.review is not None))
        if not (g and s is not None and (self.pair[1] is not None or late_query) and r["state"]=="LOST" and r.get("target_id") is None
                and g.diag.get("registered") and 0<=r.get("gap_ms",999)<=50):
            if self.multi:self.multi.interrupt()
            if self.cart_fix:self.cart_fix.reset_burst()
            self.invalidate()
            self.settled=self.ready=0
            self.teach_still=0
            self.samples.clear()
            return None
        epoch=g.diag["map47"]["epoch"]
        # The first rolling-map frame carries START. Before the first fix there
        # is no accepted transform to lose. Discard the burst and start afresh.
        if (self.cart_fix is not None and not self.cart_fix.fixes and
                (g.diag["map47"].get("reset") or self.epoch not in (None,epoch))):
            self.cart_fix.reset_burst()
            self.cart_fix.epoch=self.cart_fix.last_stamp=None
            self.epoch=epoch
            return self.hold(diag,"WAIT_STILL")
        if self.epoch is not None and (epoch!=self.epoch or g.diag["map47"].get("reset")):
            if self.operation=="visit" and self.first_fix is not None:
                return self.begin_recovery(r,g,diag,"MAP_RESET")
            if self.resume_turn(g,epoch,diag):
                return None
            self.outcome="MAP_RESET"
            return None
        self.epoch=epoch
        joint=None
        if self.operation=="teach-turn":
            stable=self.manual_turn(g,diag)
            if self.multi and not self.outcome:
                if self.teach_still:
                    joint=self.multi.update(g,self.teach_origin,self.pool,diag)
                else:
                    self.multi.interrupt()
            if not stable:return None
            self.hold(diag,"LOCATING")
        pose=self.last_pose if underway else valid_pose(r,self.revision)
        # The exterior camera is used only on arrival. For departures
        # entry_plan contains a single goal beyond the doorway. Neither
        # operation can open the portal without fresh measurements.
        room=self.meeting
        exterior_goal=(room.entry_plan[0].tolist() if room and room.entry_plan is not None
                       else self.goal_pose)
        if self.recovery is not None:
            # A still-valid cached planar fix can predate the break by 1.5 s.
            verified=(r.get("place57") or {}).get("pose85",{}).get("verified_ns")
            if not verified or verified<=self.recovery["after_ns"]:
                pose=None
            if self.cart_fix is None and (not self.wait_still(g,diag,"RELOCALIZING") or pose is None):
                return None
        if self.cart_fix is not None:
            stamp=g.diag.get("scan_ns")
            if (self.operation!="visit" or self.label not in POINT_GOALS or not stamp
                    or stamp!=r["stamp_ns"] or stamp!=self.pair[3] or g.diag["map47"].get("reset")):
                if point is not None and self.first_fix is not None:
                    return self.begin_recovery(r,g,diag,"ODOMETRY_GAP")
                self.invalidate()
                self.outcome="LOCALIZATION_LOST"
                return None
            if not underway:
                odom=np.asarray(g.diag["odom30"],float)
                peer_stamp=(r.get("place57") or {}).get("pose85",{}).get("verified_ns")
                pose=self.cart_fix.update(stamp,epoch,odom,g.twist,None if late_query else self.pair[1],pose,
                                          jpeg=self.pair[0],excluded=self.excluded,peer_stamp=peer_stamp)
                if point is not None and pose is not None:
                    from as2_agent.inspection.semantic85 import in_room
                    point.inside=bool(len(point.room) and self.cart_fix.reference is not None
                                      and in_room(self.cart_fix.reference[4],pose))
                    if (self.recovery and self.recovery.get("must_be_inside") and not point.inside):
                        # A stationary re-fix cannot establish that the door was crossed.
                        return self.stop_exit(diag,"EXIT_UNVERIFIED")
                    if point.inside:
                        if self.exit_template is None or self.label=="MEETING-C":
                            self.record_pose(pose,now)
                            return self.stop_exit(diag,"EXIT_UNVERIFIED")
                        try:
                            room=self.meeting=MeetingExit(self.exit_template,self.exit_choice)
                        except ValueError:
                            self.record_pose(pose,now)
                            return self.stop_exit(diag,"EXIT_UNVERIFIED")
                        self.door_view=room.door
                        exterior_goal=room.entry_plan[0].tolist()
                        self.exit_choice=room.selected
                        self.exit_log=dict(status="APPROACH",start=list(pose),goal=room.selected,
                                           target=exterior_goal)
                        print("已定位在会议室内，按实时净空选择出门路线，停稳复核后穿门。",flush=True)
                    point.bind(pose,odom,epoch,stamp,exterior_goal,state_t=g.diag.get("state_t"))
                    if room and not room.exiting and not room.index and room.entry_plan is not None:
                        room.sill_start=bool(self.door_view and sill_view(self.door_view,pose))
                        room.sill_since=now if room.sill_start else None
                    if self.first_fix is None:
                        if self.previous_floor85:
                            self.previous_floor85=dict(self.previous_floor85,start_odom=odom.tolist())
                        print("已锁定巡检起点。途中用里程计推算位置，后台用雷达校正，实时避障。",flush=True)
            diag["cart99"]=self.cart_fix.reason
            if self.cart_fix.last_check:
                diag["icp99"]=self.cart_fix.last_check.copy()
            if self.cart_fix.history:
                diag["vision99"]=self.cart_fix.history[-1]["status"]
            if pose is None:
                self.hold(diag,self.cart_fix.reason)
                if (self.cart_fix.reason=="LOCALIZATION_LOST" and point is not None
                        and self.first_fix is not None and not self.cart_fix.expired):
                    return self.begin_recovery(r,g,diag,"ODOMETRY_GAP")
                if self.cart_fix.reason in ("POSE_CONFLICT","LOCALIZATION_LOST"):
                    self.outcome=self.cart_fix.reason
                    if self.recovery is not None:
                        self.recovery["status"]="EXPIRED" if self.cart_fix.expired else self.outcome
                        diag["recovery85"]=self.recovery.copy()
                elif self.cart_fix.review is not None or self.cart_fix.reason=="HOLD_FIX":
                    self.invalidate()
                    self.settled=0
                    if self.cart_fix.review is not None:
                        self.ready=0
                    self.samples.clear()
                    return None
            elif self.first_fix is None:
                metres=math.dist(pose[:2],exterior_goal[:2])
                target="固定返回点" if self.label=="HOME" else ZONE_NAMES[self.label[:-2]]+"拍照点"
                if room and room.exiting:
                    target="门外目标"
                print(f"已定位，距{target}直线约 {metres:.2f} 米。",flush=True)
        if (pose is None and self.operation in ("teach","teach-turn","locate") and
                self.station_fix and self.station_fix[0]==g.diag.get("scan_ns")):
            _,pose,diag["station_matches85"]=self.station_fix
        if self.multi and self.multi.turned:
            if joint is not None and pose is not None and (
                    math.dist(joint[:2],pose[:2])>.15 or abs(wrap(joint[2]-pose[2]))>.13):
                self.outcome="POSE_CONFLICT"
                return None
            pose=joint
        if pose is None:
            if self.multi and self.teach_still>=25 and self.multi.info["reason"]=="NEED_VIEW":
                self.multi.hint(g.diag["scan_ns"])
            self.invalidate()
            self.settled=self.ready=0
            self.samples.clear()
            if self.operation=="visit" and not self.outcome and self.last_pose is not None:
                return self.begin_recovery(r,g,diag,"LOCALIZATION_LOST")
            elif self.operation!="visit":
                self.last_pose=None
            return None
        if not underway and not self.record_pose(pose,now):
            if self.operation=="visit":
                return self.begin_recovery(r,g,diag,"POSE_JUMP")
            self.outcome="POSE_JUMP"
            return None
        if self.recovery is not None:
            self.recovery.update(status="RESTORED",restored_seq=r["seq"],
                                 duration_s=round(now-self.recovery["started_s"],3))
            diag["recovery85"]=self.recovery.copy()
            self.recovery=None
        pose=self.last_pose
        door=self.door_view
        if underway and point.registration.relocate:
            return self.begin_recovery(r,g,diag,point.registration.relocate)
        if (underway and not (room and room.exiting and (room.index or room.anchor))
                and self.cart_fix.index is not None
                and self.cart_fix.reference is not None and not self.samples
                and np.isfinite(g.twist).all() and np.linalg.norm(g.twist[:2])<=self.route80.local.vmax+.05):
            reference=self.route if self.route is not None else self.turn_recovery
            planes=((g.diag.get("evidence19") or {}).get("geometry42") or {}).get("planes") or ()
            fit=point.registration.update(self.review_pool,self.cart_fix,reference,s,np.asarray(pose),
                                          stamp,self.pair[1],diag,jpeg=self.pair[0],planes=planes,
                                          guard=self.review_guard(g.twist[2]))
            if point.registration.relocate:
                return self.begin_recovery(r,g,diag,point.registration.relocate)
            if fit is not None:
                from as2_agent.inspection.semantic85 import in_room
                check=diag["alignment85"]
                scene=check.get("scene",{}).get("reason")=="MATCH"
                if (in_room(self.cart_fix.reference[4],fit)!=point.inside or self.cart_fix.start_issue(fit)
                        or (self.cart_fix.reference[2] is not None and not self.cart_fix.clear_pose(fit))):
                    check["status"]="INVALID_FOOTPRINT"
                    fit=None
                elif check.get("wide"):
                    method="SCENE_3D" if scene else "OUTLINE_3D"
                    self.corrections.append(dict(seq=r["seq"],method=method,**check))
                    self.last_pose=fit.tolist()
                    point.bind(fit,g.diag["odom30"],epoch,stamp,exterior_goal,state_t=g.diag.get("state_t"))
                    self.set_destination(exterior_goal)
                    if door:
                        self.reset_door_view()
                    print("沿途雷达校正",check.get("votes",2),"帧确认，重新规划。",
                          round(math.dist(pose[:2],fit[:2]),3),"米",flush=True)
                    return self.hold(diag,"STATION_REPLAN")
            if fit is not None and self.record_pose(fit,now):
                self.corrections.append(dict(seq=r["seq"],method="SCENE_3D" if scene else "SCAN_3D",**check))
                pose=self.last_pose
                if self.future is not None:
                    self.invalidate()
                point.bind(fit,g.diag["odom30"],epoch,stamp,exterior_goal,state_t=g.diag.get("state_t"))
                self.exit_drift_pending=None
                if door:
                    self.reset_door_view()
                    room=self.meeting
                    door=self.door_view
                self.route80.reset_leg()
                print("沿途雷达校正",diag["alignment85"]["delta_m"],"米，朝向变化",
                      diag["alignment85"]["delta_deg"],"度。",flush=True)
        elif point is not None:
            point.registration.reset()
        self.ready+=1
        if self.ready<5:
            return None
        if self.starts is not None:
            if not any(math.dist(pose[:2],ref[:2])<=.15 and abs(wrap(pose[2]-ref[2]))<=math.radians(5)
                       for ref in self.starts):
                self.outcome="OUTSIDE_PILOT"
                return None
            self.starts=None
        if self.operation in ("teach","teach-turn","locate"):
            return self.capture(r,g,pose,diag)
        if self.operation!="visit" or self.goal_pose is None:
            self.outcome="NO_STATION"
            return None
        if point is not None and self.replan_limited_reverse(r,s,pose,diag):
            return None
        goal=exterior_goal
        translating=point is not None and self.turn_recovery.active is not None
        exiting=bool(room and room.exiting)
        if exiting:
            diag.update(exit85=room.station,exit_goal85=room.selected)
            from as2_agent.inspection.semantic85 import in_room
            depth=float((pose[:2]-door.mid)@door.out)
            if not room.index and not in_room(room.data,pose):
                return self.stop_exit(diag,"EXIT_UNVERIFIED")
            if not self.exit_prompted and not room.index:
                stall=getattr(self.advice,"stall",None)
                if (stall and len(room.goals)>1 and not room.anchor
                        and not point.registration.ambiguous and not point.registration.relocate):
                    choice=stall.update(now,"EXIT_GOAL",g.twist,point.epoch,pose,diag,outside=False,
                                        odom=g.diag["odom30"],
                                        exit_plan=lambda:self.exit_context(pose,s))
                    if stall.pending:
                        return self.hold(diag,"EXIT_GOAL")
                    self.exit_prompted=True
                    self.select_exit_goal(choice)
                    return self.hold(diag,"STATION_REPLAN")
                self.exit_prompted=True
            if room.index:
                if not 0<stamp-room.last_clear_ns<=500_000_000:
                    return self.stop_exit(diag,"EXIT_UNVERIFIED")
                room.last_clear_ns=stamp
            if room.index and depth<=-.50 and not in_room(room.data,pose):
                if not self.wait_still(g,diag,"EXIT_SETTLE"):
                    return None
                self.exit_log.update(status="CLEARED",end=list(pose),door=room.result())
                point.inside=False
                point.portal=None
                self.meeting=self.door_view=None
                self.set_destination(self.goal_pose)
                print("已出门，恢复原目标导航。",flush=True)
                return self.hold(diag,"STATION_REPLAN")
        if room and room.index:
            diag["room85"]=room.station
            obstructed=room.obstructed(door,s,pose,diag,g.diag)
            if (exiting and depth>=.45 and stamp-room.saved[-1][-1]>1_500_000_000
                    and np.linalg.norm(g.twist)<.04):
                return self.stop_exit(diag,"EXIT_UNVERIFIED")
            if exiting and (obstructed or point.portal is None):
                return self.stop_exit(diag,"EXIT_BLOCKED")
            if exiting and "curvature" in room.forward:
                return self.exit_arc_step(r,g,pose,diag,s)[1]
            if (not exiting and room.index==1 and (exterior_view(door,pose) or
                                   ((room.rolling_entry or room.realign) and (pose[:2]-door.mid)@door.out>=.55))
                    and (obstructed or (stamp-room.saved[-1][-1]>1_500_000_000
                                         and np.linalg.norm(g.twist)<.04))):
                # Still outside. Revoke stale or obstructed proof and
                # replan from the measured pose with the room sealed.
                anchor=room.anchor
                room.reset()
                room.anchor=anchor
                point.portal=None
                self.set_destination(door.target)
                return self.hold(diag,"DOORWAY_BLOCKED" if obstructed else "STATION_REPLAN")
            if obstructed:
                self.invalidate()
                self.settled=0
                self.samples.clear()
                return self.hold(diag,"DOORWAY_BLOCKED")
            goal=room.forward["end"] if exiting else room.stations[room.station]
            door=None
        if door is not None:
            # Observe only the measured scene, before the synthetic closed
            # room or the projected atlas can supply either jamb.
            # Entering the old photo radius often precedes the first view of
            # both jambs. Keep observing while turning, up to a verified lock.
            if ((self.entry_m is None or (room and not room.anchor and not self.samples))
                    and not (room and room.withdrawing)
                    and not point.registration.ambiguous
                    and not translating and self.route80.local.back is None
                    and self.route80.side.anchor is None and getattr(self.route,"departure",None) is None
                    and door.observe(s,pose,stamp,g.diag if room else None)):
                corrected=(room.anchor_pose(door,s,pose,self.turn_recovery.fixed) if room else None)
                if corrected is not None:
                    # The measured discontinuity is a map-frame correction.
                    # Rebind the same odometry sample, never move the map.
                    diag["door_alignment85"]=room.anchor
                    if room.anchor.get("method")!="ATLAS":
                        self.corrections.append(dict(seq=r["seq"],**room.anchor))
                    self.last_pose=corrected.tolist()
                    print("已核对门口周围固定结构，选择通行路线。",flush=True)
                    if not (np.array_equal(pose,corrected) and np.array_equal(point.goal_xy,door.target[:2])):
                        point.bind(corrected,g.diag["odom30"],epoch,stamp,door.target,state_t=g.diag.get("state_t"))
                        self.set_destination(door.target)
                        return self.hold(diag,"STATION_REPLAN")
                elif room:
                    # An unverified photo bearing must not freeze the jambs
                    # for the rest of an entry attempt. Retain the rolling
                    # measurements so the next fresh scan can improve them.
                    diag["door_alignment85"]=dict(accepted=False,measurement=door.lock)
                    door.lock=None
                    door.target=door.goal.copy()
                elif np.array_equal(door.target[:2],point.goal_xy):
                    print("已确认会议室门口，保留提前设置的观察点，按门洞中心取景。",flush=True)
                elif self.cart_fix.clear_pose(door.target):
                    self.invalidate()
                    point.goal_xy=door.target[:2].copy()
                    point.destination=point.to_odom(point.goal_xy)
                    print("已确认会议室门口，本次观察点沿墙调整",
                          round(math.dist(self.goal_pose[:2],point.goal_xy),2),"米。",flush=True)
                else:
                    door.lock=None
            if door.lock:
                goal=door.target
                diag["door85"]=dict(door.lock,goal=goal.tolist())
        if room and not room.index and room.entry_plan is not None:
            diag["entry85"]=room.measure(door,s,pose)
            if (exiting and not room.realign and not room.retries and not room.adjustments
                    and (room.arc_review is not None or (.55<=depth<=APPROACH_FAR_M
                         and (not self.samples or self.settle_phase=="EXIT_ARC_REVIEW")))):
                handled,action=self.exit_arc_step(r,g,pose,diag,s)
                if handled:
                    return action
                if room.arc_review is not None:
                    room.arc_review=None
                    self.samples.clear()
                    room.scans.clear()
                    self.settled=0
                    return self.hold(diag,"STATION_REPLAN")
            if room.rechecking:
                # No new steering request while waiting for a clean, stopped burst.
                if not (door.lock and approach_view(door,pose) and (room.anchor or {}).get("accepted")):
                    self.outcome="DOOR_UNVERIFIED"
                    return self.hold(diag,self.outcome)
                return self.capture(r,g,pose,diag,s)
            # The sealed exterior A* boundary may intersect a body already
            # straddling the sill. Collect the usual evidence before routing.
            if room.sill_start and not room.withdrawing:
                if not sill_view(door,pose):
                    room.sill_start=False
                    self.samples.clear()
                    self.settled=0
                elif not (door.lock and (room.anchor or {}).get("accepted")):
                    if now-room.sill_since<SILL_OBSERVE_S:
                        return self.hold(diag,"WAIT_DOOR_ANCHOR")
                    if (self.turn_recovery.fixed is None or not room.can_withdraw(door,pose)
                            or point.portal is not None or point.registration.ambiguous):
                        self.outcome="DOOR_UNVERIFIED"
                        return self.hold(diag,self.outcome)
                    room.withdrawing=True
                    self.invalidate()
                    print("起点位于门槛，门框证据不足，复核向门外退让的空间。",flush=True)
            indoor=None if exiting or room.sill_start else self.crossing_in_motion(r,g,pose,diag,s)
            if indoor is not None:
                goal=indoor
                door=None
            else:
                pending=(room.entry_plan[:,:2]-pose[:2])@rot(pose[2])
                r["nav50"]["pending_entry85"]=pending.round(3).tolist()
        distance,angle=station_error(pose,goal)
        exterior=bool(room and not room.index and room.anchor and door and door.lock)
        if door and door.lock and not exterior:
            angle=wrap(door.heading(pose)-pose[2])
        heading_limit=station_heading(self.label)
        if exterior:
            if (not translating and approach_area(door,pose)
                    and self.phase in ("ROUTE_WAIT_COLLISION","ROUTE_FINAL_SWEEP","ROUTE_BLOCKED")):
                # Already close enough to reassess. Do not chase the last
                # centimetres to a blocked exterior reference point.
                room.realign=True
            heading_limit=EXTERIOR_VIEW_RAD
            if room.realign:
                aim=room.centre_heading(door,pose) if room.aim_yaw is None else room.aim_yaw
                angle=wrap(aim-pose[2])
                # A new swept ray through a narrow gap can still collide
                # two degrees short. Keep the wider tolerance for centring.
                heading_limit=math.radians(1. if room.aim_yaw is not None else 2.)
                diag["door85"]["retry_yaw"]=aim
            diag["door85"]["view_limit_deg"]=math.degrees(heading_limit)
            diag["door85"]["normal_deg"]=round(math.degrees(math.atan2(*(-door.out)[::-1])),2)
        diag.update(station85=self.label,distance85=distance,heading85=angle)
        # After entry, steer to the saved camera heading, not the bearing
        # of a nearby waypoint that can move behind us during the turn.
        at_station=distance<=arrival_radius(self.label,self.entry_m,atlas=point is not None)
        indoor_view=bool(room and room.index and not exiting)
        indoor_ready=bool(indoor_view and point is not None and point.portal is not None
                          and room.indoor_margin(self.door_view,pose)>0)
        if indoor_ready and distance<=HOME_ADJUST_RADIUS_M:
            room.exit_aligned=True
        ordinary=point is not None and not room and not door and (
            self.label=="HOME" or self.label in EQUIPMENT_STATIONS)
        withdrawing=bool(room and room.withdrawing)
        if withdrawing:
            # Passing into the photo radius cannot reset the active retreat
            # anchor. Reassess arrival on a fresh scan after the leg ends.
            at_station=False
        elif exiting:
            # HOME's arrival radius cannot complete a leg at the door.
            # A verification window, never a waypoint. Keep advancing if the
            # frame is still too far away for a lock.
            at_station=not room.index and approach_area(door,pose) and (
                        exterior or depth<=.87)
            if not room.index and not exterior:
                heading_limit=EXTERIOR_VIEW_RAD
        elif indoor_view:
            at_station=at_station and indoor_ready
        elif room and room.anchor:
            at_station=room.sill_start or (approach_area(door,pose) if room.realign else exterior_view(door,pose))
        if (at_station and not exiting and door and door.lock and self.entry_m is None
                and not (room and room.anchor and abs(angle)<=heading_limit)
                and self.phase not in ("ROUTE_FINAL_SWEEP","ROUTE_GOAL_HOLD","ROUTE_BLOCKED")
                and distance>.10 and (goal[:2]-pose[:2])@rot(pose[2])[:,0]>.06):
            # At the near edge of the photo area the tail may still sweep
            # a jamb. Keep approaching the corrected centre under the normal
            # planner until the complete pivot fits, or recovery is required.
            preview=project_fixed(point.planning_scene(s,np.asarray(g.diag["odom30"])),
                                  pose,self.turn_recovery.fixed)
            if assess(preview,yaw_path(preview,angle))!="CLEAR":
                at_station=False
                diag["door85"]["phase"]="APPROACH_CENTRE"
        home_steps=None
        if self.label in ("CART-C","HOME") or point is not None:
            entry_key={"HOME":"home_entry_m","CART-C":"cart_entry_m"}.get(self.label,"station_entry_m")
            if at_station and self.entry_m is None and not translating:
                self.entry_m=distance
                if ordinary:
                    point.approach.finish()
                if point is not None and not self.turn_recovery.replan_outside:
                    self.turn_recovery.reset()
            diag[entry_key]=self.entry_m
            # Before first entry, a goal alongside or behind the camera can be
            # reached by one measured step without pointing the nose away from the seats.
            can_adjust=(not at_station and not translating and (ordinary or indoor_ready)
                        and distance<=HOME_ADJUST_RADIUS_M and not self.turn_recovery.replan_outside
                        and not point.registration.relocate)
            if can_adjust:
                stopped=np.asarray(g.diag["odom30"])
                local=(point.destination-stopped[:2])@rot(stopped[2])
                entered=self.entry_m is not None
                if entered or (indoor_ready and local[0]<=abs(local[1]) and not self.home_retried
                               and self.route80.local.back is None and self.route80.side.anchor is None):
                    radius=arrival_radius(self.label,self.entry_m,atlas=True)
                    home_steps=self.turn_recovery.home_steps(stopped,point.destination,radius=radius,
                                                            forward=indoor_ready and entered) or None
            if not at_station and (self.entry_m is not None or home_steps) and not translating:
                phase="STATION_ADJUST" if self.entry_m is None else "STATION_DRIFT"
                if not self.wait_still(g,diag,phase):
                    return None
                if can_adjust:
                    # Keep the same odometry goal. Under ambiguous registration
                    # floor_fix85 forbids using atlas ground for a reverse.
                    detail=diag["home_adjust85"]=dict(choices=home_steps or [],held=bool(point.registration.ambiguous),
                        retried=self.home_retried,turn_away=bool(local[0]<0 and abs(angle)<=math.pi/2))
                    if not point.registration.ambiguous:
                        self.turn_recovery.recheck_adjustment(stopped,angle,detail)
                    if not home_steps and not self.retry_arrival(diag):
                        return None
                else:
                    self.entry_m=diag[entry_key]=None
        # Keep the 15 degree capture tolerance. A turn already in progress
        # should finish nearer the normal if the rest of its arc is clear.
        finishing=(exterior and not exiting and not room.realign and self.phase=="STATION_FACE"
                   and math.radians(5.)<abs(angle)<=heading_limit)
        adjust=room.adjustments if exterior and at_station else None
        if at_station and not translating and not adjust and not finishing:
            # Once a blocked pivot has triggered a stopped burst, do not
            # alternate between braking and turning as scan edges fluctuate.
            if (self.blocked_photo and self.phase=="STATION_SETTLE"
                    and blocked_view(self.label,angle)):
                return self.capture(r,g,pose,diag,s)
            if abs(angle)<=heading_limit:
                return self.capture(r,g,pose,diag,s)
        self.blocked_photo=False
        self.settled=0
        self.samples.clear()
        odom=np.asarray(g.diag["odom30"],float)
        measured=s
        if point is not None:
            # A historical wall can be merged only if its atlas layer will
            # also be present for the swept turn or the ordinary route.
            overlay_ready = (self.turn_recovery.fixed is not None if at_station or translating or withdrawing or home_steps else
                             not self.bypass and getattr(self.route,"fixed",None) is not None
                             and self.route.departure is None)
            if self.wall_map is not None and overlay_ready:
                s=self.wall_map.reconcile(s,pose,diag)
            if withdrawing:
                # Only this outward translation can overlap the virtual seal.
                # Preserve every measured square and both jambs. Never open
                # the execution portal or use this copy for other actions.
                if (point.portal is not None or point.registration.ambiguous or s.reverse_hold63
                        or (self.wall_map is not None and not self.floor_fix85(r,g))
                        or not (approach_view(door,pose) or sill_view(door,pose))):
                    self.invalidate()
                    self.outcome="DOOR_UNVERIFIED"
                    return self.hold(diag,self.outcome)
                retreat=copy(point)
                retreat.set_portal(room.data["zones"]["MEETING"]["door"])
                s=retreat.planning_scene(s,odom)
            else:
                s=point.planning_scene(s,odom)
        scene=self.motion_scene=self.obstacles.bind(r,g,s)
        if scene is None:
            if point is not None and self.turn_recovery.active:
                self.invalidate()
            return self.hold(diag,"LIDAR_UNAVAILABLE")
        # A reverse can be requested on any leg, including after the route
        # has been discarded for the arrival turn. Query only on demand.
        if self.floor_fix85(r,g):
            from functools import partial
            from as2_agent.following.trail58 import atlas_rear, atlas_side
            atlas=self.route if getattr(self.route,"fine_grid",None) is not None else self.rear_atlas85
            if atlas is not None:
                binding=(measured,atlas,pose.copy(),odom.copy(),r["stamp_ns"],self.revision,self.previous_floor85)
                scene.rear_floor85=partial(atlas_rear,*binding,epoch=epoch,adaptive=True)
                if self.previous_floor85:
                    scene.side_floor85=partial(atlas_side,*binding,epoch=epoch)
        if withdrawing:
            return self.withdraw_sill(r,g,s,scene,pose,odom,diag)
        if at_station or translating or home_steps:
            if indoor_view and not (indoor_ready and room.recovery_space(self.door_view,pose,scene)):
                self.invalidate()
                return self.hold(diag,"TURN_BLOCKED")
            bound=scene
            if not translating:
                self.invalidate()
                if point is not None and self.turn_recovery.fixed is not None:
                    # The first turn and all post-recovery turns use both maps.
                    scene=self.motion_scene=project_fixed(bound,pose,self.turn_recovery.fixed)
            if point is not None and not translating and not adjust and not home_steps:
                from as2_agent.navigation.nav50 import station_turn
                angle=station_turn(scene,angle,diag,g.twist[2])
            arc=yaw_path(scene,angle)
            if translating or adjust or home_steps or assess(scene,arc)!="CLEAR":
                if finishing and not translating:
                    return self.capture(r,g,pose,diag,measured)
                if point is None:
                    return self.hold(diag,"TURN_BLOCKED")
                action=self.turn_recovery.step(self.route80,r,g,s,bound,pose,odom,diag,point,
                                               self.obstacles,arrival_radius("MEETING-C" if exiting else self.label,
                                                                             self.entry_m,atlas=True),
                                               allow_exit=exiting or (self.label!="HOME" and not indoor_view),
                                               aim=point.to_odom(door.centre) if door and door.lock
                                               and not adjust and (not exterior or room.realign) else None,
                                               entry_modes=adjust,
                                               resume_seq=room.resume_seq if adjust else None,
                                               home_steps=home_steps,
                                               entry_distances=room.side_distances if adjust else None)
                # A brake or a temporary interruption is not an exhausted
                # recovery. Do not end the approach while a step is available.
                detail=diag.get("turn_recovery85",{})
                if home_steps and not action and not self.turn_recovery.active and not detail.get("waiting"):
                    # The short move could not be verified. Permit one route
                    # retry, never an unbounded cycle of turning back to centre.
                    if self.retry_arrival(diag):
                        self.hold(diag,"STATION_REPLAN")
                    return None
                if (at_station and not translating and not adjust and not action
                        and self.turn_recovery.active is None and not detail.get("waiting")
                        and diag.get("phase")=="TURN_BLOCKED"
                        and {"LEFT","RIGHT","BACKUP"}<=detail.get("checks",{}).keys()
                        and not exiting and blocked_view(self.label,angle)):
                    self.blocked_photo=True
                    return self.capture(r,g,pose,diag,measured)
                if adjust:
                    mode=detail.get("direction")
                    diag["entry_adjust85"]=list(adjust)
                    if mode in adjust and (mode=="BACKUP" or detail.get("side63",{}).get("result")=="REACHED"):
                        room.aim_yaw=adjust[mode]
                    if not self.turn_recovery.active and not detail.get("waiting"):
                        # Reobserve the achieved pose even when side/rear
                        # support was revoked or no candidate could start.
                        room.retries[-1]["adjustment"]=detail.copy()
                        room.adjustments={}
                        room.side_distances={}
                        diag["phase"]="STATION_REPLAN"
                self.phase=diag["phase"]
                if action:
                    self.allowed=action[0]
                    self.motion_scene=self.route80.scene
                    if action[0]=="BACKUP":
                        point.begin_retreat(s,pose,r["nav50"].get("leg_seq"))
                elif r["nav50"].get("completed_leg67") is not None:
                    point.remember_retreat(None,pose,scene=s,now=now,leg=r["nav50"]["completed_leg67"])
                return action
            return self.station_pivot(r,diag,angle,arc)
        if not self.bypass:
            if self.route_retry is not None:
                return route_recovery85.step(self,r,g,s,scene,pose,odom,diag)
            if self.route is None:
                self.hold(diag,"STATION_PLAN")
                if self.future is None:
                    options={}
                    if point is not None and point.failed_approaches:
                        options["avoid"]=tuple(point.failed_approaches)
                    if point is not None and point.failed_departures:
                        options["excluded"]=tuple(sorted(point.failed_departures))
                    if room and room.index:
                        self.future=self.pool.submit(room.route,pose,goal,self.turn_recovery.fixed)
                    elif exiting:
                        self.future=self.pool.submit(room.plan_approach,self.planner,pose,goal,
                                                     self.turn_recovery.fixed,**options)
                    elif room and room.entry_plan is not None:
                        self.future=self.pool.submit(room.plan_approach,self.planner,pose,goal,**options)
                    else:
                        self.future=self.pool.submit(self.planner,pose,goal,**options)
                    return None
                if not self.future.done():
                    return None
                try:
                    self.route=self.future.result()
                except (ValueError,OSError) as error:
                    if (isinstance(error,ValueError) and exiting and not room.index
                            and point.portal is None and not point.registration.ambiguous):
                        # A corrected pose can invalidate the chosen tangent.
                        # Exclude it before asking again, and bound retries by
                        # the finite set of distinct mapped outdoor goals.
                        self.exit_unroutable.add(room.selected)
                        choices=self.exit_context(pose,measured)["candidates"]
                        if choices:
                            self.exit_prompted=len(choices)==1
                            self.select_exit_goal(next(iter(choices)))
                            diag["exit_rejected85"]=sorted(self.exit_unroutable)
                            return self.hold(diag,"STATION_REPLAN")
                    if (isinstance(error,NoRoute) and point is not None and self.floor_fix85(r,g)
                            and route_recovery85.start(self,pose,goal,odom,scene,now,
                                dict(avoid=tuple(point.failed_approaches),excluded=tuple(point.failed_departures)))):
                        return self.hold(diag,"ROUTE_NO_ROUTE")
                    self.outcome="START_BLOCKED" if isinstance(error,StartBlocked) else "NO_ROUTE"
                    return self.hold(diag,self.outcome)
                finally:
                    self.future=None
            if point is not None:
                departure=getattr(self.route,"departure",None)
                if departure is not None and not departure.aligned(pose):
                    self.invalidate()
                    return self.hold(diag,"STATION_REPLAN")
                via=(room.run_in(door,pose) if room and not room.index and room.entry_plan is not None else None)
                guide_started = time.perf_counter()
                station_yaw=None
                if (ordinary and departure is None and self.route80.local.back is None
                        and self.route80.side.anchor is None and self.route80.rescan.anchor is None
                        and self.route80.local.passage.narrow is None and self.route80.local.passage.world is None
                        and (self.advice is None or self.advice.active is None)):
                    station_yaw=goal[2]
                guided = point.guide(self.route,np.asarray(pose),odom,scene=scene,now=now,via=via,
                                     station_yaw=station_yaw)
                diag["guide_ms85"] = round(1000 * (time.perf_counter()-guide_started), 3)
                if not guided:
                    if self.floor_fix85(r,g) and route_recovery85.start(self,pose,goal,odom,scene,now,{}):
                        return self.hold(diag,"ROUTE_NO_ROUTE")
                    self.outcome="NO_ROUTE"
                    return None
                if (point.registration.misses>=5 and point.portal is None and len(point.room)>=3
                        and not point.registration.ambiguous and not point.registration.guard
                        and departure is None):
                    from as2_agent.inspection.route_evidence85 import false_corridor
                    cells=(g.diag.get("evidence19") or {}).get("confirmed") or ()
                    if false_corridor(point.room,pose,point.remaining,np.asarray(cells)*CELL):
                        return self.begin_recovery(r,g,diag,"WALL_DISAGREEMENT")
                if hasattr(self.route,"local_scene"):
                    scene=self.route.local_scene(scene,pose)
                # A mapped wall or a closed-room polygon may veto a crossing.
                # Only the measured scene can identify a narrow opening.
                scene.openings85=measured
                self.motion_scene=scene
                if departure is None:
                    point.failed_departures.clear()
                    if point.rolling is None:
                        point.avoid_endpoint(self.route,np.asarray(pose),odom,scene)
                    elif self.route80.local.back is None and self.route80.local.turn_start is None:
                        point.preview_bend(scene,odom,self.route80.local.prev)
                # An approach guide can exist metres before the doorway.
                # Protect the actual entry manoeuvre and other dedicated legs.
                local=self.route80.local
                if indoor_ready and not point.registration.ambiguous and not point.registration.relocate:
                    # A nearby wall can make the generic gap look much longer
                    # than this measured doorway. Release only after the tail.
                    local.passage.reset()
                    scene.past_sill85=True
                available=(departure is None
                        and not self.turn_recovery.active and local.back is None
                        and local.turn_start is None and local.door_turn is None
                        and local.passage.narrow is None and local.passage.world is None
                        and getattr(scene,"marked_entry85",None) is None)
                # The portal remains bound throughout indoor photography.
                # Protect the crossing, then reuse ordinary station recovery.
                if room is None:
                    free_area=point.portal is None and not (door and (door.lock or approach_area(door,pose)))
                else:
                    free_area=(self.door_view is not None and bool(room.index)==(point.portal is not None)
                               and not (room.index and (point.registration.ambiguous or point.registration.relocate))
                               and room.recovery_space(self.door_view,pose,scene))
                if not free_area:
                    scene.protected_door85=True
                    if (available and room and point.portal is not None and self.floor_fix85(r,g)
                            and room.can_probe(self.door_view,pose,diag.get("threshold85",{}))):
                        scene.door_probe85=True
                travel=available and free_area
                if self.advice is not None:
                    lane=None
                    if (available and room and room.index==1 and not exiting and room.state=="OPEN"
                            and ("reverse_limit85" in diag or self.advice.active is not None)
                            and point.portal is not None and room.forward
                            and (room.forward.get("opening_m") or 0.)>PASSAGE
                            and diag.get("threshold85",{}).get("forward_clear")):
                        end=room.forward["end"]
                        lane=(point.to_odom(end[:2]),odom[2]+wrap(end[2]-pose[2]),room.forward["opening_m"])
                    if self.advice.active is not None and self.advice.stepping:
                        if not free_area or not self.advice.step_valid(scene,odom,epoch):
                            self.invalidate()
                            return self.hold(diag,"STATION_REPLAN")
                    elif not travel and lane is None:
                        diag["advice_gate85"]="MANEUVER" if not available else "PROTECTED_AREA"
                        self.advice.reset()
                    elif self.route80.side.anchor is not None or self.route80.rescan.anchor is not None:
                        diag["advice_gate85"]="LOCAL_RECOVERY"
                        self.advice.reset()
                    elif not self.floor_fix85(r,g):
                        diag["advice_gate85"]="NO_FLOOR_FIX"
                        self.advice.reset()
                    elif self.advice.active is None and not np.linalg.norm(g.twist)<=.04:
                        diag["advice_gate85"]="WAIT_STILL"
                        self.advice.reset()
                    else:
                        from as2_agent.inspection.recovery_advice85 import verified_steps
                        directions={}
                        def steps(keys):
                            return verified_steps(self.route80,r,g,s,scene,odom,point,self.obstacles,keys,
                                                  directions=directions,ground=diag.setdefault("ground85",{}))
                        self.advice.guide(point,scene,odom,now,epoch,diag,pose=pose,pair=self.pair,
                                          stamp=r["stamp_ns"],lane=lane,steps=steps if travel else None,
                                          directions=directions)
                        if directions:
                            diag["directions85"]=directions
                        if "recovery_step85" in diag:
                            # One initial direction only. The local controller
                            # anchors the leg and rechecks every subsequent scan.
                            scene.departure85=diag["recovery_step85"]
                            scene.advised_side85=scene.departure85 in ("LEFT","RIGHT")
                            travel=False
                    # A pending model reply must not delay a new local exit.
                    # Starting that leg cancels the request on the next scan.
                    # After the initial selection, continue the anchored side
                    # leg only while its original probe and area remain valid.
                    travel=travel and (self.advice.active is None or
                            (self.advice.stepping and self.route80.side.escaping))
                if travel:
                    scene.pivot_forward85=point.pivot.forward
                if self.exit_drift_leg is not None and local.back is not None and local.back.seq==self.exit_drift_leg:
                    scene.reverse_limit85=local.back.length
                drift=None
                if exiting and not room.index:
                    eligible=(travel and not s.reverse_hold63 and not getattr(s,"retry63",None)
                              and self.route80.side.anchor is None and self.route80.rescan.anchor is None)
                    if self.exit_drift_step(r,g,scene,diag,odom,point,door,eligible):
                        return self.hold(diag,"ROUTE_BRAKE_BEFORE_BACKUP")
                    if diag.get("exit_drift85",{}).get("status")=="CHECK":
                        drift=diag["exit_drift85"]
                        travel=False
                r["mission78"].update(confirmed=True,range_m=point.range_m,
                                      target_odom_m=point.target.tolist(),
                                      dock_odom_m=point.destination.tolist(),epoch=epoch)
                diag.update(waypoint85=point.index,aim_index85=point.aim_index,guide85=point.guide_mode,
                            lookahead85_m=round(point.range_m,3),goal_odom85=point.destination.tolist())
                if point.rolling is not None:
                    diag["rolling85"]=point.rolling
                    if station_yaw is not None and "alignment_xy" in point.rolling:
                        diag["run_in85"]=dict(via=point.rolling["alignment_xy"],heading_rad=float(station_yaw))
                if hasattr(self.route,"arc"):
                    diag.update(global_length_m=round(float(self.route.arc[-1]),3),
                                global_clearance_m=round(float(self.route.route_clearance.min()),3),
                                avoided_approaches=list(point.failed_approaches))
                r["nav50"]["station_route85"]=point.remaining
                if (room and "recovery_step85" not in diag and local.turn_start is None
                        and self.route80.rescan.anchor is None
                        and local.back is None and self.route80.side.anchor is None):
                    # Opening the steering arc does not release the portal,
                    # enable a pivot, or grant side/reverse recovery.
                    if (indoor_view and not indoor_ready and point.portal is not None
                            and not point.registration.ambiguous and not point.registration.relocate
                            and local.door_turn is None and not translating
                            and not (self.advice and self.advice.active)
                            and g.diag.get("registered") and g.diag.get("scan_ns")==stamp):
                        jambs=room.entry_jambs(self.door_view,pose,diag.get("threshold85",{}))
                        if jambs is not None:
                            from as2_agent.inspection.door_arc85 import entry_bend
                            relative=(np.asarray(goal[:2])-pose[:2])@rot(pose[2])
                            posts=(jambs-pose[:2])@rot(pose[2]-scene.yaw)
                            curve=entry_bend(scene,relative,posts,point.range_m)
                            depth=float((self.door_view.mid-pose[:2])@self.door_view.out)
                            diag["indoor_bend85"]=dict(step="ENTRY_ARC" if curve is not None else "KEEP_PASSAGE",
                                                       curvature=curve,depth_m=depth)
                            if curve is not None:
                                room.camera_arc=True
                                scene.entry_posts85=posts
                                scene.door_curve85=(curve,None)
                    turn=room.exit_turn(self.door_view,pose,blocked=self.phase=="ROUTE_WAIT_COLLISION")
                    if turn is not None or (indoor_ready and room.index==1 and room.camera_arc):
                        bend_target=None
                        if (indoor_ready and (not room.exit_aligned or room.camera_arc) and free_area
                                and local.door_turn is None and getattr(scene,"marked_entry85",None) is None
                                and not (self.advice and self.advice.active)):
                            bend_target=(np.asarray(goal[:2])-pose[:2])@rot(pose[2])
                        from as2_agent.inspection.door_arc85 import camera_bend
                        curve=(camera_bend(scene,bend_target,local.prev,continuing=room.camera_arc,
                                           approach_range=point.range_m if room.station=="MEETING-R" else None)
                               if bend_target is not None and now>=room.bend_rejected_until else None)
                        arc=None
                        if curve is not None:
                            room.camera_arc=True
                            scene.door_curve85=(curve,None)
                            diag["indoor_bend85"]=dict(step="ARC",curvature=curve,
                                                       bearing_rad=math.atan2(bend_target[1],bend_target[0]))
                            if turn is not None:
                                diag["exit_turn85"]=turn
                        elif turn is not None:
                            turn,arc=checked_entry_turn(scene,turn,diag,bend_target,room,now,odom[2])
                        if arc is not None:
                            self.route80.reset_leg()
                            diag["exit_turn85"]=turn
                            return self.station_pivot(r,diag,turn,arc)
                action=self.route80.approach(r,g,s,odom,diag,point,self.obstacles,scene=scene,travel=travel)
                self.phase=diag["phase"]
                nav=r["nav50"]
                if drift is not None:
                    if action and action[0]=="BACKUP":
                        self.exit_drift_leg=nav["leg_seq"]
                        drift.update(status="BACKUP",leg=self.exit_drift_leg,
                                     planned_m=nav["remaining57"])
                    else:
                        phase=(nav.get("attempt60") or {}).get("phase")
                        rear=(r.get("rear58") or {}).get("reason")
                        # A candidate can have confirmed rear ground but fail
                        # the sweep now performed while selecting its length.
                        if phase=="REAR_VETO" and rear in ("SWEEP_VETO","BRAKE_VETO"):
                            phase,rear=rear,"SUPPORTED"
                        drift.update(status="VETO",reason=phase or nav["mode"],rear=rear)
                if self.exit_drift_leg is not None and nav.get("completed_leg67")==self.exit_drift_leg:
                    diag["exit_drift85"]=dict(status="COMPLETE",leg=self.exit_drift_leg)
                    self.exit_drift_leg=None
                if self.advice is not None:
                    self.advice.record_step(nav,odom,now)
                attempt=nav.get("attempt60") or {}
                if attempt or "side63" in nav or self.phase in ("ROUTE_NO_ROUTE","ROUTE_OVERLAP"):
                    side=nav.get("side63") or {}
                    rear=r.get("rear58") or {}
                    status=(side.get("reason") or ("CHECKED" if "checks" in side else
                            "DOOR_CROSSING" if not free_area else "MANEUVER" if not available else
                            "ADVICE" if not travel else "DISABLED" if not r.get("side63") else "NOT_READY"))
                    diag["local_recovery85"]=dict(side=status,checks=side.get("checks",{}),
                          rear=rear.get("reason") or attempt.get("phase"),
                          rear_atlas=(rear.get("atlas85") or {}).get("reason"),
                          advice=(diag.get("advice85") or {}).get("status"))
                if departure is not None:
                    advance=nav.get("advance85",{})
                    diag["departure85"]=dict(direction=departure.mode,alternatives=self.route.alternatives)
                    blocked=(nav["mode"] in ("START_BLOCKED","START_OVERLAP","BACKUP_BLOCKED")
                             or (nav["mode"]=="REPLAN_AFTER_ADVANCE" and advance.get("reason")!="COMPLETE")
                             or self.phase=="ROUTE_BLOCKED")
                    if blocked and math.dist(pose[:2],departure.origin[:2])<.015:
                        # Only the geometric route is reusable. Strip, trail,
                        # ground, braking and command proofs always run afresh.
                        retry=point.next_departure(self.route)
                        self.invalidate(keep_departures=True)
                        self.route=retry
                        return self.hold(diag,"STATION_REPLAN" if retry is None else "ROUTE_START_BLOCKED")
                    if action:
                        point.failed_departures.clear()
                if action and action[0]=="BACKUP" and departure is None:
                    point.begin_retreat(s,pose,r["nav50"].get("leg_seq"))
                if (r["nav50"].get("completed_leg67") is not None
                        or r["nav50"]["mode"] in ("SIDE_REPLAN","REPLAN_AFTER_ADVANCE","REPLAN_AFTER_RESCAN")):
                    if r["nav50"].get("completed_leg67") is not None:
                        point.remember_retreat(self.route,pose,scene=s,now=now,
                                               leg=r["nav50"]["completed_leg67"])
                    self.invalidate()
                    return self.hold(diag,"STATION_REPLAN")
                if action:
                    self.allowed=action[0]
                return action
            try:
                vec=next_leg(self.route,pose)
            except (ValueError,IndexError):
                self.outcome="NO_ROUTE"
                return None
            self.route=None
            heading=odom[2]+wrap(math.atan2(vec[1],vec[0])-pose[2])
            self.bypass=(odom[:2].copy(),heading,float(np.linalg.norm(vec)),now,r["seq"])
            self.turn_progress=None
            self.pass_moving=False
            return self.hold(diag,"STATION_ALIGN")
        action=self.pass_obstacle(r,g,scene,diag,station=True)
        self.phase=diag["phase"]
        if self.phase=="LIDAR_UNAVAILABLE":
            if self.pass_moving:
                self.invalidate()
            self.turn_progress=None
            return None
        if action:
            self.allowed=action[0]
        elif self.bypass is None and self.phase!="STATION_REPLAN":
            self.bad_legs=0 if self.phase=="BYPASS_COMPLETE" else self.bad_legs+1
            if self.bad_legs>=3:
                self.outcome="NO_ROUTE"
        return action

    def review_stall(self,r,p,reason):
        advice=self.advice
        stall=getattr(advice,"stall",None)
        if stall is None or reason=="EXIT_GOAL":
            return
        point=self.point_visit
        if (self.outcome or self.recovery or point is None or point.origin is None
                or p.get("valid") or advice.pending or advice.active or self.samples):
            stall.reset()
            return
        diag=r["seek57"]
        # An indoor exit approach still has the entire doorway sealed. It can
        # be replanned before the door lock, never during the actual crossing.
        local=self.route80.local
        idle=(not self.turn_recovery.active and local.back is None
                 and local.turn_start is None and local.door_turn is None
                 and local.passage.narrow is None and local.passage.world is None
                 and getattr(self.motion_scene,"marked_entry85",None) is None
                 and not (point.registration.ambiguous or point.registration.relocate)
                 and self.route80.side.anchor is None and self.route80.rescan.anchor is None
                 and diag.get("advice_gate85") not in ("MANEUVER","PROTECTED_AREA","LOCAL_RECOVERY"))
        free=(idle and point.portal is None and not (self.door_view and (self.door_view.lock or
                          (self.last_pose is not None and approach_area(self.door_view,self.last_pose)))))
        room=self.meeting
        # Indoor photos deliberately retain the door lock. Once fully
        # inside, a fresh join to this view preserves the same portal and
        # evidence. Never restart localization or skip across the sill.
        photo=bool(idle and room and not room.exiting and room.index and point.portal is not None
                   and self.last_pose is not None and diag.get("room85")==room.station
                   and room.indoor_margin(self.door_view,np.asarray(self.last_pose))>0)
        outside=free and not point.inside and not (room and (room.exiting or room.index))
        indoor=False
        if (idle and point.inside and point.portal is None and room and room.exiting and not room.index
                and not room.arc_review and self.door_view and self.last_pose is not None
                and diag.get("exit85")=="EXIT_APPROACH"):
            from as2_agent.inspection.semantic85 import in_room
            indoor=bool(in_room(room.data,self.last_pose)
                        and (np.asarray(self.last_pose[:2])-self.door_view.mid)@self.door_view.out>.60
                        and room.recovery_space(self.door_view,np.asarray(self.last_pose),self.motion_scene))
        if getattr(advice,"directions",None):
            diag.setdefault("directions85",dict(advice.directions))
        if isinstance(getattr(advice,"ground",None),dict) and advice.ground:
            diag.setdefault("ground85",advice.ground)
        if getattr(advice,"feedback",None):
            diag["direction_feedback85"]=list(advice.feedback)
        if getattr(advice,"held",None):
            diag["held_detour85"]=advice.held
        # The planning scene contains the virtual seal. Only describe actual
        # local returns when reporting clearance to the task model.
        measured=getattr(self.motion_scene,"openings85",None)
        exit_plan=(lambda:self.exit_context(self.last_pose,measured)) if indoor else None
        choice=stall.update(r["t_s"],reason,(r.get("path") or {}).get("twist"),
                            point.epoch,self.last_pose,diag,outside=outside,indoor=indoor,photo=photo,
                            odom=(r.get("path") or {}).get("odom30"),exit_plan=exit_plan)
        if indoor and choice in room.goals:
            self.select_exit_goal(choice)
        elif choice in ("STOP","DEFER"):
            self.outcome="TASK_STOP" if choice=="STOP" else "DEFERRED"
        elif choice=="RECHECK_DETOUR":
            advice.recheck_held(r["t_s"],r.get("stamp_ns",0))
        elif choice=="REPLAN":
            self.invalidate(keep_departures=True)
        elif choice=="RELOCALIZE":
            self.request_fix=True

    def constrain(self,r,p):
        phase=r.get("seek57",{}).get("phase","NO_MAP")
        if self.advice is not None:
            reason=phase if phase!="APPROACH" else p.get("why")
            self.advice.observe(r["t_s"],reason,(r.get("rear58") or {}).get("reason"),
                                (r.get("path") or {}).get("twist"),diag=r.get("seek57"))
            self.review_stall(r,p,reason)
        if (self.meeting and phase=="STATION_FACE" and "indoor_bend85" in r["seek57"]
                and not p["valid"] and p.get("why") in ("TRAJECTORY_BLOCKED","PATH_BLOCKED")):
            # The final live sweep can veto a projected-map pivot. Yield to
            # local planning for the same interval as a rejected approach.
            self.meeting.bend_rejected_until=r["t_s"]+PointVisit.hint_seconds
            r["seek57"]["indoor_bend85"]["veto"]=p["why"]
        if (self.meeting and self.meeting.realign and self.turn_recovery.active
                and not p["valid"] and p.get("why") in ("TRAJECTORY_BLOCKED","PATH_BLOCKED")):
            # A rejected escape is no longer executing. Reassess the pivot
            # from odometry next scan, retaining the original retreat limit.
            self.invalidate()
        if (self.point_visit is not None and phase=="APPROACH" and not p["valid"]
                and p.get("why") in ("TRAJECTORY_BLOCKED","PATH_BLOCKED")):
            # Follow.reset() owns the tracking controller, not this visit's
            # local planner. Do not reuse its rejected arc on the next scan.
            self.route80.local.route=self.route80.local.alt=None
            self.route80.local.prev[:]=0.
            self.point_visit.reject_curve(self.last_pose,r.get("sweep17",{}).get("hits",[]),r["t_s"])
        if (self.outcome or not self.allowed or p.get("action57")!=self.allowed
                or not p["valid"] or self.operation!="visit" or p.get("track") is not None
                or self.allowed not in (("SCAN","APPROACH","BACKUP","SIDESTEP") if self.point_visit else ("SCAN","BYPASS"))
                or p.get("proof57",{}).get("obstacle_source")!=r["mission78"].get("obstacle_source")
                or not mission_clear(p.get("proof57",{}),p["cmd"],
                                     self.route80.local.vmax if self.point_visit else MAX_V)):
            zero(p,self.outcome or (p.get("why") if self.allowed else phase))
        elif self.point_visit is not None:
            self.turn_recovery.accept_motion(self.allowed)
            if phase=="STATION_FACE" and self.allowed=="SCAN" and self.entry_m is not None:
                self.turn_recovery.note_reentry(self.point_visit.last_odom)
        if phase=="NO_MAP":
            self.invalidate()
            self.samples.clear()
            self.settled=0
        r["mission78"].update(outcome=self.outcome,stage=phase,pose85=self.last_pose)

    def result(self):
        if self.operation=="track":
            return dict(kind=self.kind,station=self.label,operation=self.operation,
                        outcome=self.outcome or "INCOMPLETE",tracking96=self.tracker.last)
        if self.operation=="survey":
            return dict(kind=self.kind,station=self.label,operation=self.operation,
                        outcome=self.outcome or "INCOMPLETE",phase=self.phase,
                        samples=self.survey.count)
        return dict(kind=self.kind,station=self.label,operation=self.operation,revision=self.revision,
                    advice85=self.advice.events if self.advice is not None else [],
                    advice_skill=getattr(self.advice,"skill_digest",None),
                    advice_usage85=self.advice.audit() if self.advice is not None else None,
                    task_decisions85=self.advice.stall.events if getattr(self.advice,"stall",None) else [],
                    obstacle_source="LIDAR" if self.operation=="visit" else None,
                    outcome=self.outcome or "INCOMPLETE",pose=self.observed_pose,
                    cart99=(dict(reason=self.cart_fix.reason,fixes=self.cart_fix.fixes,
                                 odometry85=(dict(pose_only=self.point_visit.pose_only,
                                                  bridges=self.point_visit.bridges,
                                                  last=self.point_visit.link) if self.point_visit else None),
                                 held_scans=self.cart_fix.single_drops,
                                 paired_fixes=self.cart_fix.paired_fixes,recoveries=self.cart_fix.recoveries,
                                 relative_fixes=self.cart_fix.relative_fixes,
                                 recovery_expired=self.cart_fix.expired,
                                 reviews=self.cart_fix.history) if self.cart_fix else None),
                    first_fix_s=self.first_fix,recovery85=self.recovery_log,reverse_limits85=self.reverse_limits,
                    route=self.history,phase=self.phase,samples=len(self.samples),teach_view=self.teach_view,
                    blocked_view85=self.blocked_photo,
                    alignment85=self.point_visit.registration.stats.copy() if self.point_visit else None,
                    corrections85=self.corrections,exit85=self.exit_log,
                    room85=self.meeting.result() if self.meeting and not self.meeting.exiting else None,
                    station_entry_m=self.entry_m,door85=self.door_view.lock if self.door_view else None,
                    cart_entry_m=self.entry_m if self.label=="CART-C" else None,
                    home_entry_m=self.entry_m if self.label=="HOME" else None,
                    stationary_features=self.station_peak,turn_updates=self.turn_updates,
                    multi_view85=self.multi.info if self.multi else None)

    def save_samples(self,folder):
        if self.outcome not in ("OBSERVED","EXTERIOR_ONLY") or self.sample_dir is None:
            return
        for i,(_,pose,jpg,points,at,stamp) in enumerate(self.samples):
            with (self.sample_dir/f"{i}.npz").open("xb") as f:
                view=self.label
                if self.meeting:
                    view=self.meeting.views[i//3]
                np.savez(f,jpeg=np.frombuffer(jpg,np.uint8),points=points,pose=pose,captured_at=at,stamp_ns=stamp,view=view)
        if self.stopped_floor85 is not None and self.outcome=="OBSERVED":
            import json
            (self.sample_dir/"stopped_floor.json").write_text(json.dumps(self.stopped_floor85,allow_nan=False))
