"""Conditional meeting-room arcs in the atlas frame. No movement authorization here."""
import math
from dataclasses import dataclass

import numpy as np

from as2_agent.mapping.passage99 import clear
from as2_agent.navigation.grid50 import D, PASSAGE, rot, wrap
from as2_agent.navigation.lattice50 import corridor56, sweep
from as2_agent.navigation.passage_plan65 import live_cells, live_free
from as2_agent.navigation.tune63 import APPROACH_CURVATURE
from as2_agent.inspection.doorway85 import through_floor


@dataclass
class ExitArc:
    path: np.ndarray
    sill: np.ndarray
    curvature: float
    width: float
    length: float

    def record(self, door):
        return dict(curvature=self.curvature, sill=self.sill.tolist(), end=self.path[-1].tolist(),
                    offset_m=float((self.sill-door.mid)@door.along),
                    envelope_m=PASSAGE, opening_m=self.width)


def _path(pose, depth, heading, curvature, turn, beyond):
    # Integrate to the sill, then continue along its tangent. The measured
    # yaw is the initial condition even when the robot has slipped sideways.
    length=turn/curvature if abs(curvature)>1e-8 else max(0.,depth)/math.cos(heading)
    s=np.linspace(0.,length,1+math.ceil(length/.01))
    yaw=s*curvature
    xy=pose[:2]+(s*np.sinc(yaw/(2*np.pi)))[:,None]*np.column_stack(
        (np.cos(pose[2]+yaw/2),np.sin(pose[2]+yaw/2)))
    axis=rot(pose[2]+turn)[:,0]
    sill=xy[-1]+min(0.,depth)*axis/math.cos(heading)
    tail=(beyond+min(0.,depth))/math.cos(heading)
    t=np.linspace(0.,tail,1+math.ceil(tail/.01))[1:]
    path=np.vstack((np.c_[xy,pose[2]+yaw],
                    np.c_[xy[-1]+t[:,None]*axis,np.full(len(t),pose[2]+turn)]))
    return ExitArc(path,sill,curvature,0.,length+tail)


def checked_width(scene, pose, world, live):
    frame=rot(pose[2]-scene.yaw)
    path=np.c_[(world[:,:2]-pose[:2])@frame,world[:,2]-pose[2]+scene.yaw]
    if sweep(scene,path,True)!="CLEAR" or not live_free(scene,live,path):
        return 0.
    width=corridor56(scene,path)
    if width<PASSAGE:
        return 0.
    return width


def exit_arc(visit, pose, scene, *, previous=None):
    """Select a swept arc, or recheck only the untravelled part of an approved arc."""
    from as2_agent.inspection.meeting85 import EXTERIOR_VIEW_RAD, APPROACH_FAR_M
    door=visit.door
    depth=float((pose[:2]-door.mid)@door.out)
    theta=wrap(pose[2]-math.atan2(*(-door.out)[::-1]))
    if (not -.50<depth<=APPROACH_FAR_M or abs(theta)>math.radians(70.)
            or not hasattr(scene,"occupied63")):
        return None
    if previous is None:
        if depth<.55:
            return None
        # In the door frame, sin(final) - sin(start) = curvature * depth.
        # Include the natural straight ray as well as either side of the normal.
        headings=np.r_[theta,np.deg2rad([0,-5,5,-8,8,-10,10,-11,11,-12,12,-13,13,-14,14])]
    else:
        # A new scan cannot silently authorize a different crossing.
        k=previous["curvature"] if depth>0 else 0.
        value=math.sin(theta)+k*max(0.,depth)
        if abs(value)>1.:
            return None
        headings=[math.asin(value)]
    live=live_cells(scene)
    candidates=[]
    for heading in headings:
        if abs(heading)>EXTERIOR_VIEW_RAD:
            continue
        turn=heading-theta
        curvature=float((math.sin(heading)-math.sin(theta))/depth) if depth>0 else 0.
        if abs(curvature)>APPROACH_CURVATURE:
            continue
        # Reject a missed or grazing intersection before the expensive sweep.
        shift=depth*math.tan(theta+turn/2)
        hit=pose[:2]-depth*door.out+shift*rot(math.pi/2)@(-door.out)
        if abs((hit-door.mid)@door.along)+PASSAGE/(2*math.cos(heading))+D>door.width/2:
            continue
        arc=_path(pose,depth,heading,curvature,turn,visit.beyond_m)
        if previous and (math.dist(arc.sill,previous["sill"])>.04
                         or math.dist(arc.path[-1,:2],previous["end"][:2])>.04):
            continue
        arc.width=checked_width(scene,pose,arc.path,live)
        if not arc.width:
            continue
        merit=min(.65,arc.width)-.10*arc.length-.035*abs(turn)-.04*abs(heading)
        if previous is None:
            # Favour the selected exit sector among already swept alternatives.
            merit-=.25*math.dist(arc.path[-1,:2],visit.entry_plan[-1,:2])
        candidates.append((merit,arc))
    # Raster footprint sampling is expensive. Recheck the best two on
    # the original 2 cm grid, in rank order, and never return an unchecked one.
    for _,arc in sorted(candidates,key=lambda pair:-pair[0])[:2]:
        if clear(visit.grid,visit.lo,arc.path,PASSAGE):
            return arc
    return None


def floor_beyond(live, pose, arc):
    """Demand measured floor on the actual outgoing tangent."""
    floor=through_floor(live)@rot(pose[2]).T+pose[:2]
    u,v=((floor-arc.sill)@rot(arc.path[-1,2])).T
    strip=v[(u>.18)&(u<.90)&(abs(v)<PASSAGE/2)]
    return len(strip)>=8 and np.ptp(strip)>=.15


def entry_bend(scene, goal, posts, approach_range):
    """Check forward arcs to the camera while the rear corners cross the sill."""
    from as2_agent.navigation.nav50 import rollout
    from as2_agent.navigation.pivot61 import free
    from limits6 import horizon46

    x,y=goal
    if not x>-y>0. or not hasattr(scene,"occupied63"):
        return None
    desired=max(-APPROACH_CURVATURE,2*y/(x*x+y*y))
    live=live_cells(scene)
    near=horizon46(.16,0.,approach_range)
    for scale in (1.,.75,.5,.25):
        k=desired*scale
        for reach in ((.56,near) if near<.56 else (.56,)):
            path=rollout(scene,.16,.16*k,reach)
            if (not free(posts,path) or sweep(scene,path,True)!="CLEAR"
                    or corridor56(scene,path)<PASSAGE or not live_free(scene,live,path)):
                break
        else:
            return k
    return None


def camera_bend(scene, goal, previous, *, continuing=False, approach_range=None):
    """Turn toward the actual camera station without cutting a jamb or a side wall."""
    from as2_agent.navigation.nav50 import rollout
    from limits6 import horizon46
    distance=math.hypot(*goal)
    bearing=math.atan2(goal[1],goal[0])
    live=live_cells(scene)
    # The controller discretizes the short braking probe separately.
    # A clear longer rollout need not have checked the same edge cells.
    near=horizon46(.16,0.,approach_range) if approach_range is not None else .56
    def fits_near(k):
        if near>=.56:
            return True
        short=rollout(scene,.16,k*.16,near)
        return (sweep(scene,short,True)=="CLEAR" and corridor56(scene,short)>=PASSAGE
                and live_free(scene,live,short))

    def room_for_tail(k,width):
        # A sharp right arc swings the rear toward an open left leaf.
        # Prefer a gentler bend until the rear has room. The width used
        # for ranking is optional, the original swept checks are mandatory.
        if approach_range is None or continuing or not k or width>=.55:
            return k
        for alt in (.75*k,.5*k,.25*k,0.):
            path=rollout(scene,.16,alt*.16,.56)
            if (corridor56(scene,path)>=.55 and sweep(scene,path,True)=="CLEAR"
                    and live_free(scene,live,path) and fits_near(alt)):
                return alt
        return k

    if approach_range is not None and .30<distance<=1.50 and abs(bearing)<.85:
        # Keep the shifted camera pose as the pursuit point. Scoring a
        # fixed 56 cm lookahead can point back to the old passage line
        # once the goal gets closer than the probe.
        k=float(np.clip(2*goal[1]/distance**2,-APPROACH_CURVATURE,APPROACH_CURVATURE))
        path=rollout(scene,.16,k*.16,.56)
        width=corridor56(scene,path)
        if (width>=PASSAGE and sweep(scene,path,True)=="CLEAR"
                and live_free(scene,live,path) and fits_near(k)):
            return room_for_tail(k,width)
    if (continuing and .30<distance<=.56 and abs(bearing)<.35
            and abs(goal[1])<.14):
        # Already heading into the observation area. Avoid a terminal
        # pivot to face its exact centre. Check the complete final probe.
        path=rollout(scene,.16,0.,.4)
        if (corridor56(scene,path)>=PASSAGE and sweep(scene,path,True)=="CLEAR"
                and live_free(scene,live,path)):
            return 0.
    if distance<(.55 if continuing else .60) or goal[0]<=0. or not .12<abs(bearing)<.85:
        return None
    prior=previous[1]/previous[0] if previous[0]>.04 else 0.
    best=None
    best_width=0.
    score=-math.inf
    straight=math.hypot(goal[0]-.56,goal[1])
    for k in (.4,.6,.8,1.,1.2,1.4):
        k=math.copysign(k,bearing)
        path=rollout(scene,.16,k*.16,.56)
        delta=goal-scene.relative(path[-1,:2])
        error=abs(wrap(math.atan2(delta[1],delta[0])-path[-1,2]+scene.yaw))
        progress=distance-math.hypot(*delta)
        if (progress<.30 or math.hypot(*delta)>=straight or sweep(scene,path,True)!="CLEAR"
                or not live_free(scene,live,path)):
            continue
        width=corridor56(scene,path)
        if width<PASSAGE or not fits_near(k):
            continue
        merit=2.5*min(width,.55)+progress-.11*error-.03*abs(k-prior)
        if merit>score:
            best,best_width,score=k,width,merit
    return room_for_tail(best,best_width)


def outdoor_goals(door, grid, lo, beyond):
    """Only mapped exit rays. Left/right are relative to travel out of the room."""
    yaw=math.atan2(*(-door.out)[::-1])
    left=rot(yaw)[:,1]
    for name,sign in (("EXIT_CENTER",0),("EXIT_LEFT",1),("EXIT_RIGHT",-1)):
        for offset,angle in (((.05,10.),(.08,0.)) if sign else ((0.,0.),)):
            turn=sign*math.radians(angle)
            if offset+PASSAGE/(2*math.cos(turn))+D>door.width/2:
                continue
            sill=door.mid+sign*offset*left
            tangent=rot(yaw+turn)[:,0]/math.cos(turn)
            goal=np.r_[sill+beyond*tangent,yaw+turn]
            if clear(grid,lo,[[*sill,yaw+turn],goal],PASSAGE):
                yield name,goal
                break


def approach_arc(door, pose, goal):
    """An arc from the current XY tangent to the selected outbound ray at the sill.

    Its starting heading is a steering reference. Actual pivots and the
    subsequent crossing are checked separately at the measured body yaw.
    """
    from as2_agent.inspection.meeting85 import EXTERIOR_VIEW_RAD
    normal=math.atan2(*(-door.out)[::-1])
    heading=wrap(goal[2]-normal)
    depth=float((pose[:2]-door.mid)@door.out)
    beyond=float((door.mid-goal[:2])@door.out)
    if depth<=0. or beyond<=0. or abs(heading)>EXTERIOR_VIEW_RAD:
        return None
    sill=goal[:2]-rot(goal[2])[:,0]*(beyond/math.cos(heading))
    bearing=wrap(math.atan2(*(sill-pose[:2])[::-1])-normal)
    initial=2*bearing-heading
    turn=heading-initial
    k=(math.sin(heading)-math.sin(initial))/depth
    if abs(turn)>=math.pi or abs(k)>APPROACH_CURVATURE or (abs(k)<1.e-8 and abs(turn)>1.e-6):
        return None
    arc=_path(np.r_[pose[:2],normal+initial],depth,heading,k,turn,beyond)
    if math.dist(arc.path[-1,:2],goal[:2])>.001:
        return None
    arc.path[-1]=goal
    return arc


def inbound_path(door, pose, goal, bend_m):
    """A straight ray joined tangentially to the actual camera goal, in map coordinates."""
    axis = rot(pose[2])
    cosine = -axis[:, 0] @ door.out
    if cosine <= 0:
        return None
    length = ((pose[:2] - door.mid) @ door.out + bend_m) / cosine
    if length < 0:
        return None
    start = pose[:2] + length * axis[:, 0]
    x, y = (goal[:2] - start) @ axis
    if x <= 0 or y >= 0:
        return None
    k = 2*y/(x*x + y*y)
    if abs(k) > APPROACH_CURVATURE:
        return None
    arc = 2*math.atan2(y, x)/k
    s = np.linspace(0., arc, 1 + math.ceil(arc/.02))
    angles = s*k
    xy = start + np.c_[s*np.sinc(angles/np.pi),
                       s*np.sinc(angles/(2*np.pi))*np.sin(angles/2)] @ axis.T
    # Include the final camera rotation, even when very little travel remains.
    return np.vstack((pose, np.c_[xy, pose[2]+angles], goal)), float(k)


def inbound_options(visit, door, pose, scene, live, *, bearing=None):
    """Test full-width alternatives on this scan. No candidate opens the portal."""
    from as2_agent.navigation.lattice50 import dense
    from as2_agent.navigation.pivot61 import free
    goal = np.asarray(visit.stations[visit.views[1]])
    start = np.asarray(pose, float).copy()
    if bearing is not None:
        start[2] = bearing
    axis = rot(start[2])[:, 0]
    cosine = -axis @ door.out
    depth = float((start[:2]-door.mid) @ door.out)
    if depth <= 0 or cosine <= 0:
        return {}
    sill = start[:2]+axis*(depth/cosine)
    posts = []
    for centre, width in ((door.mid,door.width), (door.centre,door.lock["width_m"])):
        if abs((sill-centre) @ door.along)+PASSAGE/(2*cosine)+D > width/2:
            return {}
        posts.extend((centre-door.along*width/2, centre+door.along*width/2))
    frame = rot(pose[2]-scene.yaw)
    posts = (np.asarray(posts)-pose[:2]) @ frame
    cells = live_cells(live)
    hits = live.relative(cells) @ rot(scene.yaw).T
    ground = through_floor(live) @ rot(start[2]-pose[2])
    floor = ground[(abs(ground[:,1]) < PASSAGE/2) & (ground[:,0]*cosine > depth+.18)
                   & (ground[:,0]*cosine < depth+.9)]
    if len(floor)<8 or np.ptp(floor[:,1])<.15:
        return {}
    if bearing is not None:
        # A retry will first face this way, then run forward_entry on fresh
        # scans. A valid curve alone does not prove the straight test fits.
        end = np.r_[sill + axis * (visit.beyond_m / cosine), start[2]]
        line = np.vstack((pose, start, end))
        line[:, 2] = np.unwrap(line[:, 2])
        local = dense(np.c_[(line[:, :2]-pose[:2]) @ frame, line[:, 2]-pose[2]+scene.yaw])
        if (not free(posts, local) or not live_free(scene, hits, local)
                or sweep(scene, local, True) != "CLEAR" or corridor56(scene, local) < PASSAGE
                or not clear(visit.grid, visit.lo, line, PASSAGE)):
            return {}
    choices = {}
    # These are search samples, not waypoint arrival tolerances. The bend can
    # start at the sill or later, only with room for both swept rear corners.
    for cm in (0,10,20,30,40,50):
        candidate = inbound_path(door,start,goal,cm/100)
        if candidate is None:
            continue
        route, _ = candidate
        route = np.vstack((pose,route))
        route[:,2] = np.unwrap(route[:,2])
        local = dense(np.c_[(route[:,:2]-pose[:2]) @ frame,route[:,2]-pose[2]+scene.yaw])
        if not free(posts,local) or not live_free(scene,hits,local):
            continue
        if sweep(scene,local,True)!="CLEAR":
            continue
        width = corridor56(scene,local)
        if width>=PASSAGE and clear(visit.grid,visit.lo,route,PASSAGE):
            choices[cm] = float(width)
    return choices
