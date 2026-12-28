"""Short-lived odometry waypoints. No actuator state or motion authorization."""
from dataclasses import replace
import math
import numpy as np

from as2_agent.navigation.grid50 import D, L, PASSAGE, rot, wrap
from as2_agent.navigation.passage65 import openings
from as2_agent.navigation.tune63 import NARROW_WIDTH, NARROW_MAX_GAP, NARROW_MAX_CURVATURE
from as2_agent.navigation.passage_plan65 import clearance, connect, live_cells, remaining, tail_radius


class PassageController:
    def __init__(self):
        self.reset()

    def reset(self):
        self.world = None
        self.approach = False
        self.narrow = None

    def nearby_gaps(self, s, person):
        """Reuse this scan's opening extraction in both width branches."""
        if self.narrow is None:
            nearby = s.relative(s.hits[(abs(s.hits) < 1.7).all(1)])
            y = nearby[(nearby[:,0] > .10) & (nearby[:,0] < 1.25),1]
            if (abs(y) <= .34).any():
                return openings(s,person,minimum=NARROW_WIDTH)
        return None

    def narrow_gap(self, s, pose, person, output, speed, previous, dt, pivot, gaps, *, marked=None):
        """Check a short arc and its tangent through the exit at every new pose."""
        from as2_agent.navigation.lattice50 import dense, sweep, corridor56
        from as2_agent.navigation.pivot61 import free
        from sweep16 import trajectory

        axis = rot(s.yaw)[:,0]
        if marked is not None:
            self.narrow = None
            center, angle, depth, gap, person = marked
            if not NARROW_WIDTH <= gap <= NARROW_MAX_GAP:
                return None
        elif self.narrow is not None:
            point, angle, depth, gap = self.narrow
            center = s.local(point,pose)
        else:
            opening = next((g for g in gaps or () if g.width <= NARROW_MAX_GAP),None)
            if opening is None:
                return None
            center, angle, depth, gap = opening.center, opening.angle, opening.depth, opening.width
        if gap < NARROW_WIDTH:
            output["narrow_candidate"] = dict(plan_width_m=NARROW_WIDTH,
                opening_m=round(gap,4),center_m=s.relative(center).round(3).tolist(),
                reason="BELOW_BODY_WIDTH")
            return None
        normal = rot(angle)[:,0]
        delta = wrap(s.yaw-angle)
        ahead = float(center @ normal)
        tail = -ahead-depth-tail_radius(delta)
        if tail >= 0:
            self.reset()
            output["passage65"] = dict(state="PASSAGE_EXIT",tail_clear_m=round(tail,3))
            return None
        if (abs(delta) > .65 or (person-center) @ normal <= depth or person @ axis <= 0
                or -tail > 2.4):
            return None

        live = s.relative(live_cells(s))
        live = live[(live[:,0] > -.6) & (live[:,0] < 3.) & (abs(live[:,1]) < 2.1)]

        marginal = False

        def crossing(path, *, refine=False):
            nonlocal marginal
            # Extend the actual 56 cm steering probe until the trailing corner
            # clears the far jamb. Reproject live squares into scanner axes.
            heading = path[-1,2]
            incidence = wrap(heading-angle)
            if abs(incidence) > .50:
                return None
            distance = (ahead+depth+tail_radius(incidence)+.035-path[-1,:2] @ normal)/math.cos(incidence)
            if distance > 0:
                end = path[-1,:2]+distance*rot(heading)[:,0]
                path = np.vstack((path[:-1],dense(np.array([path[-1],[*end,heading]]))))
            if np.linalg.norm(person-path[-1,:2]) >= np.linalg.norm(person):
                return None
            if ahead > 0:
                # A nearby parallel route outside these jambs is not the
                # detected opening. Check its actual throat intersection.
                side = rot(angle)[:,1]
                offset = np.interp(ahead,path[:,:2] @ normal,(path[:,:2]-center) @ side)
                if abs(offset) > gap/2:
                    return None
            status = sweep(s,path,True,rear_ground=False,half_width=NARROW_WIDTH/2)
            if status != "CLEAR":
                # Try adjacent tangents at the same full body width.
                if refine and status == "COLLISION":
                    output["narrow_candidate"] = dict(plan_width_m=NARROW_WIDTH,
                        opening_m=round(gap,4),reason="REFINE_ARC")
                    marginal = True
                return None
            body = np.column_stack((s.relative(path[:,:2]),path[:,2]-s.yaw))
            if not free(live,body,half_width=NARROW_WIDTH/2):
                return None
            width = corridor56(s,path)
            if width < NARROW_WIDTH:
                return None
            return path,width

        # Aim the tangent at the middle of the throat. A small yaw correction
        # matters even if the person has already turned behind the door.
        x,y = s.relative(center+.5*depth*normal)
        lever = .56*max(.28,x-.28)
        k = float(np.clip(y/lever, -NARROW_MAX_CURVATURE,NARROW_MAX_CURVATURE))
        if ahead < 0:
            k = float(np.clip(-delta/.56,-NARROW_MAX_CURVATURE,NARROW_MAX_CURVATURE))
        straight_first = abs(delta) < .015 and abs(y) <= .021
        # While approaching, start correcting before the nose reaches a
        # jamb instead of postponing the same turn with each new horizon.
        choices = [0.,k] if straight_first else [1.10*k,k,.90*k,0.]
        choices.extend((.7*k,.5*k,-delta/.56))
        def curvatures():
            primary = dict.fromkeys(round(a,4) for a in choices)
            yield from primary
            if marginal:
                # Probe sub-cell steering offsets, never shrink the body.
                shift = D/4
                for scale in (-1.,1.,-.5,.5):
                    candidate = round(k+scale*shift/lever,4)
                    if candidate not in primary:
                        yield candidate

        for curvature in curvatures():
            if abs(curvature) > NARROW_MAX_CURVATURE:
                continue
            yaw = round(speed*curvature,6)
            if abs(yaw-previous[1]) > .9*dt+1e-5 or abs(yaw) > speed*NARROW_MAX_CURVATURE:
                continue
            path = trajectory((speed,0.,yaw),travel=.56)[0]
            path[:,:2] = path[:,:2] @ rot(s.yaw).T
            path[:,2] += s.yaw
            fit = crossing(path,refine=ahead>L and curvature==round(k,4))
            if fit is None:
                continue
            path,width = fit
            if width >= PASSAGE and self.narrow is None and marked is None:
                return None
            self.world = None
            if marked is None:
                self.narrow = (pose[:2]+s.R @ center,angle,depth,gap)
            if yaw:
                output["curvature68"] = yaw/speed
            output.update(envelope68=NARROW_WIDTH,opening68=gap,
                          passage65=dict(state="PASSAGE_ALIGN" if ahead > L else "PASSAGE_CROSSING",
                            heading_rad=float(path[-1,2]-s.yaw),normal_rad=-delta,width_m=gap,depth_m=depth,
                            tail_clear_m=tail,waypoints_m=s.relative(np.array([np.zeros(2),center,path[-1,:2]])).tolist()))
            return path,width,yaw

        # A reachable oblique entrance can require alignment before translation.
        # Use the ordinary 42 cm pivot checks. Replan the crossing after turning.
        turn = wrap(math.atan2(center[1],center[0])-s.yaw)
        if pivot and ahead > L and .035 < abs(turn) <= .65:
            heading = s.yaw+turn
            fit = crossing(np.array([[0.,0.,heading]]))
            if fit and pivot(turn,"PASSAGE_ALIGN"):
                self.world = None
                output["passage65"] = dict(state="PASSAGE_ALIGN",width_m=gap,depth_m=depth,
                    heading_rad=turn,normal_rad=-delta,tail_clear_m=tail,align68=True,
                    waypoints_m=s.relative(np.array([np.zeros(2),center,fit[0][-1,:2]])).tolist())
        return None

    def guide(self, s, pose, person, output, gaps=None):
        live = None
        if self.world is None:
            gaps = openings(s,person) if gaps is None else [g for g in gaps if g.width >= PASSAGE]
            if not gaps:
                return None
            live = live_cells(s)
            for gap in gaps:
                output["passage65"] = dict(state="PASSAGE_DETECTED",
                    center_m=s.relative(gap.center).round(3).tolist(),
                    width_m=round(gap.width,3), depth_m=round(gap.depth,3),
                    heading_rad=round(wrap(gap.angle-s.yaw),4))
                plan = connect(s,gap,person,live)
                if plan is not None:
                    self.world = replace(plan,points=plan.points @ s.R.T + pose[:2])
                    self.approach = True
                    break
            else:
                return None
        plan = replace(self.world,points=(self.world.points-pose[:2]) @ s.R)
        entry, center, exit_point = plan.points
        normal = rot(plan.normal)[:,0]
        axis = rot(plan.heading)[:,0]
        info = output["passage65"] = dict(
            width_m=round(plan.width,3), depth_m=round(plan.depth,3),
            waypoints_m=s.relative(plan.points).round(3).tolist(),
            normal_rad=round(wrap(plan.normal-s.yaw),4),
            heading_rad=round(wrap(plan.heading-s.yaw),4))
        # Account for the trailing corner, including the current yaw error.
        tail = -float(center @ normal) - plan.depth - tail_radius(s.yaw-plan.normal)
        info["tail_clear_m"] = round(tail,3)
        if tail >= 0:
            info.update(state="PASSAGE_EXIT")
            self.reset()
            return None
        self.approach = self.approach and float(entry @ axis) > .06 and np.linalg.norm(entry) > .08
        if ((person-center) @ normal <= 0 or person @ axis <= 0
                or (self.approach and abs((person-center) @ rot(plan.normal)[:,1]) >
                    plan.width*.5 + max(.45,float((person-center) @ normal)*2.))):
            self.reset()
            info.update(state="NORMAL_FOLLOW",reason="TARGET_CHANGED")
            return None
        if live is None:
            live = live_cells(s)
        # The forward probe can reach beyond the alignment point and hit a
        # jamb. Once a complete line through the throat fits from here,
        # cut the corner of the waypoint path, never the obstacle itself.
        if self.approach and np.linalg.norm(entry) < .56:
            angle = math.atan2(center[1],center[0])
            delta = wrap(angle-plan.normal)
            if abs(delta) < .72:
                direction = rot(angle)[:,0]
                reach = (plan.depth+tail_radius(delta)+.035)/math.cos(delta)
                end = center + reach*direction
                direct = replace(plan,points=np.array([np.zeros(2),center,end]),heading=angle)
                # Do not replace a valid alignment line with a marginal
                # shortcut that a single raster shift could invalidate.
                prefer = max(PASSAGE,min(plan.width-.04,PASSAGE+2*D))
                direct_path = remaining(s,direct,False)
                width = clearance(s,direct_path,live)
                # An offset entry can steer away from both the opening and
                # the person. Do not demand extra width for a checked shortcut.
                entry_y, center_y, target_y = s.relative(np.array([entry,center,person]))[:,1]
                opposite = entry_y*target_y < 0 and entry_y*center_y <= 0
                if opposite and abs(wrap(angle-s.yaw)) <= .23 and width >= PASSAGE:
                    from as2_agent.navigation.lattice50 import sweep
                    if sweep(s,direct_path,True,rear_ground=False) == "CLEAR":
                        prefer = PASSAGE
                        info["direct68"] = True
                if width >= prefer:
                    self.world = replace(direct,points=direct.points @ s.R.T + pose[:2])
                    plan, axis, exit_point = direct,direction,end
                    self.approach = False
                    info.update(waypoints_m=s.relative(direct.points).round(3).tolist(),
                                heading_rad=round(wrap(angle-s.yaw),4))
        path = remaining(s,plan,self.approach)
        if clearance(s,path,live) < PASSAGE:
            self.reset()
            info.update(state="PASSAGE_RECOVERY",reason="ROUTE_CHANGED")
            return None
        info.update(state="PASSAGE_ALIGN" if self.approach or center @ normal > L
                    else "PASSAGE_CROSSING")
        if self.approach:
            look = entry
        else:
            # Look along the centre line, not at a person who has already turned.
            look = center + axis*(min(.55,float(exit_point @ axis))-center @ axis)
        return wrap(math.atan2(look[1],look[0])-s.yaw), live


def lost_line(s, center, normal, depth, heading):
    """Fit one straight crossing from the measured pose, including the turn.

    The previous door supplies geometry only. Accept no old free cells or
    commands. Near the throat use the fixed heading, even after passing center.
    """
    from as2_agent.navigation.tune63 import BYPASS_LIMIT, BYPASS_PROBE
    from as2_agent.navigation.lattice50 import dense, sweep

    ahead = float(center @ rot(normal)[:,0])
    live = live_cells(s)
    angles = [heading]
    if ahead > L:
        angles.insert(0, math.atan2(center[1],center[0]))
    for angle in angles:
        incidence = wrap(angle-normal)
        turn = wrap(angle-s.yaw)
        if abs(incidence) > .72 or abs(turn) > 1.18:
            continue
        length = (ahead+depth+tail_radius(incidence)+.035)/math.cos(incidence)
        if not 0 < length <= BYPASS_LIMIT:
            continue
        end = rot(angle)[:,0]*max(BYPASS_PROBE,length)
        path = dense(np.array([[0.,0.,s.yaw],[0.,0.,s.yaw+turn],[*end,s.yaw+turn]]))
        if (clearance(s,path,live) >= PASSAGE
                and sweep(s,path,True,rear_ground=False) == "CLEAR"):
            return turn, length
    return None


def steering(error, previous, travel=.56):
    """Pure-pursuit curvature and nearby alternatives, in order of preference."""
    k = round(float(np.clip(2.*math.sin(error)/travel,-1.6,1.6)),3)
    prior = float(previous[1]/previous[0]) if previous[0] > .04 else 0.
    return list(dict.fromkeys((k, .5*k, 0., prior)))
