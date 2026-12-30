"""Measured, independently checked steps to free a station turn."""
import math
from copy import copy
from types import SimpleNamespace

import numpy as np

from as2_agent.inspection.departure85 import MOVES
from as2_agent.inspection.pose85 import HOME_FACE_RADIUS_M, HOME_RADIUS_M
from as2_agent.navigation.grid50 import D, PASSAGE, rot, wrap
from as2_agent.navigation.lattice50 import corridor56, layers, sweep
from as2_agent.navigation.recovery57 import yaw_path
from as2_agent.inspection.semantic85 import project_fixed
from as2_agent.navigation.tune63 import REVERSE_SHORT_PROBE, reverse_reach


SHORT_RETREATS_M = (.05, .075, .10, .125, .15, .175)


class TurnRecovery:
    def __init__(self,reference):
        self.fixed=None
        if reference is not None and reference[2] is not None:
            # A visit can start inside its arrival radius, before A* ever runs.
            # Keep the full atlas even after the approach route is discarded.
            from as2_agent.mapping.navigation99 import coarse
            from place47 import CELL
            grid,lo=reference[2:4]
            rows=coarse(grid,lo,grid==100)
            self.fixed=rows[rows[:,4]>0,:2]*CELL
        self.reset()

    def reset(self):
        self.active=None
        self.used=set()
        self.retreat=None
        self.replan_outside=False
        self.reported=False

    def accept_motion(self,kind):
        # A transient veto keeps the same remaining distance. Once a
        # different motion passes review, that reverse origin is obsolete.
        if kind!="BACKUP" or self.active!="BACKUP":
            self.retreat=None

    @staticmethod
    def preview(scene,mode,length,angle,odom,destination,radius,*,allow_exit=False,aim=None,
                rank_clearance=False):
        delta=np.asarray(MOVES[mode][0])*length
        end=odom[:2]+rot(odom[2])@delta
        outside=np.linalg.norm(end-destination)>radius
        if outside and not allow_exit:
            return 'OUTSIDE_STATION'
        if aim is not None:
            angle=wrap(math.atan2(*(aim-end)[::-1])-odom[2])
        # Translation already needs the side strip or the mapped rear trail.
        # This is the complete *future* in-place rotation, with no translation.
        arc=yaw_path(scene,angle)
        arc[:,:2]+=rot(scene.yaw)@delta
        if sweep(scene,arc)!='CLEAR' or corridor56(scene,arc)<PASSAGE:
            return 'TURN_STILL_BLOCKED'
        if rank_clearance:
            # Turning changes which 5 cm cell receives the same return.
            # Prefer a pivot with one cell to spare, without vetoing a tight fit.
            for body,hits in layers(scene,arc):
                body.minimum=D
                if body.blocked(hits,PASSAGE/2):
                    return 'TIGHT'
        return 'REPLAN_OUTSIDE' if outside else 'CLEAR'

    @staticmethod
    def home_steps(odom,destination):
        """Rank fixed-heading corrections by progress toward the return area."""
        local=(destination-odom[:2])@rot(odom[2])
        choices={}
        for mode in ('BACKUP','LEFT','RIGHT'):
            axis,step,_=MOVES[mode]
            # A rear leg can be shortened. Avoid an outward side step even
            # when the final heading would have enough turning space.
            along=float(local@axis)
            length=min(along,step) if mode=='BACKUP' else step
            if along>0 and np.linalg.norm(local-np.asarray(axis)*length)<=HOME_FACE_RADIUS_M:
                choices[mode]=along
        return sorted(choices,key=choices.get,reverse=True)

    @classmethod
    def home_retreat(cls,scene,angle,odom,destination,radius,status,*,recenter=False):
        candidates=status['reverse_candidates']=[]
        fallback=None
        distances=[*SHORT_RETREATS_M,MOVES['BACKUP'][1]]
        if recenter:
            # Prefer the shortest leg back into the entry radius, leaving
            # room for the remaining turn. Never target the exact map point.
            axis=rot(odom[2])[:,0]
            distances.sort(key=lambda d:np.linalg.norm(odom[:2]-axis*d-destination)>HOME_RADIUS_M)
        for distance in distances:
            # Keep the stop allowance inside the same return area. The
            # standard short rear proof checks up to 22 cm, including braking.
            reach=reverse_reach(distance,REVERSE_SHORT_PROBE)
            stop=odom[:2]-rot(odom[2])[:,0]*reach
            if np.linalg.norm(stop-destination)>radius:
                result='OUTSIDE_STATION'
            else:
                result=cls.preview(scene,'BACKUP',distance,angle,odom,destination,radius,
                                   rank_clearance=True)
            candidates.append(dict(distance_m=distance,reach_m=reach,result=result))
            if result=='CLEAR':
                return distance
            if result=='TIGHT' and fallback is None:
                fallback=distance
        return fallback

    @staticmethod
    def front_contact(scene,angle):
        """Check that the current turn actually sweeps a forward obstacle."""
        for body,hits in layers(scene,yaw_path(scene,angle)):
            margins=body.margins(PASSAGE/2)
            near=body.near(hits,PASSAGE/2,margins)
            if len(near):
                contact=near[body.contacts(near,PASSAGE/2,margins)]
                if np.any(contact[:,0]*body.c[0,0]+contact[:,1]*body.s[0,0]>.12):
                    return True
        return False

    def step(self,planner,r,g,live,bound,pose,odom,diag,point,scan,radius,*,allow_exit=False,aim=None,
             entry_modes=None,entry_distances=None,home_steps=None):
        checks={}
        status=diag['turn_recovery85']=dict(checks=checks)
        diag['phase']='TURN_BLOCKED'
        if not self.active and np.linalg.norm(g.twist)>.04:
            status['waiting']='BRAKE'
            return None
        scene=project_fixed(bound,pose,self.fixed)
        # Prefer the shorter step away from the turn. The other side may
        # be the only way to free the trailing corner.
        sides=('RIGHT','LEFT') if diag['heading85']>0 else ('LEFT','RIGHT')
        options=entry_modes if entry_modes else (*sides,'BACKUP')
        if home_steps is not None:
            options=home_steps
            status['home_steps']=options
        for mode in ([self.active] if self.active else options):
            reverse=mode=='BACKUP'
            kind='BACKUP' if reverse else 'SIDESTEP'
            # Freeing a pivot and aligning a newly measured doorway are
            # different goals. Neither goal gets a retry per direction.
            entry_side=bool(entry_modes and not reverse)
            budget='DOOR_SIDESTEP' if entry_side else kind
            if not self.active:
                if budget in self.used:
                    checks[mode]='ALREADY_TRIED'
                    continue
                if reverse:
                    if not (r.get('back57') and r.get('trail58')) or live.reverse_hold63:
                        checks[mode]='REVERSE_DISABLED'
                        continue
                elif not r.get('side63') or not r.get('strips57',{}).get(mode.lower(),{}).get('raw_ok58'):
                    checks[mode]='SIDE_SCAN'
                    continue

            # Reuse the stationary-goal departure controller. The temporary
            # waypoint is the end of the probe, never the station or a new
            # commanded distance. SideStep/Retreat own the fixed odometry anchor.
            axis,step,reserve=MOVES[mode]
            reach=step+reserve
            waypoint=odom[:2]+rot(odom[2])@np.asarray(axis)*reach
            goal=SimpleNamespace(target=waypoint,range_m=reach,standoff=0.)
            attempt=copy(scene)
            attempt.departure85=mode
            if entry_side:
                # Shorten the measured leg only. The full side probe remains mandatory.
                step=(entry_distances or {}).get(mode,step)
                attempt.entry_side_m85=step
            if reverse and not allow_exit:
                attempt.short_probe85=True
            may_exit=allow_exit and reverse and self.fixed is not None
            def preview(length):
                angle=wrap(entry_modes[mode]-pose[2]) if entry_modes else diag['heading85']
                return self.preview(scene,mode,length,angle,odom,point.destination,radius,
                                    allow_exit=may_exit,aim=aim)

            # A clear turn may lie between a front jamb and a rear corner.
            # Find it before constructing the distance, speed and brake proof.
            if reverse and not self.active and self.retreat is None:
                if not allow_exit:
                    length=self.home_retreat(scene,diag['heading85'],odom,point.destination,radius,status,
                                             recenter=home_steps is not None)
                    if length is None:
                        results={c['result'] for c in status['reverse_candidates']}
                        checks[mode]=('TURN_STILL_BLOCKED' if 'TURN_STILL_BLOCKED' in results
                                      else 'OUTSIDE_STATION')
                        continue
                    attempt.reverse_limit85=length
                elif may_exit and preview(step)=='TURN_STILL_BLOCKED':
                    for distance in reversed(SHORT_RETREATS_M):
                        if preview(distance)!='TURN_STILL_BLOCKED':
                            attempt.reverse_limit85=distance
                            break
            if reverse and self.retreat is not None:
                origin,length,origin_seq=self.retreat
                status['origin_seq']=origin_seq
                dx,dy=(odom[:2]-origin[:2])@rot(origin[2])
                status['progress_m']=round(float(-dx),4)
                if dx>.035 or abs(dy)>.05 or abs(wrap(odom[2]-origin[2]))>.10:
                    checks[mode]='BACKUP_DEVIATION'
                    self.active=None
                    planner.reset_leg()
                    return None
                # If a strip was revoked, a fresh leg must check the rear
                # again. Account for actual travel including braking drift.
                if not self.active:
                    attempt.reverse_limit85=float(min(length,length+dx))
                    if attempt.reverse_limit85<.05:
                        checks[mode]='AT_REVERSE_LIMIT'
                        continue
            trial=dict(r,nav50={},mission78=dict(r['mission78'],confirmed=True,
                       range_m=reach,target_odom_m=waypoint.tolist(),
                       dock_odom_m=point.destination.tolist(),epoch=point.epoch))
            detail={}
            action=planner.approach(trial,g,live,odom,detail,goal,scan,scene=attempt)
            nav=trial['nav50']
            starting=not self.active
            if starting:
                ready=(nav['mode']=='PREPARE_BACKUP' and action and planner.local.back is not None
                       if reverse else nav['mode']=='PREPARE_SIDE' and planner.side.anchor is not None)
                if not ready:
                    reason=trial.get('rear58',{}).get('reason') if reverse else nav.get('side63',{}).get('reason')
                    if reason in (None,'SUPPORTED','CLEAR'):
                        reason=nav.get('attempt60',{}).get('phase',nav['mode'])
                    checks[mode]=reason
                    planner.reset_leg()
                    continue
                length=planner.local.back.length if reverse else step
                checks[mode]=preview(length)
                if reverse and not allow_exit:
                    # A restarted leg may have coasted or changed bearing.
                    stop=odom[:2]-rot(odom[2])[:,0]*attempt.probe58
                    status['brake_radius_m']=round(float(np.linalg.norm(stop-point.destination)),4)
                    if np.linalg.norm(stop-point.destination)>radius:
                        checks[mode]='OUTSIDE_STATION'
                # A future pivot is useful for choosing a shorter distance,
                # but a front obstruction can take several scans to clear.
                # Only the current rear strip has been verified.
                if (may_exit and checks[mode]=='TURN_STILL_BLOCKED'
                        and self.front_contact(scene,diag['heading85'])):
                    checks[mode]='REPLAN_AFTER_STEP'
                if checks[mode] not in ('CLEAR','REPLAN_OUTSIDE','REPLAN_AFTER_STEP'):
                    planner.reset_leg()
                    continue
                self.active=mode
                if reverse and self.retreat is None:
                    status['origin_seq']=r['seq']
                    self.retreat=odom.copy(),length,r['seq']
                status['distance_m']=length
                if entry_side:
                    direction='左' if mode=='LEFT' else '右'
                    print(f'门口对齐，准备向{direction}移 {length*100:.0f} 厘米，停稳后重新采三帧复核。',flush=True)
            status['direction']=mode
            status['mode']=nav['mode']
            if starting and home_steps is not None:
                direction={'BACKUP':'后退','LEFT':'左移','RIGHT':'右移'}[mode]
                print(f'返程转向后偏出范围，准备保持朝向{direction} {length*100:g} 厘米，再复核位置。',flush=True)
            if entry_side and 'side63' in nav:
                status['side63']=nav['side63'].copy()
                if nav['side63'].get('result')=='REACHED':
                    self.used.update((kind,budget))
                if (not starting and nav['mode']=='PREPARE_SIDE'
                        and planner.side.anchor is not None and nav['side63'].get('result')=='PAUSED'):
                    status['waiting']='SIDE_RECHECK'
                    r['nav50'].update(nav)
                    diag['phase']='ROUTE_PREPARE_SIDE'
                    return None
            if 'brake63' in nav:
                status['brake63']=nav['brake63']
            if nav.get('completed_leg67') is not None:
                r['nav50']['completed_leg67']=nav['completed_leg67']
                self.retreat=None
                # Reassess from the measured endpoint. Outside the photo
                # area, route around the obstruction before approaching again.
                if may_exit and np.linalg.norm(odom[:2]-point.destination)>radius:
                    self.replan_outside=True
                if not may_exit or self.replan_outside:
                    self.used.add(kind)
            if not starting and (not action or nav['mode']!=kind):
                # End this leg even when the strip was revoked. A new scan
                # must prove the actual final heading before a turn can start.
                self.active=None
                if reverse and nav['mode'] in ('BACKUP_BLOCKED','BACKUP_BRAKE'):
                    # Preserve the original endpoint during a transient veto.
                    # A new attempt needs standstill, odometry and a fresh strip.
                    if 'rear58' in trial:
                        r['rear58']=trial['rear58']
                        checks[mode]=trial['rear58']['reason']
                elif reverse and nav.get('completed_leg67') is None:
                    self.used.add(kind)
                planner.reset_leg()
                diag['phase']='STATION_REPLAN'
                return None
            if action and not reverse:
                self.used.add(budget)
            r['nav50'].update(nav)
            r['mission78'].update(trial['mission78'])
            if 'rear58' in trial:
                r['rear58']=trial['rear58']
            diag.update(detail)
            return action
        if home_steps is not None:
            print('返回区短步调整未通过检查',checks,flush=True)
        elif not self.reported:
            if entry_modes and set(entry_modes)=={'BACKUP'}:
                print('门口退让暂未通过后方复核',checks.get('BACKUP'),flush=True)
            else:
                print('到站转向受阻，保留任务。右移、左移、后退复核',
                      *[checks.get(d) for d in ('RIGHT','LEFT','BACKUP')],flush=True)
            self.reported=True
        return None
