"""Offline candidate evaluation, never installs a map or sends a control request."""
import json
import math
import numpy as np

from as2_agent.inspection import semantic85 as sem
from as2_agent.inspection.pose85 import evaluate_loc
from wire43 import save


def widths(jambs,grid,lo):
    from as2_agent.inspection.portal98 import basis
    center,tangent,normal,width=basis(jambs)
    # Nine slices over +/-20 cm. Out-of-bounds, unknown and occupied cells break runs.
    n=math.floor(width/.02+1e-8)
    out=[]
    for k in range(-4,5):
        p=center+normal*(.05*k)+np.outer((np.arange(n)-(n-1)/2)*.02,tangent)
        q=np.floor(p/.02).astype(int)-lo
        inside=((q>=0)&(q<grid.shape)).all(axis=1)
        valid=np.zeros(n,bool)
        valid[inside]=grid[tuple(q[inside].T)]==0
        blocked=np.flatnonzero(~np.r_[False,valid,False])
        out.append(round(.02*int((np.diff(blocked)-1).max()),3))
    return out


def doorway(folder,snap,targets,door):
    from as2_agent.inspection.portal98 import basis,throat,crossing
    room=snap.data['zones']['MEETING']
    if not room['door']:
        return dict(reason='MISSING_JAMBS')
    jambs=np.array(room['door'])
    center,_,normal,width=basis(jambs)
    if not sem.in_room(snap.data,center+normal*.10):
        jambs=jambs[::-1]
    with np.load(folder/'grid.npz',allow_pickle=False) as f:
        if float(f['cell_m'])!=.02:
            raise ValueError('细栅格分辨率不符')
        fine=widths(jambs,f['grid_xy'],f['origin_index'])
    result=dict(width_m=float(width),observed_2cm_m=fine,
                observed_5cm_m=[round(k*.05,3) for k in throat(snap,jambs)])
    if door!='OPEN':
        return dict(result,reason='DOOR_NOT_CONFIRMED_OPEN')
    if not targets:
        return dict(result,reason='SEATS_REQUIRED')
    seats=np.array(targets,float).reshape(2,2)
    if not np.isfinite(seats).all() or not all(sem.in_room(snap.data,p) for p in seats) or math.dist(*seats)<.50:
        raise ValueError('需标明会议室内两个不同的座位区域')
    path=crossing(snap.navigation_floor(),snap.lo,jambs,seats,door=door)
    return dict(result,reason='COARSE_CANDIDATE' if path else 'NO_PASSAGE',proposed=path)


def validate(folder,trials,targets,door='UNKNOWN'):
    meta=json.loads((folder/'mapping.json').read_text())
    if meta.get('candidate_only') is not True or not meta.get('revision'):
        raise ValueError('需要未发布的 GLIM 候选图')
    snap=sem._Snapshot(folder,meta['revision'])
    data=snap.data
    missing=[k for k,z in data['zones'].items() if not z['polygon']]
    stops=[k+'-C' for k in sem.ZONES]+['MEETING-L','MEETING-R']
    absent=[s for s in stops if s not in data['stations']]
    legs={}
    for a,b in zip(stops,stops[1:]):
        if a in absent or b in absent:
            continue
        if b in ('MEETING-L','MEETING-R') and door!='OPEN':
            continue
        try:
            route=sem.plan(folder,data['stations'][a],data['stations'][b],expected_revision=snap.revision)
            legs[a+' / '+b]=dict(candidate_length_m=sum(math.dist(p,q) for p,q in zip(route,route[1:])))
        except ValueError as exc:
            legs[a+' / '+b]=dict(blocked=str(exc))
    location=(evaluate_loc(json.loads(trials.read_text()),snap.revision)
              if trials else dict(passed=False,reason='NO_MEASUREMENTS'))
    return dict(revision=snap.revision,candidate_only=True,live=False,missing_regions=missing,
                missing_stations=absent,route_checks=legs,location=location,
                doorway=doorway(folder,snap,targets,door))


def run(a):
    out=validate(a.folder,a.trials,a.seats,a.door)
    save(a.folder/'validation99.json',out)
    print('未标区域',out['missing_regions'],'未设观察点',out['missing_stations'])
    print('定位验收',out['location'],'门口',out['doorway']['reason'])
    print('只读结果',a.folder/'validation99.json')
    return 0
