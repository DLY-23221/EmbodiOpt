"""Offline station trace overlays for the fine-grid editor. No DDS, motion or map writes."""
import json
from collections import Counter

import numpy as np

from as2_agent.mapping import navigation99 as nav
from as2_agent.navigation.grid50 import B, D, L, rot


def rear_cells(rows, pose, grid, lo):
    """Find atlas cell centres inside the rear strip, before local re-rasterization."""
    cells=rows[rows[:,4]>0,:2]
    relative=(cells*D-pose[:2])@rot(pose[2])
    x,y=relative.T
    result=[]
    for index in np.flatnonzero((x>=-.75)&(x<=-.35)&(abs(y)<=.29)):
        cell=cells[index]
        # Mirror navigation99.coarse's positive-area overlap, including edges
        # that straddle two planning cells. Negative map indices use floor.
        a=np.maximum(0,(cell*50-25)//20-lo)
        b=np.minimum(grid.shape,(cell*50+24)//20-lo+1)
        contributors=np.argwhere(grid[a[0]:b[0],a[1]:b[1]]==100)+a
        result.append(dict(xy=cell.tolist(),body=relative[index].tolist(),
                           ids=np.ravel_multi_index(contributors.T,grid.shape).tolist()))
    return sorted(result,key=lambda c:-c["body"][0])


def projected(points,pose):
    """Observation counts are per scan, even if two projected points share a cell."""
    xy=np.asarray(points,float).reshape(-1,2)@rot(pose[2]).T+np.asarray(pose[:2])/D
    return set(map(tuple,np.rint(xy).astype(int).tolist()))


def read(run,revision,seq):
    folder=run if (run/'trace.jsonl').is_file() else run/'report'
    mission=json.loads((folder/'summary.json').read_text()).get('mission78') or {}
    if mission.get('revision')!=revision:
        raise ValueError('实机记录与当前底图的版本不同，不能叠加')
    counts=(Counter(),Counter())
    trail=[]
    selected=None
    with (folder/'trace.jsonl').open() as stream:
        for line in stream:
            r=json.loads(line)
            pose=(r.get('mission78') or {}).get('pose85')
            if (not isinstance(pose,list) or len(pose)!=3 or not np.isfinite(pose).all()
                    or not r.get('path',{}).get('registered') or 'map17' not in r):
                continue
            evidence=r['path'].get('evidence19') or {}
            hits=evidence.get('confirmed',[])
            floor=r['map17'].get('floor50',[])
            for counter,points in zip(counts,(hits,floor)):
                counter.update(projected(points,pose))
            if not trail or np.linalg.norm(np.subtract(pose[:2],trail[-1]))>=.04:
                trail.append(pose[:2])
            if seq is None or r['seq']==seq:
                selected=dict(seq=r['seq'],pose=pose,seconds=round(r['t_s'],2),
                              phase=(r.get('seek57') or {}).get('phase',''),
                              edges=(r.get('nav50') or {}).get('edges',[]),
                              hits=hits,floor=floor)
    if selected is None:
        raise ValueError('该帧没有已定位、配准的巡检数据，请检查帧号')
    selected.update(trail=trail,station=mission.get('station'),run=folder.parent.name,
                    counts=[[*cell,counts[0][cell],counts[1][cell]]
                            for cell in sorted(counts[0].keys() | counts[1].keys())])
    return selected


def overlay(folder,run,seq,revision,grid,lo,kinds):
    from as2_agent.inspection import semantic85
    data=read(run,revision,seq)
    stations=semantic85._Snapshot(folder,revision).data['stations'].copy()
    if (folder/'home99.json').exists():
        home=json.loads((folder/'home99.json').read_text())
        if home.get('revision')==revision:
            stations['HOME']=home['pose']
    rows=nav.coarse(grid,lo,(kinds&nav.WALL)>0)
    data.update(stations=stations,half=[L,B],rear=rear_cells(rows,data['pose'],grid,lo))
    return data
