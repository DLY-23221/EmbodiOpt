"""Audit dense survey votes. Only later, independent evidence can retire a hit."""
import numpy as np
from scipy.spatial import cKDTree

from place47 import CELL


def observations(row,hazard):
    grid=row["map17"]
    data=row["survey86"]
    evidence=row["path"].get("evidence19") or {}
    drops=set(map(tuple,data.get("drops_full",grid.get("drops",()))))
    locked=drops|set(map(tuple,grid.get("weak",())))
    locked.update(tuple(p["cell"]) for p in evidence.get("wall70",{}).get("patches",()))
    raw=set()
    ordinary=set()
    for group in evidence.get("clusters",()):
        cells=set(map(tuple,group.get("cells",())))
        raw.update(cells)
        if group.get("sign",0)<0:
            drops.update(cells)
            locked.update(cells)
        elif group.get("decision")=="CONFIRMED":
            if group.get("kind42")=="BULK" and not group.get("protect") and group.get("sign")==1:
                ordinary.update(cells)
            else:
                locked.update(cells)
    # Old distant63 mixes weak returns, depressions and occupancy. Require
    # explicit source evidence and never infer ordinary occupancy from absence.
    if "drops_full" not in data:
        locked.update(map(tuple,grid.get("distant63",())))
    ordinary-=locked
    flags=np.array([2 if tuple(p) in drops else 0 if tuple(p) in ordinary else 1 for p in hazard],np.uint8)
    return flags,np.asarray(list(raw),np.int16).reshape(-1,2)


def audit(rows,tracks,paths,project):
    """Accumulate before saturation. All projected observations share the optimized frame."""
    n=len(rows)
    lo=rows[:,:2].min(0)
    span=np.ptp(rows[:,:2],axis=0)+1
    if max(span)>1600:
        raise ValueError("候选地图跨度过大")
    lookup=np.full(tuple(span),-1,np.int32)
    lookup[tuple((rows[:,:2]-lo).T)]=np.arange(n)
    floor,hits,first,last,clean,traverse,protected=np.zeros((7,n),np.int32)
    low=np.full((n,2),np.inf)
    high=-low
    # Never substitute observations in a different odometry segment for
    # the clearance of this one. Multiple segments with hits retain the veto.
    origin=np.full(n,-1,int)
    for segment,(t,path) in enumerate(zip(tracks,paths)):
        for rec,(g,_,h),(flags,candidates) in zip(path,t.layers,t.evidence):
            seq=int(rec[0])
            pose=rec[2:]
            def ids(points):
                return lookup[tuple((project(points,pose)-lo).T)]
            if len(h):
                idx=ids(h)
                np.maximum.at(protected,idx,flags)
                idx=np.unique(idx)
                protected[idx[(origin[idx]>=0)&(origin[idx]!=segment)&(protected[idx]==0)]]=1
                origin[idx]=segment
                first[idx[hits[idx]==0]]=seq
                hits[idx]+=1
                last[idx]=seq
                clean[idx]=0
                low[idx]=np.inf
                high[idx]=-np.inf
            if not len(g):
                continue
            idx=np.unique(ids(g))
            floor[idx]+=1
            idx=idx[(origin[idx]==segment)&(last[idx]<seq)&(protected[idx]==0)]
            if not len(idx):
                continue
            raw=project(np.vstack((candidates,h)),pose)
            if len(raw):
                # Pending returns in this or any adjacent cell interrupt the
                # direct-ground sequence, just as in the local costmap.
                near=cKDTree(raw).query(rows[idx,:2],p=np.inf,distance_upper_bound=1.1)[0]<=1
                conflict=idx[near]
                clean[conflict]=0
                low[conflict]=np.inf
                high[conflict]=-np.inf
                idx=idx[~near]
            clean[idx]+=1
            low[idx]=np.minimum(low[idx],pose[:2])
            high[idx]=np.maximum(high[idx],pose[:2])
        tree=cKDTree(path[:,2:4])
        watch=np.flatnonzero((origin==segment)&(protected==0))
        for idx,near in zip(watch,tree.query_ball_point(rows[watch,:2]*CELL,.13)):
            if near:
                traverse[idx]=int(path[max(near),0])
    struct=rows[:,3]>0
    eligible=(hits>0)&(protected==0)&~struct
    moved=np.max(high-low,axis=1)>=.20
    retired=eligible&(clean>=4)&moved&(traverse>last)
    rows[retired,4]=0
    # Diagnostic layer only. A transient with insufficient evidence still blocks.
    layer=np.full(n,"FLOOR",dtype="U12")
    layer[floor<2]="UNKNOWN"
    layer[hits>0]="PROTECTED"
    layer[eligible]="RECHECK"
    layer[retired]="HISTORY"
    layer[struct]="STRUCTURE"
    layer[protected==2]="DROP"
    return dict(xy=rows[:,:2].copy(),floor=floor,structure=rows[:,3].copy(),hits=hits,
                first=first,last=last,clean=clean,traverse=traverse,moved=moved,layer=layer)


def review(snap,evidence,paths):
    """Keep counts from the unsaturated input and identify the nearest veto."""
    from as2_agent.inspection.semantic85 import CLEARANCE
    from as2_agent.localization.bridges89 import bridges
    from scipy.ndimage import distance_transform_edt
    floor=snap.navigation_floor()
    distance=snap.distances()
    links=bridges(floor,snap.walls|snap.occupied,distance,CLEARANCE)
    channels=[line for a,edges in links.items() for b,line in edges.items() if a<b]
    narrow={cell for line in channels for cell in line}
    visited=np.unique(np.rint(np.vstack([p[:,2:4] for p in paths])/CELL).astype(int),axis=0)
    indices=distance_transform_edt(np.pad(floor,1),return_distances=False,return_indices=True)
    lookup={tuple(x):i for i,x in enumerate(evidence["xy"])}
    def record(xy):
        i=lookup.get(tuple(xy))
        if i is None:
            return [*xy.tolist(),"UNKNOWN",0,0,0,0,0,0,0,False]
        return [*xy.tolist(),str(evidence["layer"][i]),
                *(int(evidence[k][i]) for k in ("floor","structure","hits","first","last","clean","traverse")),
                bool(evidence["moved"][i])]
    marks=[]
    for xy in visited:
        q=tuple(xy-snap.lo)
        if not all(0<=a<b for a,b in zip(q,floor.shape)):
            marks.append([*xy.tolist(),"UNKNOWN",0,record(xy)])
            continue
        if distance[q]>=CLEARANCE:
            continue
        near=indices[:,q[0]+1,q[1]+1]-1+snap.lo
        kind="BRIDGE" if q in narrow else "MARGIN" if floor[q] else "BLOCK"
        marks.append([*xy.tolist(),kind,round(float(distance[q]),3),record(near)])
    tally={k:sum(a[2]==k for a in marks) for k in ("UNKNOWN","BLOCK","MARGIN","BRIDGE")}
    tally.update(total=len(visited),wide=len(visited)-len(marks),bridges=len(channels))
    return tally,dict(marks=marks,history=[record(x) for x in evidence["xy"][evidence["layer"]=="HISTORY"]],
                      channels=[(np.array(line)+snap.lo).tolist() for line in channels])
