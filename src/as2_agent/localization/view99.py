"""Stationary RGB + depth checks. Never return a position for steering."""
import math
from itertools import combinations
import cv2
import numpy as np
from as2_agent.localization import map86


def majority(poses):
    """Largest unambiguous, pairwise consistent group of 2/3 or 3/5 fixes."""
    valid=[i for i,p in enumerate(poses) if p is not None]
    for n in range(len(valid),max(1,len(poses)//2),-1):
        groups=[ids for ids in combinations(valid,n)
                if all(map86.close(poses[i],poses[j]) for i,j in combinations(ids,2))]
        if len(groups)>1:
            return None,()
        if groups:
            return map86.consensus([poses[i] for i in groups[0]]),groups[0]
    return None,()


def decode(frame,*,keep_rgb=False):
    image=cv2.imdecode(np.frombuffer(frame["jpeg"],np.uint8),cv2.IMREAD_COLOR)
    return map86.extract(image,frame["raw"],frame["excluded"],keep_rgb=keep_rgb)


def support(pose,world,uv,observed):
    """Check a supplied position, without treating a small patch as a PnP fix."""
    residual=np.linalg.norm(map86.world_points(observed,pose)-world,axis=1)
    pixels=uv[residual<.20]
    n=len(pixels)
    spread=(n>=max(12,.55*len(uv)) and np.ptp(pixels,axis=0).min()>=100 and
            cv2.contourArea(cv2.convexHull(pixels.astype(np.float32)))>=10000)
    return n,bool(spread)


def observe(refs,frames,*,propose=False):
    """Search the reference images without an initial laser pose. Keep pairs in this job only."""
    rows=[]
    seen=set()
    stamps=set()
    for frame in frames:
        jpeg=frame.get("jpeg")
        stamp=frame.get("stamp_ns")
        if not jpeg or jpeg in seen or (stamp is not None and stamp in stamps):
            continue
        seen.add(jpeg)
        stamps.add(stamp)
        try:
            query=decode(frame,keep_rgb=propose)
            hints={}
            pairs=[]
            estimates=[]
            for key,world,uv,observed in map86.correspondences(refs,query):
                if observed is None:
                    seed,_=map86.image_seed(world,uv)
                    if seed is not None:
                        hints[key]=seed
                    continue
                pairs.append((key,world,uv,observed))
                estimate,_=map86.solve(world,uv,observed)
                if estimate is not None:
                    estimates.append(estimate)
        except (cv2.error,ValueError,np.linalg.LinAlgError):
            continue
        split=any(not map86.close(a,b) for a,b in combinations(estimates,2))
        rows.append(dict(scan_ns=stamp,pairs=pairs,pnp_split=split,hints=hints,
                         pnp=estimates[0].tolist() if estimates and not split else None))
    return rows


def image_seeds(rows):
    """Repeatable RGB-only hypotheses can trigger ICP, never win a visual vote."""
    hints=[]
    for key in sorted({k for row in rows for k in row["hints"]}):
        q,ids=majority([row["hints"].get(key) for row in rows])
        if q is not None:
            hints.append(dict(keyframe=key,pose=q.tolist(),images=len(ids)))
    return hints


def compare(row,pose,other):
    primary=alternate=0
    first=second=False
    best=None
    for key,world,uv,observed in row["pairs"]:
        n,ok=support(pose,world,uv,observed)
        if n>primary:
            primary,best=n,key
        first |= ok
        if other is not None:
            n,ok=support(other,world,uv,observed)
            alternate=max(alternate,n)
            second |= ok
    return dict(primary=primary,other=alternate,keyframe=best,support=first,
                pnp_split=row["pnp_split"],competing=second,pnp=row["pnp"])


def distinguish(observations,places,diag):
    """Only resolve distant aliases. Never use image features to break a local slide."""
    votes=[0]*len(places)
    competing=[0]*len(places)
    diag["support"]=[]
    for row in observations:
        scores=[compare(row,q,None) for q in places]
        diag["support"].append([s["primary"] for s in scores])
        for i,s in enumerate(scores):
            rivals=scores[:i]+scores[i+1:]
            if any(r["support"] or r["primary"]>=12 for r in rivals):
                competing[i]+=1
            if (not row["pnp_split"] and s["support"] and
                    all(s["primary"]>=3*r["primary"] for r in rivals)):
                votes[i]+=1
    diag["votes"]=votes
    winners=[i for i,n in enumerate(votes) if n>=2 and competing[i]<2 and
             all(i==j or math.dist(places[i][:2],p[:2])>=1. for j,p in enumerate(places))]
    return winners[0] if len(winners)==1 else None


def review(refs,frames,pose,other,*,observations=None):
    if pose is None:
        return dict(status="NO_LIDAR")
    if observations is None:
        observations=observe(refs,frames)
    rows=[dict(compare(row,pose,other),scan_ns=row["scan_ns"]) for row in observations]
    votes=max(2,len(frames)//2+1)
    pnp,ids=majority([row["pnp"] for row in rows])
    # A missing PnP solution says nothing against an otherwise unique laser
    # fix. Only repeated, coherent evidence of a different place can veto it.
    if len(ids)>=votes and (math.dist(pose[:2],pnp[:2])>.50 or
            abs(map86.wrap(pose[2]-pnp[2]))>math.radians(15)):
        status="SENSOR_CONFLICT"
    elif sum(row["competing"] or row["other"]>=12 for row in rows)>=votes:
        status="AMBIGUOUS"
    elif sum(row["support"] and row["primary"]>=3*row["other"] for row in rows)>=votes:
        status="SUPPORT"
    else:
        status="WEAK"
    return dict(status=status,frames=rows)
