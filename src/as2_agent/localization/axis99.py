"""Disambiguate one weak translation in a stationary GLIM burst."""
import math

import numpy as np
from scipy.spatial import cKDTree

from as2_agent.localization import fine99
from as2_agent.localization import lidar86
from as2_agent.localization import map86
from as2_agent.localization import view99


def unit(deg):
    a=math.radians(deg)
    return np.array([math.cos(a),math.sin(a)])


def aligned(deg,other):
    return abs(math.cos(math.radians(deg-other)))>=math.cos(math.radians(20))


def single_axis(angles):
    """Map-frame axis, modulo 180 degrees. Reject chains spanning several axes."""
    if not angles or any(not aligned(a,b) for i,a in enumerate(angles) for b in angles[:i]):
        return None
    z=np.mean(np.exp(2j*np.deg2rad(angles)))
    return round(float(np.rad2deg(np.angle(z))/2),2)%180


def profile(poses):
    """Scatter of repeated optima, not an estimate of absolute pose error.

    Report gaps above 4 cm as subgroups. Only a gap beyond the consensus
    radius or incompatible headings establishes separate hypotheses here.
    """
    p=np.asarray(poses,float)
    xy=p[:,:2]
    cov=np.cov(xy.T)
    values,v=np.linalg.eigh(cov)
    sd=np.sqrt(np.maximum(values,0))
    along=np.sort(xy@v[:,1])
    gaps=np.diff(along)
    edges=np.r_[0,np.flatnonzero(gaps>.04)+1,len(p)]
    yaw=np.unwrap(p[:,2])
    angle=math.degrees(math.atan2(v[1,1],v[0,1]))%180
    return dict(count=len(p),cov_m2=cov.tolist(),std_m=sd[::-1].round(5).tolist(),
                pca_deg=round(angle,2)%180 if sd[1]>.01 and sd[1]>2*sd[0] else None,
                groups=np.diff(edges).tolist(),max_gap_m=round(float(gaps.max()),5),
                separate=bool(gaps.max()>.15 or np.ptp(yaw)>math.radians(5)))


def weak_angles(info,yaw):
    """Check every competitive shift, including the opposite end of the axis."""
    return [yaw+k*math.pi/12 for k,s in enumerate(info.get("shift_scores",()))
            if info["score"]-s<.10]


def nominate(rows,coarse,detail):
    """Choose an observed fine pose to query the camera. This is not a fix."""
    checks=[max((c for c in r.get("checks",()) if "margin" in c),
                key=lambda c:c["score"],default=None) for r in rows]
    detail["fine_best99"]=[{k:c[k] for k in ("pose","score","margin")} if c else None
                            for c in checks]
    if any(q is None for q in coarse) or any(c is None for c in checks):
        return None
    axis=fine99.axis_review(rows,[],[],mixed=True)
    if axis is None:
        return None
    p=np.array([c["pose"] for c in checks])
    # Medoid. Never interpolate between separate laser hypotheses.
    q=p[np.argmin(np.linalg.norm(p[:,None,:2]-p[None,:,:2],axis=2).sum(1))]
    if any(not map86.close(q,r) for r in coarse):
        return None
    if any(c["margin"]<=0 or any(not aligned(axis["axis_deg"],math.degrees(a))
            for a in weak_angles(c,c["pose"][2])) for c in checks):
        return None
    scatter=profile(coarse)
    if scatter["separate"]:
        return None
    detail.update(axis99=axis,coarse_scatter99=scatter,proposal99=q.tolist(),
                  heights99=[r["height_m"] for r in rows])
    return q.copy()


def visual_fix(pose,deg,report):
    """Only change the coordinate along the weak axis. Never change yaw."""
    if report["status"]!="SUPPORT":
        return None
    rows=report["frames"]
    if any(r.get("pnp_split") for r in rows):
        return None
    fits=[r.get("pnp") if r.get("support") else None for r in rows]
    pnp,ids=view99.majority(fits)
    if pnp is None or any(not map86.close(fits[i],pose) for i in ids):
        return None
    axis=unit(deg)
    corrected=pose.copy()
    corrected[:2]+=axis*np.median([(np.asarray(fits[i][:2])-pose[:2])@axis for i in ids])
    return corrected


def transverse(tree,world,deg,angles):
    """Test surfaces facing along the weak axis, selected before map scoring."""
    if len(world)<40:
        return dict(ok=False,reason="SPARSE")
    distances,ids=cKDTree(world).query(world,k=12)
    h=world[ids]
    h-=h.mean(axis=1,keepdims=True)
    try:
        e,v=np.linalg.eigh(h.transpose(0,2,1)@h/12)
    except np.linalg.LinAlgError:
        return dict(ok=False,reason="NORMALS")
    planar=(distances[:,-1]<.36)&(e[:,0]<.15*e[:,1])&(e[:,1]>.0016)
    patch=world[planar&(np.abs(v[:,:2,0]@unit(deg))>.60)]
    cells=len(np.unique(np.floor(patch[:,:2]/.30),axis=0))
    info=dict(points=len(patch),cells=cells,ok=False)
    if len(patch)<40 or cells<6 or np.ptp(patch,axis=0).max()<1.:
        return dict(info,reason="SMALL_PATCH")
    def score(delta):
        d=tree.query(patch+delta,distance_upper_bound=.15)[0]
        return float(np.exp(-.5*(d/.05)**2).mean())
    base=score(0.)
    shifted=max(score([.25*math.cos(a),.25*math.sin(a),0.]) for a in angles)
    return dict(info,score=base,margin=base-shifted,ok=base>=.50 and base-shifted>=.10)


def common_checks(tree,scans,pose,detail):
    """Worker only. No raw scans or per-point data go into the report."""
    if len(scans)!=3 or any(np.array_equal(scans[i],scans[j],equal_nan=True)
                            for i in range(3) for j in range(i)):
        return [],"DUPLICATE_SCAN"
    checks=[]
    for raw,height,coarse,best in zip(scans,detail["heights99"],detail["coarse99"],detail["fine_best99"]):
        if not map86.close(coarse["pose"],pose) or not map86.close(best["pose"],pose):
            return [],"OUTSIDE_CONSENSUS"
        _,test=fine99.split_scan(lidar86.cloud(raw,radius=lidar86.EXT_RADIUS),height)
        world=map86.world_points(test,pose)
        check=fine99.evaluate(tree,world,pose[2])
        if check.get("margin",0)<=0:
            return [],check["reason"]
        checks.append((world,check,weak_angles(check,pose[2])))
    return (checks,None) if len(checks)==3 else ([],"INCOMPLETE")


def axis_evidence(tree,checks,deg,pca,visual):
    probes=[deg]
    if deg is not None and pca is not None and aligned(deg,pca):
        probes.append(pca)
    extra=[math.radians(a)+sign for a in probes if a is not None for sign in (0.,math.pi)]
    evidence=[]
    for world,check,angles in checks:
        if check["accepted"]:
            evidence.append(dict(ok=True,reason="MATCH",margin=check["margin"]))
            continue
        if deg is None or not angles or any(not aligned(deg,math.degrees(a)) for a in angles):
            return False,evidence+[dict(ok=False,reason="MULTIPLE_AXES",margin=check["margin"])]
        # Check both signs, even if the whole scan separates one of them.
        patch=transverse(tree,world,deg,angles+extra)
        evidence.append(dict(patch,full_margin=check["margin"]))
        if patch.get("margin",1.)<=0:
            return False,evidence
    return len(evidence)==3 and (visual or sum(e["ok"] for e in evidence)>=2),evidence


def verify(tree,scans,pose,detail,visual):
    """Rescore the common pose on the points withheld from each ICP fit."""
    checks,reason=common_checks(tree,scans,pose,detail)
    if reason:
        return False,[dict(ok=False,reason=reason)]
    return axis_evidence(tree,checks,detail["axis99"]["axis_deg"],
                         detail["coarse_scatter99"]["pca_deg"],visual)


def fine_anchor(tree,scans,pose,detail,vision):
    """Certify a stationary absolute prior before the fresh scan's axis is known."""
    if detail["coarse_scatter99"]["separate"]:
        return dict(ok=False,reason="SPLIT_COARSE")
    checks,reason=common_checks(tree,scans,pose,detail)
    if reason:
        return dict(ok=False,reason=reason)
    angles=[math.degrees(a) for _,_,weak in checks for a in weak]
    deg=single_axis(angles)
    if angles and deg is None:
        return dict(ok=False,reason="MULTIPLE_AXES")
    # Three individually strong fits can still slide at their common position.
    # A coherent camera measurement may corroborate that coordinate, never
    # move a verified fine consensus to a different point.
    camera=visual_fix(pose,deg,vision) if deg is not None else None
    supported=camera is not None and math.dist(camera[:2],pose[:2])<=.04
    ok,evidence=axis_evidence(tree,checks,deg,detail["coarse_scatter99"]["pca_deg"],supported)
    source="FINE_3" if deg is None else ("PNP" if supported else "TRANSVERSE")
    return dict(ok=ok,axis_deg=deg,source=source,checks=evidence)
