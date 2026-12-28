"""Archive-only odometry continuity checks. Never supply live floor or clearance."""

import math
import numpy as np
from scipy.spatial import cKDTree
from place47 import rot, CELL


def structure(diag, pose):
    # Current returns only. A pending observation can corroborate a coordinate
    # frame but can never vote as a confirmed obstacle or as free ground.
    cells = {tuple(cell) for group in (diag.get("evidence19") or {}).get("clusters",())
             if group.get("sign")==1 and group.get("kind42") in ("WALL","BULK","BRANCH","POLE")
             for cell in group.get("cells",()) if 9<=cell[0]<=50 and abs(cell[1])<=50}
    local = np.asarray(sorted(cells),float).reshape(-1,2)
    return local @ rot(pose[2]).T + pose[:2]/CELL


def coverage(a,b):
    if not len(a) or not len(b):
        return 0.,0,0.
    d,j = cKDTree(b).query(a,distance_upper_bound=1.7)
    ok = np.isfinite(d)
    distinct = len(np.unique(j[ok]))
    spread = np.linalg.eigvalsh(np.cov(a[ok].T))[0] if distinct>=3 else 0.
    return float(ok.mean()),distinct,float(spread)


def boundary76(before, after, delta, chain=None):
    """Only a documented state interruption may span multiple empty epochs."""
    meta = after["map47"]
    cause = meta.get("reset")
    if chain is not None:
        valid = (len(chain) == delta and chain and chain[0] in ("STATE_GAP","TIME_GAP")
                 and all(v in ("STATE_GAP","TIME_GAP","STATE_CLOCK") for v in chain))
    else:
        valid = (meta.get("gap76") == delta and cause in ("STATE_GAP","TIME_GAP","STATE_CLOCK"))
    if delta > 1 and valid:
        check = dict(after, map47=dict(meta,reset="STATE_GAP"))
        return dict(archive_join(before,check), gap_epochs=delta)
    if delta != 1:
        return dict(joined=False, reason="EPOCH_GAP", reset=cause)
    return archive_join(before, after)


def archive_join(before,after):
    """Verify the reported transform, without estimating a new one from the gap."""
    why = after["map47"].get("reset")
    report = dict(reset=why, joined=False, reason="DISCONTINUITY")
    if why not in ("TIME_GAP","STATE_GAP"):
        return report
    for d in (before,after):
        if not d.get("registered") or not d.get("scan_ns") or not d.get("state_t"):
            return report
    dt = after["state_t"]-before["state_t"]
    dn = (after["scan_ns"]-before["scan_ns"])*1e-9
    if not (.04<=dt<=5.5 and .04<=dn<=5.5 and abs(dt-dn)<=.075):
        return report
    a,b = (np.asarray(d.get("odom30"),float) for d in (before,after))
    if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite([a,b]).all():
        return report
    delta = b[:2]-a[:2]
    shift = float(np.linalg.norm(delta))
    yaw = abs(math.remainder(b[2]-a[2],math.tau))
    report.update(seconds=round(dt,3), shift_m=round(shift,4), yaw_rad=round(yaw,4))
    if shift>.27 or yaw>.22:
        return report
    x,y = structure(before,a),structure(after,b)
    stats = [coverage(x,y),coverage(y,x)]
    overlap,distinct,spread = (min(v) for v in zip(*stats))
    report.update(overlap=round(overlap,3),distinct=distinct,reason="NO_OVERLAP")
    if dt>.65 or dn>.65:
        # Require well-distributed independent structure on both sides.
        # A stationary pair in a featureless corridor is not enough.
        if overlap>=.70 and distinct>=36 and spread>=9:
            report.update(joined=True,reason="STRUCTURE")
        return report
    if overlap<.5 or distinct<12 or yaw>.07:
        return report
    velocities = []
    for d,pose in ((before,a),(after,b)):
        q = d.get("short31") or {}
        if q.get("t")!=d["state_t"] or not .06<=q.get("window_s",0)<=.15:
            return report
        net = np.asarray(q.get("net",())[:2],float)
        if net.shape!=(2,) or not np.isfinite(net).all():
            return report
        velocities.append(rot(pose[2]) @ net)
    error = float(np.linalg.norm(delta-.5*dt*(velocities[0]+velocities[1])))
    report.update(error_m=round(error,4),reason="MOTION_MISMATCH")
    if error<=.035:
        report.update(joined=True,reason="MOTION_AND_STRUCTURE")
    return report
