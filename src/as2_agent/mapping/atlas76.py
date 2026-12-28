"""Registration of isolated submaps. These transforms never certify live ground."""
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from place47 import features, transform, similar


def fragments(folder):
    """Only complete, isolated observations from this named site, newest first."""
    for note in sorted(Path(folder).glob("*.json"), reverse=True):
        path = note.with_suffix(".npz")
        if path.stem == "current" or path.stem.endswith("_partial") or path.is_symlink():
            continue
        try:
            item = json.loads(note.read_text())
            if (isinstance(item, dict) and item.get("status") == "SEPARATE"
                    and item.get("version") == path.name and path.is_file()):
                yield path
        except (OSError, ValueError):
            continue


def compose(first, second):
    return np.r_[transform(first[:2],second),math.remainder(first[2]+second[2],2*math.pi)]


def register(base, rows, *, windows=12):
    """Find a transform from observed overlap, never extrapolate a single wall."""
    from as2_agent.navigation.maps57 import match60
    fixed, live = features(base), features(rows)
    info = dict(features=len(live), trials=0, matches=0)
    if min(len(live),len(fixed)) < 60:
        return None, dict(info,reason="TOO_FEW_FEATURES")
    tree = cKDTree(fixed)
    # Test the whole fragment when possible, then well-separated local windows.
    samples = []
    if np.ptp(live,axis=0).max() <= 96:
        samples.append(live)
    centers = np.unique(np.rint(live/48),axis=0)*48
    near = cKDTree(live)
    counts = near.query_ball_point(centers,47,p=np.inf,return_length=True)
    for index in np.argsort(-counts)[:windows]:
        if counts[index] < 60:
            break
        subset = live[(np.abs(live-centers[index])<48).all(axis=1)]
        if len(subset) != len(live):
            samples.append(subset)
    hits = []
    for q in samples:
        stats = {}
        tf = match60(fixed,q,stats)
        info["trials"] += 1
        if tf is None:
            continue
        info["matches"] += 1
        dist, ids = tree.query(transform(live,tf))
        mask = dist <= 1.7
        unique = len(np.unique(ids[mask]))
        if unique < 48 or np.linalg.eigvalsh(np.cov(live[mask].T))[0] < 16:
            continue
        hits.append((int(mask.sum()),unique,tf,stats["score"],q))
    if not hits:
        return None, dict(info,reason="NO_SPATIAL_SUPPORT")
    # Prefer a strong global fit over a crop that gained a single boundary
    # inlier by moving the origin. Check conflicting crops below either way.
    full_hits = [h for h in hits if len(h[4]) == len(live) and h[3] >= .70]
    count,distinct,tf,score,q = max(full_hits or hits,key=lambda h:(h[0],h[1],h[3]))
    info.update(inliers=count,distinct=distinct,score=score)
    if any(n >= .85*count and not similar(tf,t) for n,_,t,_,_ in hits):
        return None, dict(info,reason="CONFLICTING_WINDOWS")
    # A partial registration needs two different areas with compatible poses.
    full = len(q)==len(live) and score >= .70
    independent = any(similar(t,tf) and np.linalg.norm(s.mean(0)-q.mean(0)) >= 24
                      for _,_,t,_,s in hits)
    if not full and not independent:
        return None, dict(info,reason="UNCONFIRMED_WINDOW")
    return tf, dict(info,reason="FULL" if full else "CONSENSUS")
