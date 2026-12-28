"""Measure protrusions toward the sensor within finite, gravity-aligned planes.

Units in this module are millimetres. No point is moved to a fitted surface.
"""
import numpy as np

HEIGHTS = (100, 200, 300, 400, 500, 600, 800)


def inward(xyz, plane):
    """Signed normal distance and membership in a finite wall's footprint."""
    n = np.asarray(plane["normal_xyz"], float)
    a,b = np.asarray(plane["ends_mm"], float)
    v = b-a
    span = v @ v
    s = (xyz-a) @ v
    offset = plane["offset_mm"]
    projection = xyz @ n
    return offset - projection, (s >= 0) & (s <= span) & (projection > 0) & (span > 0)


def profile(points, note, rings=None, protected=None):
    planes = note["geometry42"]["planes"]
    ids = sorted({g["plane42"] for g in note["clusters"]
                  if g["kind42"] == "WALL" and g["decision"] == "CONFIRMED"
                  and g["plane42"] is not None})
    ids = [i for i in ids if planes[i]["span_mm"] >= 500 and 300 <= planes[i]["offset_mm"] <= 1400]
    if not ids:
        return None
    allowed = {tuple(c) for g in note["clusters"] if g["kind42"] in ("BULK","BRANCH")
               and g["sign"] > 0 and g["decision"] == "CONFIRMED"
               and not g.get("protect") and not g.get("soft") for c in g["cells"]
               if 0 < c[0] <= 24 and abs(c[1]) <= 18}
    if not allowed:
        return None
    sel = np.flatnonzero((points[:,4]>0) & (points[:,0]>0) & (points[:,0]<=1225)
                         & (abs(points[:,1])<=925))
    pts = points[sel]
    cells = np.rint(pts[:,:2]/50.).astype(int)
    mask = np.zeros((26,39),bool)
    mask[tuple((np.asarray(list(allowed))+[0,19]).T)] = True
    selected = mask[cells[:,0],cells[:,1]+19]
    sel,pts,cells = sel[selected],pts[selected],cells[selected]
    if not len(sel):
        return None
    residual = np.full(len(pts), np.inf)
    for i in ids:
        delta,within = inward(pts[:,:3], planes[i])
        # Associate with the closest surface, including the second corner face.
        use = within & (abs(delta) < abs(residual))
        residual[use] = delta[use]
    inside = (residual >= 50) & (residual <= 550)
    if not inside.any():
        return None
    layers = np.bincount(np.searchsorted(HEIGHTS, pts[inside,3], side="right"), minlength=8)
    codes = cells[:,0]*100+cells[:,1]
    patches = []
    for key in np.unique(codes[inside]):
        idx = np.flatnonzero(codes == key)
        if not inside[idx].all():
            continue
        rows = sel[idx]
        h = pts[idx,3]
        count = len(np.unique(rings[rows])) if rings is not None else 0
        # Extended, mixed and protected features keep the full obstacle model.
        eligible = (len(idx) <= 64 and np.ptp(h) < 120
                    and not (protected is not None and protected[rows].any()))
        patches.append(dict(cell=cells[idx[0]].tolist(), points=len(idx), rings=count,
                            height_mm=[int(h.min()),int(h.max())], inward_mm=int(residual[idx].max()),
                            review=bool(eligible)))
    return dict(height_counts=layers.tolist(), max_mm=int(residual[inside].max()), patches=patches)
