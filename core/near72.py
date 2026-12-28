"""Split near returns on measured side walls before 40 mm connectivity.

A reference is a diagnostic coordinate system only. It does not author a
wall, modify a measurement or mark free space. Detached samples go back
through range64.edge_groups with their original beam indices.
"""
import numpy as np
from scipy.spatial import cKDTree


def side_reference(points, frame):
    x,y,_,height,sign = points.T
    far = (x>=1250)&(x<=2550)&(abs(y)<=900)&(height>=200)&(sign>0)
    if far.sum()<300:
        return None
    xy = points[far,:3] @ frame[:,:2]
    # Give each section a vote, even if clutter in one section is very dense.
    bins = (x[far].astype(int)-1250)//100
    centres = np.array([np.median(xy[bins==j],axis=0)
                        for j in np.flatnonzero(np.bincount(bins)>=15)])
    if len(centres)<8:
        return None
    a,b = np.median(centres[:4],axis=0),np.median(centres[-4:],axis=0)
    v = b-a
    if v[0]<400:
        return None
    n = np.array([-v[1],v[0]])/np.linalg.norm(v)
    dist = xy@n
    keep = abs(dist-np.median(centres@n))<80
    if keep.mean()<.65:
        return None
    core = xy[keep]
    centred = core-core.mean(axis=0)
    xx,cross,_,yy = (centred.T@centred).ravel()
    theta = .5*np.arctan2(2*cross,xx-yy)
    n = np.array([-np.sin(theta),np.cos(theta)])
    offset = np.median(core@n)
    good = abs(xy@n-offset)<55
    if (abs(n[1])<.90 or not 320<=abs(offset)<=1200 or good.mean()<.65
            or np.ptp(xy[good,0])<700 or np.ptp(height[far][good])<180):
        return None
    return (frame[:,:2]@n)*np.sign(offset),abs(offset)


def upright(points):
    # A column with five consecutive height bands is a possible leg or post.
    # Overlapping windows keep a post straddling a voxel boundary intact.
    solid = np.zeros(len(points),bool)
    for shift in (0,8):
        xy = np.floor_divide(points[:,:2]+shift,16).astype(int)
        key = xy[:,0]*256+xy[:,1]
        level = np.floor_divide(points[:,3],30).astype(int)
        stride = np.ptp(level)+2
        vox = np.unique(key*stride+level-level.min())
        dense = vox[4:][vox[4:]-vox[:-4]==4]//stride
        if len(dense):
            solid |= np.isin(key,dense)
    return solid


def surfaces(points, *, tree=None):
    # Find a small sheet in any orientation, including a horizontal lip.
    # Require support along both tangent directions. A single scan streak
    # has only one. Keep the neighbours at the edges of a supported sheet.
    xyz = points[:,:3].astype(float) if tree is None else tree.data
    # A short part of a range ramp can look planar in a 1 cm neighbourhood.
    # Test the sheet over a wider patch before assigning it a footprint.
    solid = np.zeros(len(points),bool)
    # Subsample query centres only. All original measurements remain in
    # the index, including the ends of a thin shelf or handle.
    x,y,z = np.floor_divide(xyz,16).astype(int).T
    _,centres = np.unique((x*256+y)*256+z,return_index=True)
    if tree is None:
        tree=cKDTree(xyz)
    distances,ids = tree.query(xyz[centres],k=32,distance_upper_bound=35.)
    neighbours = ids[distances[:,-1]<35.]
    if len(neighbours):
        local = xyz[neighbours]
        local -= local.mean(axis=1,keepdims=True)
        values = np.linalg.eigvalsh(local.transpose(0,2,1)@local/32.)
        flat = (values[:,0]<=2.**2)&(values[:,1]>=5.**2)
        solid[neighbours[flat]] = True
        if solid.any():
            cells = np.rint(xyz[:,:2]/50.).astype(int)
            key = cells[:,0]*256+cells[:,1]
            solid |= np.isin(key,key[solid])
    return solid


def front_streak(points, rays):
    """Identify diffuse multi-depth returns without a side-wall reference.

    Measure angles before deskew, but test physical surfaces after deskew.
    The returned mask selects points for independent EDGE clustering only.
    """
    result = np.zeros(len(points),bool)
    if not rays or "laser_xyz" not in rays or "protected" not in rays:
        return result
    x,y,_,h,sign = points.T
    roi = (x>=355)&(x<=760)&(abs(y)<=225)&(sign>0)
    ids = np.flatnonzero(roi)
    # Bound nearest-neighbour work in dense scenes. No partial sampling.
    if not 60<=len(ids)<=3000:
        return result
    xyz = rays["laser_xyz"][ids]*1000.
    depth = np.linalg.norm(xyz,axis=1)
    if not np.isfinite(depth).all() or depth.min()<30:
        return result
    unit = xyz/depth[:,None]
    # Several *distinct* depths within a narrow cone. Two returns on
    # opposite sides of a door jamb are insufficient.
    d,idx = cKDTree(unit).query(unit,k=16,distance_upper_bound=.055)
    ranges = np.where(idx<len(ids),depth[np.minimum(idx,len(ids)-1)],np.nan)
    lo,hi = np.nanmin(ranges,axis=1),np.nanmax(ranges,axis=1)
    middle = (ranges>lo[:,None]+32)&(ranges<hi[:,None]-32)
    p = points[ids]
    valid = ~rays["protected"][ids] & (p[:,3]>=160)
    seed = valid & (hi-lo>=90) & middle.any(axis=1) & (d[:,5]<.055)
    if seed.sum()<12 or np.ptp(p[seed,0])<95:
        return result
    # Require a local cloud of discontinuities, not a single ray or
    # an isolated hit next to an unrelated streak.
    coords = p[:,:3].astype(float)
    near = cKDTree(coords[seed]).query(coords,k=3,distance_upper_bound=48)[0]
    take = valid & (near[:,2]<48) & (p[:,0]<=665) & (abs(p[:,1])<=155)
    if not take.any():
        return result
    # Veto posts, sheets and even sparse local planar or linear structure.
    # In particular a real pole can sit inside a fan of mixed returns.
    tree = cKDTree(coords)
    solid = surfaces(p,tree=tree)
    dist,neighbors = tree.query(coords,k=12,distance_upper_bound=32)
    patches = neighbors[dist[:,-1]<32]
    if len(patches):
        local = coords[patches]
        local -= local.mean(axis=1,keepdims=True)
        values = np.linalg.eigvalsh(local.transpose(0,2,1)@local/12.)
        planar = (values[:,0]<=1.5**2)&(values[:,2]>=5.**2)
        solid[patches[planar]] = True
    # A range ramp can itself fit a plane when observed edge-on. Only
    # reconsider a thin stripe with actual depth jumps and no transverse
    # extent. A crosswise bar or a nearby vertical support vetoes this.
    narrow = np.flatnonzero(take & solid & seed)
    if len(narrow):
        dist,nb = tree.query(coords[narrow],k=32,distance_upper_bound=35)
        delta = xyz[np.minimum(nb,len(ids)-1)] - xyz[narrow,None]
        along = np.einsum("ijk,ik->ij",delta,unit[narrow])
        transverse = np.einsum("ijk,ijk->ij",delta,delta)-along**2
        stripe = ((dist[:,11]<35)&(np.where(dist<35,transverse,0.).max(axis=1)<18**2)
                  &(np.where(dist<35,abs(along),0.).max(axis=1)>18))
        solid[narrow[stripe]] = False
    result[ids[take & ~solid & ~upright(p)]] = True
    return result


def separate(points, rays, frame, edge, audit):
    added = np.zeros(len(points),bool)
    if (len(points)<1200 or rays is None or edge.sum()<12
            or any(k not in rays for k in ("ring","laser_xyz","intensity","protected"))):
        return added
    ref = side_reference(points,frame)
    if ref is None:
        return added
    n,off = ref
    x,y,_,h,sign = points.T
    delta = off-points[:,:3]@n
    # Verify real vertical backing in every 10 cm section toward the sensor.
    # Stop at a doorway or occlusion. No extrapolation into unsupported gaps.
    band = (x>=300)&(x<1500)&(sign>0)&(abs(delta)<=55)
    sections = np.clip(x.astype(int)//100-3,0,11)
    lo,hi = np.full(12,np.inf),np.full(12,-np.inf)
    np.minimum.at(lo,sections[band],h[band])
    np.maximum.at(hi,sections[band],h[band])
    support = (hi-lo>=170)&(np.bincount(sections[band],minlength=12)>=30)
    backed = np.logical_and.accumulate(support[::-1])[::-1]
    if not backed[:9].any():
        return added
    possible = ((x>=330)&(x<=1200)&(abs(y)<=1000)&(y*n[1]>0)&(sign>0)
                &(delta>=115)&(delta<np.minimum(off,550))&backed[sections])
    ids = np.flatnonzero(possible & ~rays["protected"])
    if len(ids)<50 or len(ids)>5000:
        return added
    seed = edge[ids]
    if seed.sum()<12 or len(np.unique(rays["ring"][ids[seed]]))<5:
        return added
    # Require a spatially extended fan with an observed depth discontinuity
    # across several distinct beams. Low reflectivity alone is insufficient.
    p = points[ids]
    if np.ptp(p[seed,0])<100 or np.ptp(delta[ids[seed]])<90:
        return added
    strength = rays["intensity"][ids]
    wall = np.median(rays["intensity"][band & backed[sections] & (x<=1200)])
    if not (np.isfinite(wall) and wall>0 and np.median(strength) < .65*wall):
        return added
    close = cKDTree(p[seed,:3]).query(p[:,:3],distance_upper_bound=90)[0]<90
    take = close & ~seed & (strength>=0) & (strength<.8*wall)
    if not take.any():
        return added
    take &= ~upright(p) & ~surfaces(p)
    added[ids[take]] = True
    audit["near72"] = dict(normal_xyz=n.round(6).tolist(), offset_mm=round(float(off),1),
                           backed_from_mm=300+100*int(np.flatnonzero(backed)[0]),
                           candidates=len(ids), seeds=int(seed.sum()), separated=int(take.sum()))
    return added
