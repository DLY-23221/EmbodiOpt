"""Optional, offline-only local LiDAR trajectory check for short calibration takes."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solveh_banded
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from as2_agent.mapping import replay99
from as2_agent.mapping import sync99


def _planes(points):
    tree=cKDTree(points)
    neighbors=points[tree.query(points,k=15)[1]]
    neighbors-=neighbors.mean(1,keepdims=True)
    values,vectors=np.linalg.eigh(neighbors.transpose(0,2,1)@neighbors)
    good=(values[:,0]<.09*values[:,1])&(values[:,1]>.025*values[:,2])
    return tree,good,vectors[:,:,0]


def _poses(tr):
    return CubicSpline(tr[:,0],np.column_stack([tr[:,1:4],Rotation.from_quat(tr[:,4:]).as_rotvec()]))


def _world(spline,stamp,points):
    p=spline(stamp+points[:,3])
    return Rotation.from_rotvec(p[:,3:]).apply(points[:,:3])+p[:,:3]


def _update(tr,clouds,planes):
    # Linearize the motion of each return with respect to its two adjacent
    # pose knots. The normal matrix has only 11 subdiagonals.
    spline=_poses(tr)
    tree,good,norm=planes
    band=np.zeros((12,6*len(tr)))
    band[0]=3.
    rhs=np.zeros(band.shape[1])
    row,col=np.tril_indices(12)
    for i,points in enumerate(clouds):
        xyz=_world(spline,tr[i,0],points)
        d,idx=tree.query(xyz,distance_upper_bound=.12)
        keep=(d<.12)&good[np.minimum(idx,tree.n-1)]
        if keep.mean()<.25:
            return None,'LOW_OVERLAP'
        q=xyz[keep]
        k=idx[keep]
        n=norm[k]
        residual=np.sum((q-tree.data[k])*n,axis=1)
        weight=1/np.sqrt(1+(residual/.024)**2)
        jac=np.column_stack([n,np.cross(q,n)])*weight[:,None]
        spectrum=np.linalg.eigvalsh(jac.T@jac)
        if spectrum[0]<1e-5*spectrum[-1]:
            return None,'WEAK_GEOMETRY'
        u=points[keep,3:4]/(tr[i+1,0]-tr[i,0])
        j=np.column_stack([jac*(1-u),jac*u])
        band[row-col,6*i+col]+=(j.T@j)[row,col]
        rhs[6*i:6*i+12]-=j.T@(residual*weight)
    step=solveh_banded(band,rhs,lower=True).reshape(-1,6)
    dr=Rotation.from_rotvec(step[:,3:])
    updated=tr.copy()
    updated[:,1:4]=dr.apply(tr[:,1:4])+step[:,:3]
    updated[:,4:]=(dr*Rotation.from_quat(tr[:,4:])).as_quat()
    return updated,None


def _check(tr,unused,tree,anchor):
    # Identical withheld indices, including misses. The reference scan itself
    # is excluded. These are internal consistency checks, not a second survey.
    spline=_poses(tr)
    errors=[]
    for i,points in enumerate(unused):
        if i==anchor:
            continue
        d=tree.query(_world(spline,tr[i,0],points),distance_upper_bound=.12)[0]
        errors.append(np.median(np.minimum(d,.12)))
    return np.array(errors)*1000


def refine(folder,scans,tr):
    """Register against an initial low-motion view without a closure constraint."""
    tr=replay99.trajectory(tr)
    t=tr[:,0]
    rot=Rotation.from_quat(tr[:,4:])
    info=dict(verified=False)
    def skip(why):
        return None,dict(info,status=why)
    if len(t)<12 or len(t)>1200 or t[-1]-t[0]>120:
        return skip('NEED_SHORT_CAPTURE')
    if np.linalg.norm(np.diff(rot.as_rotvec(),axis=0),axis=1).max()>.6:
        return skip('ROTATION_DISCONTINUITY')
    if np.linalg.norm(tr[:,1:4]-tr[0,1:4],axis=1).max()>1.5:
        return skip('OUTSIDE_LOCAL_VIEW')
    ids=sync99.nearest([s['stamp_ns'] for s in scans],np.rint(t*1e9).astype(np.int64))
    if np.any(np.diff(ids)!=1) or np.max(abs(t-[scans[i]['stamp_ns']*1e-9 for i in ids]))>.002:
        return skip('SCAN_MISMATCH')
    # A low-motion observation is a local geometric reference only. It can
    # occur anywhere in the opening seconds and need not recur at the end.
    anchor=None
    for i in range(min(len(tr)-5,50)):
        if (np.max(np.linalg.norm(tr[i:i+6,1:4]-tr[i,1:4],axis=1))<.02 and
                np.max((rot[i].inv()*rot[i:i+6]).magnitude())<.01):
            anchor=i
            break
    if anchor is None:
        return skip('NO_STILL_REFERENCE')
    reference=scans[ids[anchor]]
    base=replay99.points(folder,reference)[:,:3]
    planes=_planes(rot[anchor].apply(base)+tr[anchor,1:4])
    rng=np.random.default_rng(42)
    clouds,unused=[],[]
    for i,scan_idx in enumerate(ids[:-1]):
        p=replay99.points(folder,scans[scan_idx])
        limit=t[i+1]-t[i]
        if p[:,3].min()<0 or p[:,3].max()>limit+.003:
            return skip('INVALID_FIRING_TIME')
        use=p[p[:,3]<=limit,:4]
        if len(use)<500:
            return skip('SPARSE_SCAN')
        split=min(4200,len(use)*4//5)
        sample=use[rng.choice(len(use),min(len(use),split+1000),replace=False)].astype(float)
        clouds.append(sample[:split])
        unused.append(sample[split:])
    info.update(reference_seq=reference['seq'],held_out_points=sum(
        len(p) for i,p in enumerate(unused) if i!=anchor))
    fitted=tr
    for _ in range(6):
        fitted,why=_update(fitted,clouds,planes)
        if why:
            return skip(why)
        if (np.max(np.linalg.norm(fitted[:,1:4]-tr[:,1:4],axis=1))>.12 or
                np.max((rot.inv()*Rotation.from_quat(fitted[:,4:])).magnitude())>.10):
            return skip('LARGE_CORRECTION')
    before,after=(_check(x,unused,planes[0],anchor) for x in (tr,fitted))
    info.update(held_out_before_mm=float(np.median(before)),held_out_after_mm=float(np.median(after)),
                improved_frames=int(np.sum(after<before)),frames=len(before))
    if np.median(after)>=np.median(before) or np.median(before-after)<=0:
        return skip('NO_HELD_OUT_GAIN')
    return fitted,dict(info,status='RELATIVE_ONLY')
