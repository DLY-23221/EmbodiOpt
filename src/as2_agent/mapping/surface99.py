"""Offline, multi-view assessment of low returns on a 2 cm GLIM grid.

Only the diagnostic copy can change. Occupied structure, negative evidence
and unobserved cells are never inferred free by a lack of Strict32 matches.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from as2_agent.mapping import occupancy99
from as2_agent.mapping import sync99
from core16 import POSITIVE_MIN
from depth43 import TL
from path6 import floor_plane
from wire43 import save

CELL=.02
NEAR=1.
FAR=1.5
BASELINE=.15
MIN_VIEWS=3


def _cells(xyz):
    return np.floor(np.asarray(xyz,dtype=np.float64)*50.).astype(np.int64)


def _columns(cells):
    # OctoMap keys are 16 bit per coordinate. Use a signed 64 bit intermediate.
    return cells[:,0]*65536+cells[:,1]


def _indices(keys,wanted):
    if not len(keys):
        return np.full(len(wanted),-1,dtype=int)
    idx=np.minimum(np.searchsorted(keys,wanted),len(keys)-1)
    return np.where(keys[idx]==wanted,idx,-1)


class Views:
    """Count scans once, also require a translation between observations."""
    def __init__(self,n):
        self.count=np.zeros(n,np.int32)
        self.first=np.zeros((n,2))
        self.moved=np.zeros(n,bool)

    def add(self,ids,origin):
        if not len(ids):
            return
        start=ids[self.count[ids]==0]
        self.first[start]=origin[:2]
        self.count[ids]+=1
        self.moved[ids]|=np.linalg.norm(self.first[ids]-origin[:2],axis=1)>=BASELINE

    def reset(self,ids):
        self.count[ids]=0
        self.moved[ids]=False

    def ready(self):
        return (self.count>=MIN_VIEWS)&self.moved


class Review:
    def __init__(self,occupied,*,low_min=occupancy99.LOW_MIN_M):
        if (occupied.ndim!=2 or occupied.shape[1]!=4 or not np.isfinite(occupied).all()
                or not np.allclose(occupied[:,3],CELL)):
            raise ValueError('需要完整的 2 cm 占据体素')
        z=occupied[:,2]
        fixed=(z<-.06)|((z>=POSITIVE_MIN)&(z<=.95))
        keys=_columns(_cells(occupied[:,:2]))
        self.fixed=np.unique(keys[fixed])
        self.low_min=low_min
        low=(z>=low_min)&(z<POSITIVE_MIN)&~np.isin(keys,self.fixed)
        vox=_cells(occupied[low,:3])
        self.keys=np.unique(_columns(vox)*16+vox[:,2])
        self.columns,self.inverse=np.unique(self.keys//16,return_inverse=True)
        self.inverse=self.inverse.ravel()
        n=len(self.keys)
        self.seen=np.zeros(n,bool)
        self.veto=np.zeros(len(self.columns),bool)
        self.floor=Views(len(self.columns))
        self.through=Views(n)
        self.later=Views(n)
        self.positions={}
        self.sensor_pairs=[]

    def sensor_hits(self,sensor,xyz):
        """Find repeated near-field patterns in the native sensor frame.

        One world location contributes at most once per sensor bin. No path
        samples are used as training labels or evidence of free space.
        """
        if not len(sensor):
            return
        # Input is within one metre of the origin. Use 2 cm sensor bins.
        bins=np.rint(sensor/CELL).astype(np.int64)
        code=(bins[:,0]*128+bins[:,1])*128+bins[:,2]
        samples=_cells(xyz)
        voxels=_indices(self.keys,_columns(samples)*16+samples[:,2])
        valid=voxels>=0
        if valid.any():
            self.sensor_pairs.append(np.column_stack((voxels[valid],code[valid])))
        for key,i in zip(*np.unique(code,return_index=True)):
            positions=self.positions.setdefault(key,[])
            if len(positions)>=4:
                continue
            x,y=xyz[i,:2]
            if all((x-a)**2+(y-b)**2>=.50**2 for a,b in positions):
                positions.append((x,y))

    def recurring(self):
        if not self.sensor_pairs:
            return np.zeros(len(self.keys),bool)
        vox,codes=np.concatenate(self.sensor_pairs).T
        repeated=np.array([k for k,locations in self.positions.items() if len(locations)>=4],
                          dtype=np.int64)
        support=np.bincount(vox[np.isin(codes,repeated)],minlength=len(self.keys))
        count=np.bincount(vox,minlength=len(self.keys))
        return (count>0)&(2*support>=count)

    def observe(self,xyz,origins,local_height):
        """One call per scan. For each ray use its own interpolated firing origin."""
        if not len(self.keys) or not len(xyz):
            return
        z=xyz[:,2]
        # Mark endpoints first, independent of whether a local ground fit succeeded.
        near=(z>=self.low_min)&(z<POSITIVE_MIN)
        samples=_cells(xyz[near])
        cols=_columns(samples)
        dst=_indices(self.keys,cols*16+samples[:,2])
        hit=np.unique(dst[dst>=0])
        self.seen[hit]=True
        self.later.reset(hit)
        distance=np.linalg.norm(xyz-origins,axis=1)
        local=local_height[near]
        keep=(distance[near]>=NEAR)|(local>=POSITIVE_MIN)|(local<-.09)|~np.isfinite(local)
        idx=_indices(self.columns,cols[keep])
        self.veto[idx[idx>=0]]=True
        # A remote floor observation and a ray through the *same height* are
        # separate requirements. Rays above a low object cannot clear it.
        floor=(abs(z)<.04)&(abs(local_height)<.05)&(distance>=FAR)
        if not floor.any():
            return
        p=xyz[floor]
        o=origins[floor]
        origin=o[0]
        floor_cols=_indices(self.columns,_columns(_cells(p)))
        self.floor.add(np.unique(floor_cols[floor_cols>=0]),origin)
        direction=p-o
        high=o[:,2]>.21
        if not high.any():
            return
        o=o[high]
        direction=direction[high]
        slope=direction[:,:2]/direction[:,2:3]
        crossed=[]
        for layer in range(round(self.low_min/CELL),round(POSITIVE_MIN/CELL)):
            at=o[:,:2]+slope*((layer+.5)*CELL-o[:,2:3])
            ix=_indices(self.keys,_columns(_cells(at))*16+layer)
            crossed.append(ix[ix>=0])
        # A simultaneous hit always wins, even if many other rays pass through.
        ids=np.setdiff1d(np.unique(np.concatenate(crossed)),hit,assume_unique=True)
        self.through.add(ids,origin)
        self.later.add(ids,origin)

    def masks(self):
        def all_layers(mask):
            return np.bincount(self.inverse[~mask],minlength=len(self.columns))==0
        evidence=self.floor.ready()&~self.veto&all_layers(self.seen&self.through.ready())
        recovered=evidence&all_layers(self.later.ready())
        conflict=evidence&~recovered
        # This label is strictly for the static layer. A last hit remains
        # blocking in the conservative candidate regardless of its source.
        return dict(recovered=recovered,conflict=conflict,
                    transient=conflict&all_layers(self.recurring()))

    def xy(self):
        x=(self.columns+32768)//65536
        return np.column_stack((x,self.columns-x*65536))


def evaluate(folder,scans,aligned,review):
    from strict32 import Strict32
    from path6 import indices, N
    from core16 import positive_candidates
    from terrain612 import finite_local

    stamp=aligned['stamp']
    r=aligned['rotations']
    t=aligned['origins']
    pose=aligned['body_xy_yaw']
    if (len(stamp)<2 or stamp.ndim!=1 or r.shape!=(len(stamp),3,3)
            or pose.shape!=(len(stamp),3) or t.shape!=pose.shape
            or not all(np.isfinite(a).all() for a in (stamp,r,t,pose))
            or np.any(np.diff(stamp)<=0) or not np.allclose(r@r.transpose(0,2,1),np.eye(3),atol=.0001)):
        raise ValueError('位姿序列无效')
    timestamps=np.array([s['stamp_ns'] for s in scans],np.int64)
    ids=sync99.nearest(timestamps,np.rint(stamp*1e9).astype(np.int64))
    if ((np.diff(ids)!=1).any() or np.max(abs(timestamps[ids]*1e-9-stamp))>.000002 or
            len({(scans[i]['publisher'],scans[i]['frame']) for i in ids})!=1):
        raise ValueError('轨迹与采集时间或雷达来源不一致')
    body=t-r@TL
    if not np.allclose(body[:,:2],pose[:,:2],atol=.0001):
        raise ValueError('机身位置与雷达轨迹不一致')
    twist=np.zeros_like(pose)
    intervals=np.diff(stamp)
    gap=(intervals>.156)|(intervals<.04)
    for block in np.split(np.arange(len(stamp)),np.flatnonzero(gap)+1):
        if len(block)<2:
            continue
        vel=np.gradient(body[block],stamp[block],axis=0)
        twist[block,:2]=np.einsum('ij,ijk->ik',vel,r[block])[:,:2]
        twist[block,2]=np.gradient(np.unwrap(pose[block,2]),stamp[block])
    tracker=Strict32(filter_body=True,corner_review=True)
    centers=(review.xy()+.5)*CELL
    stats=dict(processed=0,skipped_gaps=int(gap.sum()),no_local_floor=0,
               strict_frames=0,strict_drop_frames=0)
    for i,dt in enumerate(intervals):
        if i%200==0:
            print('室内栅格复核',i+1,'/',len(intervals),flush=True)
        if gap[i]:
            tracker.reset()
            continue
        row=scans[ids[i]]
        raw,offset,ch=sync99.packet(folder,row)
        sensor=raw-TL
        norm2=np.einsum('ij,ij->i',sensor,sensor)
        keep=(norm2>.45**2)&(norm2<12**2)&((abs(raw[:,0])>.42)|(abs(raw[:,1])>.25))
        p=np.column_stack((sensor[keep],offset[keep])).astype('<f4')
        if len(p)<500:
            raise ValueError('雷达点不足，无法复核')
        world=occupancy99.correct(p,r[i],t[i],r[i+1],t[i+1],dt)
        origins=t[i]+np.clip(p[:,3:4].astype(float)/dt,0,1)*(t[i+1]-t[i])
        rel=(world-body[i])@r[i]
        local=finite_local(rel)&finite_local(raw[keep])
        model=floor_plane(*rel[local].T)
        stats['processed']+=1
        if model is None:
            tracker.reset()
            stats['no_local_floor']+=1
            review.observe(world,origins,np.full(len(p),np.nan))
            continue
        plane,_=model
        x,y,z=rel.T
        height=z-(x*plane[0]+y*plane[1]+plane[2])
        review.observe(world,origins,height)
        near=(norm2[keep]<NEAR**2)&(world[:,2]>=review.low_min)&(world[:,2]<POSITIVE_MIN)
        review.sensor_hits(p[near,:3],world[near])
        # Reuse the follow detector as a veto. Geometry outside its window
        # remains available from OctoMap even during turns and broken streaks.
        visible=local&((abs(x)>.36)|(abs(y)>.189))
        up=positive_candidates(height,visible,np.zeros(len(rel),bool))[0]
        use=up|(visible&(height<-.09))
        points=np.column_stack((np.rint(rel[use]*1000),np.rint(height[use]*1000),
                                np.where(up[use],1,-1))).astype(np.int32)
        source=np.flatnonzero(keep)[use]
        rays=None
        if all(k in ch for k in ('laser_xyz','ring','intensity')):
            rays={k:ch[k][source] for k in ('laser_xyz','ring','intensity')}
            rays['protected']=np.zeros(len(source),bool)
        hard,drop,_=tracker.scan(points,row['seq'],stamp[i],row['stamp_ns'],twist[i],plane,
                                 rays=rays,pose=pose[i])
        if hard.any():
            stats['strict_frames']+=1
            stats['strict_drop_frames']+=int(drop.any())
            axes=r[i,:2,:2]+np.outer(r[i,:2,2],plane[:2])
            q=(centers-body[i,:2]-r[i,:2,2]*plane[2])@np.linalg.inv(axes).T
            ix=np.column_stack(indices(*q.T))
            valid=np.flatnonzero(((ix>=0)&(ix<N)).all(axis=1))
            review.veto[valid[hard[tuple(ix[valid].T)]]]=True
    return stats


def project(review,raw,lo):
    # Separate diagnostic product. A conflict with earlier rays remains
    # occupied. A later hit revokes clearance, regardless of the point count.
    candidate=raw.copy()
    pending=np.zeros_like(raw,dtype=bool)
    transient=np.zeros_like(raw,dtype=bool)
    ids=review.xy()-lo
    if len(ids) and ((ids<0).any() or (ids>=np.asarray(raw.shape)).any()
                     or not (raw[tuple(ids.T)]==100).all()):
        raise ValueError('原始占据与栅格不一致')
    flags=review.masks()
    candidate[tuple(ids[flags['recovered']].T)]=0
    pending[tuple(ids[flags['conflict']].T)]=True
    transient[tuple(ids[flags['transient']].T)]=True
    structure=candidate.copy()
    structure[transient]=0
    return candidate,pending,structure,transient


def review_grid(folder,dest):
    import tempfile
    scans,broken=sync99.rows(folder,'lidar')
    if broken or not scans:
        raise ValueError('原始雷达索引不完整')
    occupied=np.fromfile(dest/'occupied.xyz',dtype='<f4').reshape(-1,4)
    # Earlier exports were generated at 6 cm. Review those against their
    # own projection instead of silently reinterpreting the stored grid.
    low_min=json.loads((dest/'mapping.json').read_text()).get('low_min_m',.06)
    review=Review(occupied,low_min=low_min)
    with np.load(dest/'grid.npz',allow_pickle=False) as grid:
        raw=grid['grid_xy']
        lo=grid['origin_index']
        if (not np.isclose(float(grid['cell_m']),CELL) or raw.ndim!=2 or
                not np.isin(raw,[-1,0,100]).all() or lo.shape!=(2,) or
                not np.allclose(grid['origin_center_m'],(lo+.5)*CELL)):
            raise ValueError('需要原始 GLIM 2 cm 栅格')
    # Verify the whole occupied projection before any reclassification.
    projected=np.unique(_columns(np.argwhere(raw==100)+lo))
    if not np.array_equal(projected,np.union1d(review.fixed,review.columns)):
        raise ValueError('原始三维和二维占据不属于同一地图')
    with np.load(dest/'aligned.npz',allow_pickle=False) as aligned:
        stats=evaluate(folder,scans,aligned,review)
        route=np.unique(_cells(aligned['body_xy_yaw'][:,:2])-lo,axis=0)
    route=route[((route>=0)&(route<np.asarray(raw.shape))).all(axis=1)]
    improved,pending,structure,transient=project(review,raw,lo)
    stats.update(candidate_only=True,live=False,source=folder.name,
        fixed_columns=len(review.fixed),low_columns=len(review.columns),
        recovered=int(np.count_nonzero(improved!=raw)),pending=int(pending.sum()),
        route_cells=len(route),route_before=int((raw[tuple(route.T)]==100).sum()),
        route_after=int((improved[tuple(route.T)]==100).sum()),
        transient=int(transient.sum()),route_transient=int(transient[tuple(route.T)].sum()),
        route_structure=int((structure[tuple(route.T)]==100).sum()),
        route_pending=int(pending[tuple(route.T)].sum()))
    target=Path(tempfile.mkdtemp(dir=dest,prefix='surface_'))
    np.savez_compressed(target/'review.npz',candidate_xy=improved,conflict_xy=pending,
        structure_xy=structure,transient_xy=transient,recurring=review.recurring(),
        origin_index=lo,cell_m=CELL,columns=review.xy(),veto=review.veto,
        floor_frames=review.floor.count,voxel_to_column=review.inverse,voxel_z=review.keys%16,
        crossing_frames=review.through.count,after_last_hit=review.later.count)
    img=np.full((*raw.shape,3),(50,45,37),np.uint8)
    img[raw==0]=(208,230,224)
    img[raw==100]=(54,118,228)
    img[pending]=(55,199,245)
    img[transient]=(185,110,177)
    img[raw!=improved]=(179,177,28)
    if not cv2.imwrite(str(target/'review.png'),img[::-1,::-1]):
        raise OSError('无法写入复核图')
    img[structure==0]=(208,230,224)
    img[structure==100]=(54,118,228)
    if not cv2.imwrite(str(target/'structure.png'),img[::-1,::-1]):
        raise OSError('无法写入结构图')
    save(target/'review.json',stats)
    print('离线地面复核',stats,flush=True)
    print('复核图',target/'review.png','原始地图和实机配置保持不变。')
    print('固定结构层',target/'structure.png','仅供底图分析，不作为通行许可。')
    return target
