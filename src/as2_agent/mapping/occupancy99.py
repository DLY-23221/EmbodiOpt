"""Level a flat indoor candidate at the first scan, deskew once, integrate observed rays."""
from collections import Counter
import hashlib
import math
import struct

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from as2_agent.localization import map86
from depth43 import TL, parameters
from place47 import atomic
from as2_agent.mapping import replay99
from as2_agent.mapping import sync99
from wire43 import save

# Positive returns in the offline navigation map. The drop threshold and
# live obstacle detector are independent of this height.
LOW_MIN_M=.10


def floor_transform(p):
    # Robust initial plane, in the level-oriented laser frame (not in raw Hesai axes).
    q=p[(p[:,0]>.52)&(p[:,0]<2.8)&(abs(p[:,1])<1.25)&(abs(p[:,2]+.39)<.13),:3]
    m=np.ones(len(q),bool)
    for eps in (.06,.035,.025,.025):
        if m.sum()<200 or min(np.ptp(q[m,:2],axis=0))<.55:
            raise ValueError('起点地面支持不足，保留轨迹，未生成二维地图')
        mat=np.column_stack((q[:,:2],np.ones(len(q))))
        fit=np.linalg.lstsq(mat[m],q[m,2],rcond=None)[0]
        m=abs(mat@fit-q[:,2])<eps
    normal=np.r_[-fit[:2],1.]
    normal/=np.linalg.norm(normal)
    height=-fit[2]*normal[2]
    if normal[2]<.98 or not .26<height<.56 or m.sum()<200:
        raise ValueError('首帧地面倾角或雷达高度异常')
    y=np.cross(normal,[1.,0.,0.])
    y/=np.linalg.norm(y)
    r=np.array([np.cross(y,normal),y,normal])
    return r,np.r_[(r@TL)[:2],height]


def correct(p,r0,t0,r1,t1,dt):
    """Interpolate each firing within adjacent poses. Never extrapolate over missing poses."""
    if dt<=0 or dt>.156 or p[:,3].min()<0 or p[:,3].max()>dt+.003:
        raise ValueError('点时间超出相邻雷达位姿区间')
    frac=np.clip(p[:,3:4].astype(float)/dt,0,1)
    w=Rotation.from_matrix(r0.T@r1).as_rotvec()
    rr=Rotation.from_rotvec(frac*w).apply(p[:,:3])
    return rr@r0.T+t0+frac*(t1-t0)


def project(floor,occ,res):
    """Observed ground votes only. Conservative projection of the full occupied voxel."""
    if len(occ):
        if not np.isfinite(occ).all() or not np.allclose(occ[:,3],.02):
            raise ValueError('三维占据分辨率异常')
        z=occ[:,2]
        blocked=occ[((z>=LOW_MIN_M)&(z<=.95))|(z<-.06)]
    else:
        blocked=occ
    hazard=set()
    structure=set()
    # Fine grid cells share the same corners as the OctoMap leaves.
    for x,y,z,s in blocked:
        if res==.02:
            k=(math.floor(x/res),math.floor(y/res))
            hazard.add(k)
            if z>.30:
                structure.add(k)
            continue
        # Do not thin a 2 cm occupied voxel at the coarser cell boundary.
        lo=np.floor((np.array([x,y])-s*.5+1e-6)/res+.5).astype(int)
        hi=np.floor((np.array([x,y])+s*.5-1e-6)/res+.5).astype(int)
        for i in range(lo[0],hi[0]+1):
            for j in range(lo[1],hi[1]+1):
                hazard.add((i,j))
                if z>.30:
                    structure.add((i,j))
    return np.asarray([[*k,0 if k in hazard else min(floor.get(k,0),255),
                        3 if k in structure else 0,int(k in hazard)]
                       for k in sorted(set(floor)|hazard)],dtype=np.int32).reshape(-1,5)


def raster(path,rows):
    xy=rows[:,:2]
    lo,hi=xy.min(0),xy.max(0)
    if (hi-lo).max()>4100:
        raise ValueError('范围超过室内地图上限')
    grid=np.full(tuple(hi-lo+1),-1,np.int8)
    grid[tuple((xy[rows[:,2]>=2]-lo).T)]=0
    grid[tuple((xy[rows[:,4]>0]-lo).T)]=100
    np.savez_compressed(path/'grid.npz',origin_index=lo,origin_center_m=(lo+.5)*.02,cell_m=.02,grid_xy=grid)
    img=np.full((*grid.shape,3),(50,45,37),np.uint8)
    img[grid==0]=(208,230,224)
    img[grid==100]=(54,118,228)
    if not cv2.imwrite(str(path/'grid.png'),img[::-1,::-1]):
        raise OSError('无法写入栅格预览')


def select_frames(traj):
    """Keep independent scans through stops, more frequently on turns."""
    last=None
    r=Rotation.from_quat(traj[:,4:])
    for i in range(len(traj)-1):
        if last is None or (traj[i,0]-traj[last,0]>=.48 or
                np.linalg.norm(traj[i,1:4]-traj[last,1:4])>=.06 or
                (r[last].inv()*r[i]).magnitude()>=.08):
            yield i
            last=i


def reference(dest,folder,cam,row,pose,frames):
    # Receipt pairing is for slow/still views only. It is never an odometry constraint.
    image_file=folder/'camera'/f"{cam['seq']:09d}.jpg"
    if not image_file.exists():
        return
    img=cv2.imread(str(image_file))
    if img is None or img.shape[:2]!=(1080,1920):
        return
    _,_,ch=sync99.packet(folder,row)
    raw=ch['laser_xyz']
    ref=map86.extract(img,raw)
    if len(ref['xyz'])<20:
        return
    i=len(frames)
    path=dest/f'ref_{i:04d}.npz'
    np.savez(path,desc=ref['desc'],xyz=map86.world_points(ref['xyz'],pose))
    sample=dest/f'scan99_{i:04d}.npz'
    np.savez(sample,raw=raw,pose4=pose)
    frames.append(dict(sample=i,pose=pose,odom=pose,features=len(ref['xyz']),scan_seq=row['seq'],
                       camera_seq=cam['seq'],delta_rx_ms=(cam['rx_ns']-row['rx_ns'])*1e-6,
                       sample_digest=hashlib.sha256(sample.read_bytes()).hexdigest(),
                       digest=hashlib.sha256(path.read_bytes()).hexdigest()))


def export(folder,dest,scans,traj,report):
    stamp=traj[:,0]
    ids=sync99.nearest([r['stamp_ns'] for r in scans],np.rint(stamp*1e9).astype(np.int64))
    if np.any(abs(stamp-[scans[i]['stamp_ns']*1e-9 for i in ids])>.002) or np.any(np.diff(ids)!=1):
        raise ValueError('雷达位姿和原始帧不一一对应')
    a,b=floor_transform(replay99.points(folder,scans[ids[0]]))
    rotations=Rotation.from_quat(traj[:,4:]).as_matrix()
    align=a@rotations[0].T
    r=align@rotations
    t=(traj[:,1:4]-traj[0,1:4])@align.T+b
    body=t-r@TL
    pose=np.column_stack((body[:,:2],np.arctan2(r[:,1,0],r[:,0,0])))
    np.savez(dest/'aligned.npz',stamp=stamp,rotations=r,origins=t,body_xy_yaw=pose,scan_indices=ids)
    cameras,_=sync99.rows(folder,'camera')
    cam_rx=[x['rx_ns'] for x in cameras]
    frames=[]
    floor={.02:Counter(),.05:Counter()}
    chosen=list(select_frames(traj))
    ground_error=[]
    def write(fp):
        for k,i in enumerate(chosen):
            if k%20==0:
                print('三维射线更新',k+1,'/',len(chosen),flush=True)
            row=scans[ids[i]]
            p=replay99.points(folder,row)
            dt=stamp[i+1]-stamp[i]
            xyz=correct(p,r[i],t[i],r[i+1],t[i+1],dt)
            raw=p[:,:3]@r[i].T+t[i]
            region=(np.abs(raw[:,2])<.09)&(np.linalg.norm(p[:,:2],axis=1)<3.)
            if region.sum()>100:
                ground_error.append(np.median(abs(np.column_stack([raw[region,2],xyz[region,2]])),axis=0))
            ground=xyz[abs(xyz[:,2])<.04,:2]
            for res,counter in floor.items():
                cells=np.unique(np.floor(ground/res+(0 if res==.02 else .5)).astype(np.int32),axis=0)
                counter.update(map(tuple,cells.tolist()))
            # Approximate the scan origin in the middle of each of 8 time slices.
            edges=np.searchsorted(p[:,3],np.linspace(0,p[-1,3],9))
            edges[-1]=len(p)
            fp.write(struct.pack("<I",8))
            for first,last in zip(edges,edges[1:]):
                if first==last:
                    fp.write(struct.pack("<I",0))
                    continue
                origin=t[i]+np.clip(.5*(p[first,3]+p[last-1,3])/dt,0,1)*(t[i+1]-t[i])
                fp.write(struct.pack('<I3f',last-first,*origin))
                fp.write(xyz[first:last].astype('<f4').tobytes())
            if (not cameras or np.linalg.norm(body[i+1]-body[i])/dt>.12 or
                    (Rotation.from_matrix(r[i].T@r[i+1]).magnitude()/dt)>.18):
                continue
            if frames and math.dist(pose[i,:2],frames[-1]['pose'][:2])<.20 and abs(
                    map86.wrap(pose[i,2]-frames[-1]['pose'][2]))<.20:
                continue
            j=sync99.nearest(cam_rx,np.array([row['rx_ns']]))[0]
            if abs(cam_rx[j]-row['rx_ns'])<=60_000_000:
                reference(dest,folder,cameras[j],row,pose[i].tolist(),frames)
        fp.write(struct.pack('<I',0))
    replay99.child(['octree',dest/'occupied'],dest,write)
    occ=np.fromfile(dest/'occupied.xyz',dtype='<f4').reshape(-1,4)
    dense=project(floor[.02],occ,.02)
    rows=project(floor[.05],occ,.05)
    if not len(dense) or not len(rows):
        raise ValueError('未生成有效地面和占据')
    metrics=map86.quality(rows)
    raster(dest,dense)
    atomic(dest/'current.npz',rows)
    from as2_agent.inspection import semantic85 as sem
    snap=sem._Snapshot(dest)
    snap.save(snap.data)
    sem.render(dest,dest/'zones.html')
    report.update(low_min_m=LOW_MIN_M,integrated_frames=len(chosen),reference_frames=len(frames),
                  no_trajectory=len(scans)-len(ids),unbracketed_last=1,
                  before_first_pose=int(ids[0]),after_last_pose=int(len(scans)-ids[-1]-1),quality=metrics,
                  revision=snap.revision,ground_normal_first=a[2].tolist(),lidar_height_m=float(b[2]),
                  median_abs_floor_m_before_after=np.median(ground_error,axis=0).tolist() if ground_error else None)
    save(dest/'mapping.json',report)
    if len(frames)>=2:
        save(dest/'survey.json',dict(version=86,source='GLIM99',revision=snap.revision,frames=frames,
             candidate_only=True,calibration=parameters(),**metrics))
    else:
        print('静止或低速的视觉参考不足两处，暂未生成重定位库。')
    print('参与射线更新',len(chosen),'帧，定位参考',len(frames),'帧，地图诊断',dest/'mapping.json')
