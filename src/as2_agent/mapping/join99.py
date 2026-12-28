"""Recover one coincident LiDAR/IMU dropout offline. Never synthesize an IMU sample."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from depth43 import TL
from as2_agent.mapping import fullmap99 as fm
from wire43 import save


def interruptions(records,shift):
    prev=None
    gaps=[]
    for sample in records:
        if prev is not None:
            delta=sample['tick']-prev['tick']
            if delta<0 or sample['publisher']!=prev['publisher']:
                return []
            if delta>30:
                gaps.append((prev['tick']*.001+shift,sample['tick']*.001+shift))
        prev=sample
    return gaps


def cuts(scans,gaps):
    # Keep both adjoining scans intact, including the 100 ms firing interval.
    times=np.array([s['stamp_ns']*1e-9 for s in scans])
    if not len(times) or np.any(np.diff(times)<=0):
        return []
    positions=set()
    for lo,hi in gaps:
        if hi<times[0] or lo>times[-1]+.1:
            continue
        j=int(np.searchsorted(times,lo))
        if not 0<j<len(times) or not .155<times[j]-times[j-1]<=.500000001:
            return []
        if lo<times[j-1]+.1 or hi>times[j]:
            return []
        positions.add(j)
    return sorted(positions)


def split(folder,scans,shift):
    pos=folder/'imu.jsonl'
    if not pos.is_file():
        return None
    with pos.open() as fp:
        cut=cuts(scans,interruptions(map(json.loads,fp),shift))
    if len(cut)==1 and 60<=cut[0]<=len(scans)-60:
        return cut[0]
    return None


def consensus(bridge,holdout):
    """Estimate a rigid join from gap views only. All usable return checks must agree."""
    fit=[p for p in bridge if p['usable']]
    test=[p for p in holdout if p['usable']]
    if len(fit)<3 or len(test)<2:
        return None
    candidates=np.array([p['transform'] for p in fit])
    result=np.eye(4)
    result[:3,:3]=Rotation.from_matrix(candidates[:,:3,:3]).mean().as_matrix()
    result[:3,3]=np.median(candidates[:,:3,3],axis=0)
    for p in fit+test:
        other=np.array(p['transform'])
        # Compare the same body centre, not a difference between distant world origins.
        error=(result-other)@np.r_[p['anchor'],1.]
        angle=Rotation.from_matrix(result[:3,:3].T@other[:3,:3]).magnitude()
        p.update(after_xy_m=float(np.linalg.norm(error[:2])),after_z_m=float(error[2]),
                 after_deg=float(np.rad2deg(angle)))
    if not all(fm.agrees(p) for p in fit+test):
        return None
    return result


def combine(a,b,t):
    r=t[:3,:3]
    m={k:np.concatenate((a[k],b[k])) for k in ('stamp','scan_seq')}
    if np.any(np.diff(m['stamp'])<=0) or np.any(np.diff(m['scan_seq'])<=0):
        raise ValueError('跨段时间或帧号不连续')
    m['gap_after_index']=np.flatnonzero((np.diff(m['stamp'])>.155)|(np.diff(m['scan_seq'])!=1))
    for k in ('origins','before_xyz','after_xyz'):
        m[k]=np.vstack((a[k],b[k]@r.T+t[:3,3]))
    rot=m['rotations']=np.concatenate((a['rotations'],r@b['rotations']))
    m['body_xy_yaw']=np.column_stack((m['after_xyz'][:,:2],np.arctan2(rot[:,1,0],rot[:,0,0])))
    return m


def pose(a,i):
    p=np.eye(4)
    p[:3,:3]=a['rotations'][i]
    p[:3,3]=a['origins'][i]
    return p


def measure(folder,scans,a,b,i,j,yaw=None):
    # Never deskew between segments. The two knots must both exist in one segment.
    ia,ib=int(a['scan_seq'][i]),int(b['scan_seq'][j])
    result=dict(seq=[ia,ib],usable=False)
    def points(data,k,seq):
        raw=fm.replay99.points(folder,scans[seq-1])
        rel=np.linalg.inv(pose(data,k))@pose(data,k+1)
        return fm.occupancy99.correct(raw,np.eye(3),np.zeros(3),rel[:3,:3],rel[:3,3],
                                      data['stamp'][k+1]-data['stamp'][k])
    for data,k in ((a,i),(b,j)):
        if not 0<data['stamp'][k+1]-data['stamp'][k]<=.155:
            return dict(result,reason='MISSING_BRACKET')
    initial=None
    if yaw is not None:
        if ia not in yaw or ib not in yaw:
            return dict(result,reason='NO_HEADING')
        angle=yaw[ib]-yaw[ia]
        rot=Rotation.from_euler('z',angle).as_matrix()
        initial=(rot,rot@TL-TL)
    result.update(fm.register(points(a,i,ia),points(b,j,ib),initial))
    if not result['usable']:
        return result
    move=np.eye(4)
    move[:3,:3]=result['rotation']
    move[:3,3]=result['translation']
    transform=pose(a,i)@move@np.linalg.inv(pose(b,j))
    result.update(transform=transform.tolist(),anchor=b['after_xyz'][j].tolist())
    return result


def headings(folder,scans,shift,seqs):
    # LowState orientation gives only a yaw seed. No gyro integration through lost data.
    targets=sorted(((scans[q-1]['stamp_ns']*1e-9-shift)*1000,q) for q in seqs)
    result={}
    with (folder/'imu.jsonl').open() as fp:
        for item in map(json.loads,fp):
            while targets and item['tick']>=targets[0][0]:
                tick,q=targets.pop(0)
                if item['tick']-tick<10 and item.get('rpy') and np.isfinite(item['rpy'][2]):
                    result[q]=item['rpy'][2]
            if not targets:
                break
    return result


def export(out,folder,scans,parts,meta,t):
    data=combine(*[p[1] for p in parts],t)
    np.savez(out/'poses.npz',**data)
    cloud=[]
    for path,_,info in parts:
        n=info['points']
        p=path/'global.ply'
        with p.open('rb') as fp:
            if fp.readline()!=b'ply\n':
                raise ValueError('需要原始 GLIM 点云')
            for _ in range(12):
                if fp.readline()==b'end_header\n':
                    break
            if fp.tell()+n*12!=p.stat().st_size:
                raise ValueError('原始 GLIM 点云长度不符')
            cloud.append(np.memmap(p,dtype='<f4',mode='r',offset=fp.tell(),shape=(n,3)))
    def blocks():
        yield cloud[0]
        for i in range(0,len(cloud[1]),200000):
            yield cloud[1][i:i+200000]@t[:3,:3].T+t[:3,3]
    gaps=data['gap_after_index'].tolist()
    info=dict(graph=dict(num_submaps=sum(p[2]['graph']['num_submaps'] for p in parts)),
              loop_supported=True,gap_checks=gaps)
    rows=[scans[i-1] for i in data['scan_seq']]
    meta.update(fm.write_geometry(out,folder,rows,data['body_xy_yaw'],data['before_xyz'],
                data['after_xyz'],gaps,info,sum(map(len,cloud)),blocks()))
    meta.update(submaps=info['graph']['num_submaps'],trajectory_frames=len(rows),
                break_after_seq=data['scan_seq'][gaps].tolist(),
                restart_excluded=[int(parts[0][1]['scan_seq'][-1]+1),int(parts[1][1]['scan_seq'][0]-1)])


def join(folder,scans,paths,out,shift):
    parts=[]
    for path in paths:
        with np.load(path/'poses.npz',allow_pickle=False) as f:
            data=dict(f)
        info=json.loads((path/'loop.json').read_text())
        if (info['mode']!='imu' or not info['gaps_supported'] or len(data['stamp'])<30
                or info['alignment']['tick_to_lidar_seconds']!=shift):
            raise ValueError('需要同一候选外参的两段融合轨迹，段内断点需已复核')
        for seq,ts in zip(data['scan_seq'],data['stamp']):
            if not 1<=seq<=len(scans) or abs(scans[seq-1]['stamp_ns']*1e-9-ts)>.002:
                raise ValueError('轨迹与对应原包时间不符')
        parts.append((path,data,info))
    a,b=[p[1] for p in parts]
    if b['stamp'][0]-a['stamp'][-1]>2. or a['stamp'][-1]>=b['stamp'][0]:
        raise ValueError('两段缺少相邻的实测轨迹')
    out.mkdir(mode=0o700)
    seqs=[int(a['scan_seq'][-2-i]) for i in range(4)]+[int(b['scan_seq'][2*i]) for i in range(4)]
    yaw=headings(folder,scans,shift,seqs)
    bridge=[measure(folder,scans,a,b,-2-i,2*i,yaw) for i in range(4)]
    holdout=[measure(folder,scans,a,b,4+6*i,-3-6*i) for i in range(3)]
    t=consensus(bridge,holdout)
    meta=dict(candidate_only=True,calibration_verified=False,source=str(folder),
              parts=[str(p) for p in paths],bridge=bridge,return_checks=holdout,supported=False)
    save(out/'join.json',meta)
    if t is None:
        return meta
    export(out,folder,scans,parts,meta,t)
    meta.update(transform=t.tolist(),supported=True)
    save(out/'join.json',meta)
    return meta
