"""Replay a single contiguous LiDAR segment in an isolated native GLIM process."""
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import uuid

import numpy as np
from scipy.spatial.transform import Rotation
from depth43 import TL,parameters
from wire43 import save
from as2_agent.mapping import sync99

BUILD=Path(__file__).resolve().parents[3]/'build/glim99'
ROS=BUILD/'root/opt/ros/humble'


def calibration(data):
    """Transform from IMU into the scan origin with axes parallel to AS2 base."""
    if data.get('verified') is not True:
        raise ValueError('尚未核验 IMU 外参和时间偏移')
    t=np.asarray(data.get('T_aligned_lidar_imu'),float)
    shift=float(data['tick_to_lidar_seconds'])
    if (t.shape!=(7,) or not np.isfinite(t).all() or abs(np.linalg.norm(t[3:])-1)>1e-5
            or not np.isfinite(shift) or np.linalg.norm(t[:3])>1.):
        raise ValueError('IMU 外参或时差无效')
    return t.tolist(),shift


def config(path,imu,*,indoor=False):
    # Upstream JSON allows // and block comments. Copy the complete config per run.
    shutil.copytree(ROS/'share/glim/config',path)
    mode='cpu' if imu else 'ct'
    update={
        'config':('global',dict(config_odometry=f'config_odometry_{mode}.json',
                 config_sub_mapping='config_sub_mapping_cpu.json',config_global_mapping='config_global_mapping_cpu.json')),
        'config_sensors':('sensors',dict(T_lidar_imu=imu[0] if imu else [0,0,0,0,0,0,1],
                 global_shutter_lidar=False,autoconf_perpoint_times=False)),
        'config_preprocess':('preprocess',dict(distance_near_thresh=.45,distance_far_thresh=12.,
                 random_downsample_target=9000)),
        'config_sub_mapping_cpu':('sub_mapping',dict(enable_imu=bool(imu),submap_downsample_resolution=.08,
                 keyframe_voxel_resolution=.15,max_num_keyframes=10)),
        'config_global_mapping_cpu':('global_mapping',dict(enable_imu=bool(imu),submap_voxel_resolution=.25))}
    if indoor:
        update['config_sub_mapping_cpu'][1].update(max_num_keyframes=8,
            max_keyframe_overlap=.8,enable_optimization=False)
        update['config_global_mapping_cpu'][1].update(submap_voxel_resolution=.10,
            randomsampling_rate=.5,submap_voxelmap_levels=2,submap_voxelmap_scaling_factor=2.)
    for name,(key,settings) in update.items():
        target=path/(name+'.json')
        data=json.loads(re.sub(r'/\*.*?\*/|//[^\n]*','',target.read_text(),flags=re.S))
        data[key].update(settings)
        save(target,data)


def trajectory(points):
    a=np.asarray(points,float)
    if (a.ndim!=2 or a.shape[1]!=8 or len(a)<2 or not np.isfinite(a).all()
            or (np.diff(a[:,0])<=0).any() or (np.abs(np.linalg.norm(a[:,4:],axis=1)-1)>.001).any()):
        raise ValueError('位姿无效或时间不连续')
    if np.max(np.diff(a[:,0]))>.156:
        raise ValueError('优化轨迹中断，不跨断点投影')
    return a


def child(args,out,writer):
    root=BUILD/'root'
    libs=[ROS/'lib',root/'usr/local/lib',root/'usr/lib/x86_64-linux-gnu']
    env=dict(os.environ,LD_LIBRARY_PATH=':'.join(map(str,libs)),OMP_NUM_THREADS='4')
    log=out/('octree.log' if args[0]=='octree' else 'glim.log')
    with log.open('wb') as fp, subprocess.Popen([BUILD/'glim99',*args],cwd=out,stdin=subprocess.PIPE,
                       stdout=fp,stderr=fp,env=env) as p:
        try:
            writer(p.stdin)
            p.stdin.close()
        except BrokenPipeError:
            raise RuntimeError(f'离线计算提前退出，查看 {log}') from None
        except BaseException:
            p.kill()
            raise
        if p.wait():
            raise RuntimeError(f'离线计算失败，查看 {log}')


def selection(rows,checks,number):
    ranges=checks['segments']
    if not ranges:
        raise ValueError('没有雷达数据')
    if len(ranges)>1 and number is None:
        raise ValueError('存在断流，查看 audit.json 后用 --segment 编号选择连续段，原始记录完整保留')
    number=1 if number is None else number
    if not 1<=number<=len(ranges):
        raise ValueError('无此连续段')
    i,j=ranges[number-1]
    selected=rows[i-1:j]
    if len(selected)<20 or len({(r['publisher'],r['frame']) for r in selected})!=1:
        raise ValueError('单段需同一雷达来源且至少 20 帧')
    return selected


def aligned_input(folder,cal,scans,*,trim=True):
    """Intersect at scan boundaries. Never extrapolate IMU or bridge a missing interval."""
    records,partial=sync99.rows(folder,'imu')
    if not records or partial:
        raise ValueError('IMU 数据不完整')
    rows,repeated,issues=sync99.imu_samples(records)
    if issues:
        raise ValueError('IMU 时间或来源冲突 '+','.join(issues))
    tick=np.array([r['tick'] for r in rows],dtype=np.int64)*.001+cal[1]
    if not len(scans) or not np.isfinite(tick).all() or np.any(np.diff(tick)<=0):
        raise ValueError('雷达时间或 IMU 偏移无效')

    def start(s):
        return s['stamp_ns']*1e-9

    def end(s):
        # Capture indexes store the header stamp. Read actual point times at the
        # boundary; a nominal 100 ms period can differ from the firing duration.
        if 'bytes' in s:
            _,offsets,_=sync99.packet(folder,s)
            return start(s)+float(offsets.max())
        return start(s)+s.get('span_s',.1)

    first,last=0,len(scans)-1
    if trim:
        if start(scans[first])<tick[0]<=end(scans[first]):
            first+=1
        if start(scans[last])<=tick[-1]<end(scans[last]):
            last-=1
    if first>last:
        raise ValueError('没有 IMU 完整覆盖的雷达扫描')
    lo,hi=start(scans[first]),end(scans[last])
    begin=max(0,np.searchsorted(tick,lo)-2)
    stop=np.searchsorted(tick,hi)+2
    a=tick[begin:stop]
    if len(a)<2 or a[0]>lo or a[-1]<hi:
        raise ValueError('IMU 未覆盖选定的雷达段，请核对时钟偏移')
    if np.max(np.diff(a))>.030000001 or np.median(np.diff(a))>.0101:
        raise ValueError('IMU 段内间隔过大')
    values=np.asarray([r['accel']+r['gyro'] for r in rows[begin:stop]],float)
    quiet=values[np.linalg.norm(values[:,3:],axis=1)<.04,:3]
    if (values.shape[1]!=6 or not np.isfinite(values).all() or len(quiet)<50 or
            not 9.2<np.median(np.linalg.norm(quiet,axis=1))<10.5):
        raise ValueError('IMU 量纲或静态重力未通过检查')
    details=dict(trimmed_start=first,trimmed_end=len(scans)-last-1,
                 repeated_samples=repeated,imu_samples=len(a),tick_to_lidar_seconds=cal[1])
    return scans[first:last+1],list(zip(a,values)),details


def inertial_data(folder,cal,scans):
    """Strict mode for callers that cannot also trim the LiDAR input."""
    return aligned_input(folder,cal,scans,trim=False)[1]


def points(folder,row):
    base,dt,ch=sync99.packet(folder,row)
    # Rotate into base axes, preserve the physical ray origin (no lever-arm shift).
    p=base-TL
    radius2=np.einsum('ij,ij->i',p,p)
    mask=(radius2>.45**2)&(radius2<12**2)&((np.abs(base[:,0])>.42)|(np.abs(base[:,1])>.25))
    if mask.sum()<500:
        raise ValueError(f"第 {row['seq']} 帧有效点过少")
    intensity=ch.get('intensity',np.zeros(len(dt)))
    data=np.column_stack((p[mask],dt[mask],np.nan_to_num(intensity[mask]))).astype('<f4')
    if np.any(np.diff(data[:,3])<0):
        data=data[np.argsort(data[:,3],kind='stable')]
    return data


def stream(f,folder,scans,imu):
    j=0
    for i,r in enumerate(scans):
        if i%100==0:
            print('GLIM 输入',i+1,'/',len(scans),flush=True)
        a=points(folder,r)
        t=r['stamp_ns']*1e-9
        while j<len(imu) and imu[j][0]<=t+float(a[-1,3])+.012:
            f.write(struct.pack('<c7d',b'I',imu[j][0],*imu[j][1]))
            j+=1
        f.write(struct.pack('<cdI',b'L',t,len(a)))
        f.write(a.tobytes())
    f.write(b'E')


def compare_gyro(folder,traj):
    """Estimate a timing hypothesis only, assuming body-parallel IMU axes."""
    data,partial=sync99.rows(folder,'imu')
    rows,repeated,issues=sync99.imu_samples(data)
    if issues or partial:
        return dict(status=issues[0] if issues else 'IMU_INCOMPLETE',verified=False)
    if len(rows)<30:
        return dict(status='NO_IMU')
    ti=np.array([r['tick'] for r in rows])*.001
    w=np.array([r['gyro'][2] for r in rows])
    t=traj[:,0]
    rot=Rotation.from_quat(traj[:,4:])
    z=(rot[:-1].inv()*rot[1:]).as_rotvec()[:,2]/np.diff(t)
    if len(z)<30 or np.std(z)<.08:
        return dict(status='INSUFFICIENT_EXCITATION',verified=False)
    rx=np.array([r['rx_ns'] for r in rows])
    scans,_=sync99.rows(folder,'lidar')
    estimates=[r['stamp_ns']*1e-9+.1-ti[i] for r,i in
        zip(scans,sync99.nearest(rx,np.array([r['rx_ns'] for r in scans])))
        if t[0]-1e-6<=r['stamp_ns']*1e-9<=t[-1]+1e-6]
    if not estimates:
        return dict(status='NO_SHARED_RECEIPT')
    seed=float(np.median(estimates))
    # Integrate IMU over each complete LiDAR interval, excluding missing IMU intervals.
    gaps=np.r_[0,np.cumsum(np.diff(ti)>.03)]
    integral=np.r_[0,np.cumsum(.5*(w[1:]+w[:-1])*np.diff(ti))]
    scores=[]
    for shift in seed+np.arange(-300,301)*.001:
        ts=t-shift
        ids=np.searchsorted(ti,ts).clip(0,len(ti)-1)
        valid=(ts[:-1]>=ti[0])&(ts[1:]<=ti[-1])&(np.diff(gaps[ids])==0)
        if valid.sum()<max(25,.8*len(z)):
            continue
        pred=np.diff(np.interp(ts,ti,integral))/np.diff(t)
        if np.std(pred[valid])<1e-6 or np.std(z[valid])<1e-6:
            continue
        scores.append((float(np.sqrt(np.mean((pred[valid]-z[valid])**2))),float(shift),
                       float(np.corrcoef(pred[valid],z[valid])[0,1]),int(valid.sum())))
    if not scores:
        return dict(status='INSUFFICIENT_OVERLAP')
    error,shift,corr,n=min(scores)
    return dict(status='HYPOTHESIS_ONLY',tick_to_lidar_seconds=shift,yaw_rmse_rad_s=error,
                search_center_s=seed,resolution_ms=1,verified=False,gyro_z_correlation=corr,
                intervals=n,repeated_samples=repeated)


def run(a,folder,checks):
    from as2_agent.mapping import occupancy99
    if shutil.disk_usage(folder).free<2*1024**3:
        raise ValueError('离线建图可用空间不足 2 GiB，原始数据保留')
    if not (BUILD/'glim99').is_file():
        raise ValueError('请先执行 .venv/bin/python scripts/setup_glim99.py')
    meta=json.loads((folder/'session.json').read_text())
    if meta.get('calibration')!=parameters() or meta.get('schema')!=99:
        raise ValueError('采集格式或雷达外参版本不一致')
    rows,partial=sync99.rows(folder,'lidar')
    scans=selection(rows,checks,a.segment)
    cal=calibration(json.loads(a.imu_calibration.read_text())) if a.imu_calibration else None
    imu,alignment=[],None
    if cal:
        scans,imu,alignment=aligned_input(folder,cal,scans)
        if len(scans)<20:
            raise ValueError('首尾对齐后有效雷达帧不足 20 帧')
        print('IMU 对齐',alignment,flush=True)
    mode='imu' if imu else 'lidar'
    dest=folder/(f'glim_{mode}_'+uuid.uuid4().hex[:10])
    dest.mkdir(mode=0o700)
    indoor=getattr(a,'indoor',False)
    config(dest/'config',cal,indoor=indoor)
    print('离线回放',len(scans),'帧',mode,dest,flush=True)
    child([dest/'config',dest/'graph',mode],dest,lambda f:stream(f,folder,scans,imu))
    before,after=[trajectory(np.loadtxt(dest/'graph'/(s+'_lidar.txt'))) for s in ('odom','traj')]
    if before.shape!=after.shape or not np.allclose(before[:,0],after[:,0],rtol=0,atol=1e-6):
        raise ValueError('优化前后位姿时间不一致')
    graph=(dest/'graph/graph.txt').read_text().splitlines()
    report=dict(candidate_only=True,mode=mode,indoor=indoor,calibration=cal,alignment=alignment,graph=graph[:3],
                input_frames=len(scans),segment=[scans[0]['seq'],scans[-1]['seq']],
                trajectory_frames=len(after),partial_index=partial,
                imu_diagnostic=compare_gyro(folder,after),
                max_graph_correction_m=float(np.linalg.norm(before[:,1:4]-after[:,1:4],axis=1).max()))
    if a.closed_loop:
        def closure(tr):
            r=Rotation.from_quat(tr[[0,-1],4:])
            return dict(m=float(np.linalg.norm(tr[-1,1:4]-tr[0,1:4])),
                        degrees=float(np.rad2deg((r[0].inv()*r[-1]).magnitude())))
        report['endpoints']={'odom':closure(before),'optimized':closure(after)}
    save(dest/'trajectory.json',report)
    print('轨迹',report,flush=True)
    occupancy99.export(folder,dest,scans,after,report)
    if indoor:
        from as2_agent.mapping import surface99
        surface99.review_grid(folder,dest)
    print('候选地图',dest/'zones.html','\n导航栅格',dest/'grid.png','\n三维占据',dest/'occupied.ot')
    return 0
