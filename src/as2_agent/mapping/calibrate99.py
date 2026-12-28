"""Offline AS2 timing and rigid mount diagnostics, with LiDAR-only reference poses."""
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from as2_agent.mapping import replay99
from as2_agent.mapping import sync99
from wire43 import save


def _align(x,y):
    """Fit y = R (x - bias) to interval mean angular velocities."""
    a,b=x-x.mean(0),y-y.mean(0)
    u,_,vt=np.linalg.svd(b.T@a)
    if np.linalg.det(u@vt)<0:
        u[:,-1]*=-1
    r=u@vt
    bias=x.mean(0)-y.mean(0)@r
    error=float(np.sqrt(np.mean(np.sum((a@r.T-b)**2,axis=1))))
    return error,r,bias


def _motion(omega):
    # A constant spin is indistinguishable from an offset in gyro bias.
    return np.linalg.svd(omega-omega.mean(0),compute_uv=False)/np.sqrt(len(omega))


def _clock(t,rot,ti,g,seed,*,align=_align):
    """One fixed set of complete intervals for all lags. No extrapolation."""
    w=(rot[:-1].inv()*rot[1:]).as_rotvec()/np.diff(t)[:,None]
    ids=np.flatnonzero((t[:-1]>=ti[0]+seed+.300)&(t[1:]<=ti[-1]+seed-.300))
    if len(ids)<40 or _motion(w[ids])[0]<.035:
        return None
    y=w[ids]
    integral=cumulative_trapezoid(g,ti,axis=0,initial=0)
    times=t[ids[0]:ids[-1]+2]
    spans=np.diff(times)[:,None]
    def average(offset):
        values=np.column_stack([np.interp(times-offset,ti,c) for c in integral.T])
        return np.diff(values,axis=0)/spans
    # Fit independently on each half, including its own bias and rotation.
    def fit(subset):
        if _motion(y[subset])[0]<.035:
            return None
        def score(ms):
            return align(average(seed+ms*.001)[subset],y[subset])[0]
        coarse=min(range(-300,301,5),key=score)
        ms=min(range(max(-300,coarse-5),min(300,coarse+5)+1),key=score)
        x=average(seed+ms*.001)[subset]
        err,r,bias=align(x,y[subset])
        return dict(ms=ms,error=err,r=r,bias=bias,energy=_motion(y[subset]))
    fit_all=fit(slice(None))
    halves=[fit(k) for k in np.array_split(np.arange(len(ids)),2)]
    return fit_all,halves


def arm_equations(t,xyz,rot,ti,acc,mount,shift,k=4):
    """Estimate IMU origin d in LiDAR axes from p_I = p_L + R_L d.

    Integrate specific force with triangular weights between three LiDAR
    poses. This avoids differentiating noisy 10 Hz poses twice. Fit constant
    accelerometer bias and world gravity as nuisance parameters.
    """
    u=ti+shift
    mask=(u>=t[0])&(u<=t[-1])
    u=u[mask]
    widths=np.gradient(u)
    dense=Slerp(t,rot)(u).as_matrix()@mount
    force=(dense@acc[mask,:,None])[:,:,0]
    # Each column has its own triangular integral. The last 9 give the
    # contribution of a constant bias in IMU axes.
    fields=np.column_stack([force,dense.reshape(-1,9)])
    mat=rot.as_matrix()
    rows=[]
    for i in range(k,len(t)-k):
        left,mid,right=t[i-k],t[i],t[i+k]
        if left<u[0] or right>u[-1]:
            continue
        a,b=np.searchsorted(u,[left,right])
        ts=u[a:b]
        weights=np.minimum((ts-left)/(mid-left),(right-ts)/(right-mid))
        # Quadrature on device time also handles occasional 2 ms ticks.
        weights=weights*widths[a:b]
        obs=(weights@fields[a:b])/weights.sum()
        def dd(v):
            return 2*((v[i+k]-v[i])/(right-mid)-(v[i]-v[i-k])/(mid-left))/(right-left)
        rows.append(np.column_stack([dd(mat),obs[3:].reshape(3,3),-np.eye(3),obs[:3]-dd(xyz)]))

    return np.asarray(rows)


def _arm(t,xyz,rot,ti,acc,mount,shift):
    k=4
    rows=arm_equations(t,xyz,rot,ti,acc,mount,shift,k)
    def solve(block):
        q=block.reshape(-1,10)
        x=q[:,:3]
        other=q[:,3:9]
        # Eliminate gravity and sensor bias before checking lever observability.
        projected=x-other@np.linalg.lstsq(other,x,rcond=1e-7)[0]
        strength=np.linalg.svd(projected,compute_uv=False)/np.sqrt(len(block))
        solution=np.linalg.lstsq(q[:,:9],q[:,9],rcond=1e-7)[0]
        return solution,strength
    if len(rows)<30:
        return None
    params,energy=solve(rows)
    # Exclude overlapping window supports on either side of the split.
    mid=len(rows)//2
    first,e1=solve(rows[:mid-k])
    last,e2=solve(rows[mid+k:])
    test=rows[mid+k:].reshape(-1,10)
    residual=test[:,:9]@first-test[:,9]
    return dict(translation_m=params[:3].tolist(),accel_bias_m_s2=params[3:6].tolist(),
                split_translation_m=[first[:3].tolist(),last[:3].tolist()],
                gravity_norm_m_s2=float(np.linalg.norm(params[6:])),
                strength_s2=energy.tolist(),weakest_half_s2=float(min(e1[-1],e2[-1])),
                split_difference_m=float(np.linalg.norm(first[:3]-last[:3])),
                held_out_rmse_m_s2=float(np.sqrt(np.mean(residual**2))))


def sensor_arrays(traj,ti,gyro,accel,seed):
    tr=replay99.trajectory(traj)
    rot=Rotation.from_quat(tr[:,4:])
    ti,gyro,accel=[np.asarray(z,float) for z in (ti,gyro,accel)]
    if (ti.ndim!=1 or len(ti)<2 or gyro.shape!=(len(ti),3) or accel.shape!=gyro.shape or
            not all(np.isfinite(v).all() for v in (ti,gyro,accel,seed)) or
            np.any(np.diff(ti)<=0) or np.max(np.diff(ti))>.030000001):
        raise ValueError('IMU 数据缺失、时钟不连续或间隔过大')
    return tr,ti,gyro,accel,rot


def estimate(traj,ti,gyro,accel,seed):
    """Every output is diagnostic. Never supply a verified GLIM calibration."""
    tr,ti,gyro,accel,rot=sensor_arrays(traj,ti,gyro,accel,seed)
    t=tr[:,0]
    result=dict(verified=False,issues=[],seed_s=seed,status='INSUFFICIENT_EXCITATION')
    fits=_clock(t,rot,ti,gyro,seed)
    if fits is None:
        return result
    best,halves=fits
    issues=result['issues']
    shift=seed+best['ms']*.001
    mount=Rotation.from_matrix(best['r'])
    result.update(status='REVIEW',tick_to_lidar_seconds=shift,
                  gyro_bias_rad_s=best['bias'].tolist(),rotation_xyzw=mount.as_quat().tolist(),
                  rotation_rms_rad_s=best['energy'].tolist(),gyro_rmse_rad_s=best['error'],
                  split_offsets_s=[None if h is None else seed+h['ms']*.001 for h in halves])
    # Diagnostic tolerances only. Do not change capture or motion limits.
    if abs(best['ms'])>=299:
        issues.append('SEARCH_BOUNDARY')
    if best['error']>.06 or best['error']>.35*best['energy'][0]:
        issues.append('GYRO_MISMATCH')
    if best['energy'][1]<.05 or best['energy'][1]<.15*best['energy'][0]:
        issues.append('LIMITED_ROTATION')
    if any(h is None for h in halves):
        issues.append('MISSING_SECOND_CHECK')
    else:
        h1,h2=halves
        result['split_ms']=abs(h1['ms']-h2['ms'])
        if result['split_ms']>10 or max(abs(h['ms']) for h in halves)>=299:
            issues.append('OFFSET_UNSTABLE')
        delta=Rotation.from_matrix(h1['r'].T@h2['r']).magnitude()
        result['rotation_difference_deg']=float(np.rad2deg(delta))
        if delta>np.deg2rad(3) or min(h['energy'][1] for h in halves)<.025:
            issues.append('ROTATION_UNSTABLE')
    if 'LIMITED_ROTATION' in issues or 'GYRO_MISMATCH' in issues or 'SEARCH_BOUNDARY' in issues:
        return result
    arm=_arm(t,tr[:,1:4],rot,ti,accel,best['r'],shift)
    result['lever']=arm
    if arm is None or arm['strength_s2'][-1]<.05 or arm['weakest_half_s2']<.025:
        issues.append('LIMITED_TRANSLATION_INFORMATION')
    elif (arm['split_difference_m']>.05 or np.linalg.norm(arm['translation_m'])>1. or
          abs(arm['gravity_norm_m_s2']-9.81)>.4 or np.linalg.norm(arm['accel_bias_m_s2'])>.6
          or arm['held_out_rmse_m_s2']>.25):
        issues.append('TRANSLATION_UNSTABLE')
    if not issues:
        result.update(status='CANDIDATE_ONLY',
                      T_aligned_lidar_imu=arm['translation_m']+result['rotation_xyzw'])
    return result


def deskew(folder,scans,tr):
    """Compare the same moving points with a nearby low-motion scan in odometry."""
    from as2_agent.mapping.occupancy99 import correct
    t=tr[:,0]
    xyz=tr[:,1:4]
    rot=Rotation.from_quat(tr[:,4:])
    ids=sync99.nearest([s['stamp_ns'] for s in scans],np.rint(t*1e9).astype(np.int64))
    if np.any(np.diff(ids)!=1) or np.max(abs(t-[scans[i]['stamp_ns']*1e-9 for i in ids]))>.002:
        raise ValueError('位姿与雷达帧不对应')
    dt=np.diff(t)
    spin=(rot[:-1].inv()*rot[1:]).magnitude()/dt
    speed=np.linalg.norm(np.diff(xyz,axis=0),axis=1)/dt
    quiet=(spin<.05)&(speed<.10)
    still=np.flatnonzero(quiet[:-2]&quiet[1:-1]&quiet[2:])+1
    moving=np.flatnonzero((spin>.15)|(speed>.15))
    if not len(still) or not len(moving):
        return dict(status='NEED_STILL_AND_MOTION',scans=0)
    records=[]
    for i in moving[np.unique(np.linspace(0,len(moving)-1,min(len(moving),24),dtype=int))]:
        # Pick the closest similar view by pose, independently of either error.
        angle=(rot[i].inv()*rot[still]).magnitude()
        dist=np.linalg.norm(xyz[still]-xyz[i],axis=1)
        m=np.argmin(angle+dist)
        if angle[m]>.85 or dist[m]>1.:
            continue
        ref=still[m]
        base=replay99.points(folder,scans[ids[ref]])
        tree=cKDTree(rot[ref].apply(base[:,:3])+xyz[ref])
        pts=replay99.points(folder,scans[ids[i]])
        pts=pts[::max(1,len(pts)//6000)]
        raw=rot[i].apply(pts[:,:3])+xyz[i]
        fixed=correct(pts,rot[i].as_matrix(),xyz[i],rot[i+1].as_matrix(),xyz[i+1],dt[i])
        before,after=[float(np.median(tree.query(x)[0])*1000) for x in (raw,fixed)]
        records.append(dict(scan=int(ids[i])+1,reference=int(ids[ref])+1,raw_mm=before,corrected_mm=after))
    if not records:
        return dict(status='NO_SIMILAR_VIEW',scans=0)
    return dict(status='RELATIVE_ONLY',scans=len(records),
                improved=sum(r['raw_mm']>r['corrected_mm'] for r in records),
                raw_mm=float(np.median([r['raw_mm'] for r in records])),
                corrected_mm=float(np.median([r['corrected_mm'] for r in records])),pairs=records)


def analyze(folder,dest,segment,capture_checks=None,refine=False):
    """Run a fresh LiDAR-only reference to avoid using IMU-assisted poses as truth."""
    meta=json.loads((folder/'session.json').read_text())
    if meta.get('schema')!=99 or meta.get('calibration')!=replay99.parameters():
        raise ValueError('采集格式或雷达外参版本不一致')
    data,partial=sync99.rows(folder,'imu')
    rows,repeated,issues=sync99.imu_samples(data)
    if partial or not rows or issues:
        raise ValueError('IMU 不完整或时间冲突 '+','.join(issues))
    lidar,partial=sync99.rows(folder,'lidar')
    if partial:
        raise ValueError('雷达索引不完整')
    if capture_checks is None:
        checks=sync99.audit(folder,report_path=dest/'audit.json')
    else:
        checks=capture_checks
        save(dest/'audit.json',checks)
    scans=replay99.selection(lidar,checks,segment)
    replay99.config(dest/'config',None)
    replay99.child([dest/'config',dest/'graph','lidar'],dest,
                   lambda fp:replay99.stream(fp,folder,scans,[]))
    tr=replay99.trajectory(np.loadtxt(dest/'graph/odom_lidar.txt'))
    # PC receipt is only a coarse search center. Use device time in both fits.
    ti=np.array([r['tick'] for r in rows],dtype=np.int64)*.001
    stamp=np.array([s['stamp_ns'] for s in scans])*1e-9
    rx=np.array([r['rx_ns'] for r in rows])
    idx=sync99.nearest(rx,np.array([s['rx_ns'] for s in scans]))
    seed=float(np.median(stamp+np.median(np.diff(stamp))-ti[idx]))
    start=np.searchsorted(ti,tr[0,0]-seed-.35)
    stop=np.searchsorted(ti,tr[-1,0]-seed+.35)
    subset=rows[start:stop]
    gyro=np.array([r['gyro'] for r in subset])
    acc=np.array([r['accel'] for r in subset])
    def evaluate(track):
        fit=estimate(track,ti[start:stop],gyro,acc,seed)
        fit['deskew']=deskew(folder,scans,track)
        if 'tick_to_lidar_seconds' in fit:
            try:
                kept,_,aligned=replay99.aligned_input(folder,(None,fit['tick_to_lidar_seconds']),scans)
                fit['coverage']=dict(complete_scans=len(kept),**aligned)
            except ValueError as exc:
                fit['issues'].append('COVERAGE')
                fit['coverage']=dict(error=str(exc))
                fit['status']='REVIEW'
                fit.pop('T_aligned_lidar_imu',None)
        return fit
    result=evaluate(tr)
    angles=Rotation.from_quat(tr[:,4:]).as_euler('xyz')
    span=np.rad2deg(np.ptp(np.unwrap(angles,axis=0),axis=0))
    projection=[v['median_edge_px'] for v in checks['camera']['projection_checks']
                if v['median_edge_px'] is not None and scans[0]['seq']<=v['scan']<=scans[-1]['seq']]
    result.update(source=folder.name,segment=[scans[0]['seq'],scans[-1]['seq']],
                  poses=len(tr),angle_span_deg=span.tolist(),repeated_samples=repeated,
                  camera=dict(exposure_time_known=False,pairs=len(projection),
                              median_edge_px=float(np.median(projection)) if projection else None))
    if refine:
        from as2_agent.mapping import refine99
        print('正在用低速参考帧复核雷达轨迹，首尾位置不作相等约束。',flush=True)
        try:
            track,check=refine99.refine(folder,scans,tr)
            if track is not None:
                np.savetxt(dest/'refined_lidar.txt',track,fmt='%.12f')
                check['estimate']=evaluate(track)
        except (ValueError,np.linalg.LinAlgError) as exc:
            check=dict(status='REFINEMENT_ERROR',verified=False,error=str(exc))
        result['refinement']=check
    return result


REASONS={
    'INSUFFICIENT_EXCITATION':'转动变化不足或记录太短',
    'SEARCH_BOUNDARY':'时差达到搜索边界，需检查时钟',
    'GYRO_MISMATCH':'三轴角速度与雷达运动不够吻合',
    'LIMITED_ROTATION':'主要绕单轴转动，补充机身俯仰和侧倾',
    'MISSING_SECOND_CHECK':'前后半段没有足够转动可供复核',
    'OFFSET_UNSTABLE':'两段估计时差不一致',
    'ROTATION_UNSTABLE':'两段安装方向估计不稳定',
    'LIMITED_TRANSLATION_INFORMATION':'转动变化不足以求安装位置',
    'TRANSLATION_UNSTABLE':'安装位置或加速度复核不通过',
    'COVERAGE':'IMU 未连续覆盖雷达',
}


def refinement_note(r):
    ref=r['refinement']
    if 'estimate' not in ref:
        return '参考帧复核未采用，'+ref['status']+' '+ref.get('error','')
    alt=ref['estimate']
    def diff(x):
        arm=x.get('lever')
        return f"{100*arm['split_difference_m']:.2f}" if arm else '待核实'
    return (f"参考帧复核 {alt['status']}。前后两段安装位置差（厘米） {diff(r)} → {diff(alt)}，"
            f"留出点距离中位数（毫米） {ref['held_out_before_mm']:.2f} → {ref['held_out_after_mm']:.2f}，"
            f"{ref['improved_frames']}/{ref['frames']} 帧改善。仍需独立验证。")


def summary(results):
    lines=['# 笨笨 · 雷达与机身 IMU 标定复核','',
           '参考轨迹由纯雷达生成。以下为诊断估计，未启用惯性融合，未替换运行地图。','',
           '| 采集 | 横滚 / 俯仰 / 转向范围（°） | 候选时差（秒） | 两段时差之差（ms） | 两段安装方向之差（°） | 补偿前 → 后（mm） |',
           '|---|---:|---:|---:|---:|---:|']
    notes=[]
    for r in results:
        name=r['source']
        if 'error' in r:
            notes.append(f"- {name}  读取失败，{r['error']}")
            continue
        angles=' / '.join(f'{v:.2f}' for v in r['angle_span_deg'])
        shift=f"{r['tick_to_lidar_seconds']:.6f}" if 'tick_to_lidar_seconds' in r else '—'
        diff=f"{r['rotation_difference_deg']:.2f}" if 'rotation_difference_deg' in r else '—'
        d=r['deskew']
        residual=f"{d['raw_mm']:.2f} → {d['corrected_mm']:.2f}" if d['scans'] else '—'
        lines.append(f"| {name} | {angles} | {shift} | {r.get('split_ms','—')} | {diff} | {residual} |")
        note='，'.join(REASONS[k] for k in r['issues']) or REASONS.get(r['status'],'候选待独立验证')
        if d['scans']:
            note+=f"。运动补偿改善 {d['improved']}/{d['scans']} 帧"
        notes.append(f"- {name}  {note}。")
        if 'refinement' in r:
            notes.append('  - '+refinement_note(r))
    return '\n'.join(lines+['','## 逐组结论','',*notes,'',
        '时差按雷达秒数减去设备 tick 秒数计算。前后两段分别估计，差异不能直接解释成设备时钟漂移。',
        '补偿指标为运动点云到相近低速参考帧的最近点距离中位数，只用于相对比较。相机没有曝光时间戳。',''])


def run(folders,root,segment=None,*,capture_checks=None,refine=False,reference=None):
    if not (replay99.BUILD/'glim99').is_file():
        raise ValueError('请先执行 .venv/bin/python scripts/setup_glim99.py')
    if len(set(folders))!=len(folders):
        raise ValueError('不能重复选取同一段记录')
    root.mkdir(parents=True,exist_ok=True)
    dest=Path(tempfile.mkdtemp(prefix='calibration_',dir=root))
    print('只读标定，独立报告目录',dest,flush=True)
    results=[]
    for i,folder in enumerate(folders,1):
        out=dest/f'{i:02d}_{folder.name}'
        out.mkdir()
        print(f'第 {i}/{len(folders)} 组',folder,flush=True)
        try:
            result=analyze(folder,out,segment,capture_checks,refine)
        except (ValueError,RuntimeError,OSError,KeyError,np.linalg.LinAlgError) as exc:
            result=dict(source=folder.name,status='INPUT_ERROR',error=str(exc),verified=False)
        save(out/'estimate.json',result)
        results.append(result)
    print('标定复核，安装方向与平移均不自动写入 GLIM')
    for r in results:
        print(r['source'],r['status'])
        if 'error' in r:
            print(r['error'])
            continue
        print('横滚、俯仰、转向角度范围（度）',np.round(r['angle_span_deg'],2).tolist())
        if 'tick_to_lidar_seconds' in r:
            print('本段候选时差（秒）',round(r['tick_to_lidar_seconds'],6),
                  '前后两段相差（毫秒）',r.get('split_ms','无法复核'))
        print('，'.join(REASONS[k] for k in r['issues']) or REASONS.get(r['status'],'候选待独立验证'))
        d=r['deskew']
        if d['scans']:
            print('雷达运动补偿前后中位距离（毫米）',round(d['raw_mm'],2),'→',
                  round(d['corrected_mm'],2),'改善帧数',d['improved'],'/',d['scans'])
        else:
            print('运动补偿缺少可对比的静止与运动视角')
        if 'refinement' in r:
            print(refinement_note(r))
    report=dict(verified=False,reference='LIDAR_ONLY_ODOMETRY',sessions=results)
    save(dest/'calibration.json',report)
    (dest/'summary.md').write_text(summary(results),encoding='utf-8')
    print('标定报告',dest/'summary.md',dest/'calibration.json')
    if reference and not any(r['status']=='INPUT_ERROR' for r in results):
        from as2_agent.mapping import mount99
        return mount99.run(reference,[dest],root)
    return int(any(r['status']=='INPUT_ERROR' for r in results))
