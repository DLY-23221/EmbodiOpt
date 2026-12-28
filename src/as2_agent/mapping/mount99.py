"""Cross-session diagnostics. Never generate an authorization for inertial replay."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from as2_agent.mapping import calibrate99
from as2_agent.mapping import replay99
from as2_agent.mapping import sync99
from wire43 import save


def register_capture(root,name,used):
    if not name.startswith('capture_') or Path(name).name!=name:
        raise ValueError('采集目录名称无效')
    folder=root/name
    digest=hashlib.sha256()
    with (folder/'imu.jsonl').open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    key=digest.hexdigest()
    if key in used:
        raise ValueError('同一次采集或其副本不能用于独立复核')
    used.add(key)
    return folder


def parameters(reference):
    def vector(v,n=3):
        x=np.asarray(v,float)
        if x.shape!=(n,) or not np.isfinite(x).all():
            raise ValueError('参考标定参数缺失或格式异常')
        return x
    q=vector(reference['rotation_xyzw'],4)
    lever=reference['lever']
    arm=vector(lever['translation_m'])
    if abs(np.linalg.norm(q)-1)>1e-5 or np.linalg.norm(arm)>1:
        raise ValueError('参考旋转或安装位置超出模型范围')
    return Rotation.from_quat(q).as_matrix(),arm,vector(reference['gyro_bias_rad_s']),vector(lever['accel_bias_m_s2'])


def predict(traj,ti,gyro,accel,seed,reference):
    """Fix the mount and both biases. Fit only lag to angular rate.

    The world gravity vector is constant but expressed in each recording's
    own coordinates. Subtracting each series mean removes that constant.
    """
    tr,ti,g,acc,rot=calibrate99.sensor_arrays(traj,ti,gyro,accel,seed)
    mount,arm,bg,ba=parameters(reference)
    def fixed(x,y):
        e=(x-bg)@mount.T-y
        return float(np.sqrt(np.mean(np.sum(e*e,axis=1)))),mount,bg
    fits=calibrate99._clock(tr[:,0],rot,ti,g,seed,align=fixed)
    issues=[]
    result=dict(verified=False,issues=issues)
    if fits is None:
        issues.append('INSUFFICIENT_EXCITATION')
        return result
    best,halves=fits
    shift=seed+best['ms']*.001
    result.update(tick_to_lidar_seconds=shift,gyro_rmse_rad_s=best['error'],
                  rotation_rms_rad_s=best['energy'].tolist())
    if abs(best['ms'])>=299:
        issues.append('SEARCH_BOUNDARY')
        return result
    if best['error']>min(.06,.35*best['energy'][0]):
        issues.append('GYRO_MISMATCH')
    if best['energy'][1]<max(.05,.15*best['energy'][0]):
        issues.append('LIMITED_ROTATION')
    if None in halves:
        issues.append('MISSING_SECOND_CHECK')
    else:
        result['split_ms']=abs(halves[0]['ms']-halves[1]['ms'])
        if result['split_ms']>10 or max(abs(h['ms']) for h in halves)>=299:
            issues.append('OFFSET_UNSTABLE')
    rows=calibrate99.arm_equations(tr[:,0],tr[:,1:4],rot,ti,acc,mount,shift)
    if len(rows)<30:
        issues.append('LIMITED_TRANSLATION_INFORMATION')
        return result
    # A paired ablation. Only the mount translation differs between predictions.
    rhs=rows[:,:,9]-rows[:,:,3:6]@ba
    def rms(v):
        return float(np.sqrt(np.mean((v-v.mean(0))**2)))
    fixed_error=rms(rhs-rows[:,:,:3]@arm)
    zero_error=rms(rhs)
    result.update(windows=len(rows),fixed_rmse=fixed_error,zero_arm_rmse=zero_error)
    # Do not pick a better offset here. These fixed perturbations measure
    # sensitivity to the existing 5 cm translation repeatability tolerance.
    result['offset_probe_rmse']={
        label:[rms(rhs-rows[:,:,:3]@(arm+sign*.05*axis)) for sign in (-1,1)]
        for label,axis in zip('xyz',np.eye(3))}
    if fixed_error>=zero_error:
        issues.append('NO_PREDICTION_GAIN')
    if fixed_error>.25:
        issues.append('HIGH_ACCEL_ERROR')
    return result


def compare(prediction,reference,trial):
    """Compare a separate free fit only after scoring the frozen candidate."""
    result=dict(prediction,issues=list(prediction['issues']),verified=False)
    result['trial_issues']=trial.get('issues',[])
    if not trial.get('lever') or 'LIMITED_ROTATION' in result['issues']:
        return dict(result,status='PARTIAL')
    m,x,_,_=parameters(reference)
    n,y,_,_=parameters(trial)
    position=float(np.linalg.norm(x-y))
    angle=float(np.rad2deg(Rotation.from_matrix(m.T@n).magnitude()))
    result.update(position_difference_m=position,angle_difference_deg=angle)
    if position>.05 or angle>3:
        result['issues'].append('MOUNT_DISAGREEMENT')
    ok=(not result['issues'] and not result['trial_issues'] and
        trial['status']==reference['status']=='CANDIDATE_ONLY')
    return dict(result,status='CONSISTENT_ONLY' if ok else 'REVIEW')


def reports(folder):
    entries=sorted(folder.glob('*/estimate.json'))
    if not entries:
        raise ValueError('请指定含分组标定结果的 calibration_* 目录')
    for file in entries:
        yield file.parent,json.loads(file.read_text())


def reference_fit(folder,root,used):
    sources=list(reports(folder))
    if len(sources)!=1:
        raise ValueError('参考标定必须为单次采集')
    _,record=sources[0]
    fit=record.get('refinement',{}).get('estimate',{})
    if not fit.get('lever') or set(fit['issues'])-{'TRANSLATION_UNSTABLE'}:
        raise ValueError('参考记录缺少可复核的安装位置或时间、方向不稳定')
    parameters(fit)
    register_capture(root,record['source'],used)
    return record['source'],fit


def check_trial(folder,dest,record,reference):
    trial=record.get('refinement',{}).get('estimate')
    if not trial:
        return dict(status='PARTIAL',verified=False,issues=['NO_REFERENCE_TRACK'])
    meta=json.loads((folder/'session.json').read_text())
    if meta.get('schema')!=99 or meta.get('calibration')!=replay99.parameters():
        raise ValueError('传感器配置不匹配')
    lidar,broken=sync99.rows(folder,'lidar')
    imu,incomplete=sync99.rows(folder,'imu')
    rows,_,issues=sync99.imu_samples(imu)
    if broken or incomplete or not rows or issues:
        raise ValueError('采集不完整或 IMU 时钟异常')
    first,last=record['segment']
    scans=lidar[first-1:last]
    tr=replay99.trajectory(np.loadtxt(dest/'refined_lidar.txt'))
    stamps=np.array([s['stamp_ns'] for s in scans])
    idx=sync99.nearest(stamps,np.rint(tr[:,0]*1e9).astype(np.int64))
    if not np.all(np.diff(idx)==1) or np.max(abs(stamps[idx]*1e-9-tr[:,0]))>.002:
        raise ValueError('复核轨迹和采集时钟不匹配')
    seed=record['seed_s']
    ti=np.array([row['tick'] for row in rows],dtype=np.int64)*.001
    lo,hi=np.searchsorted(ti,tr[[0,-1],0]-seed+[-.35,.35])
    gyro=[row['gyro'] for row in rows[lo:hi]]
    accel=[row['accel'] for row in rows[lo:hi]]
    score=predict(tr,ti[lo:hi],gyro,accel,seed,reference)
    if 'tick_to_lidar_seconds' in score:
        try:
            kept,_,_=replay99.aligned_input(folder,(None,score['tick_to_lidar_seconds']),scans)
            score['complete_scans']=len(kept)
        except ValueError as exc:
            score['issues'].append('COVERAGE')
            score['coverage_error']=str(exc)
    return compare(score,reference,trial)


REASONS=dict(calibrate99.REASONS,
             NO_PREDICTION_GAIN='计入安装位置后预测误差未降低',
             HIGH_ACCEL_ERROR='加速度误差较大', MOUNT_DISAGREEMENT='独立标定位置或方向不一致',
             NO_REFERENCE_TRACK='缺少局部点云复核轨迹', LIMITED_ROTATION='转动轴变化不足，无法核对完整位置',
             COVERAGE='IMU 首尾覆盖不足', INPUT_ERROR='未读取到完整数据')


def summary(report):
    lines=['# 笨笨 · 独立采集复核','',f"参考记录 `{report['source']}`，原标定状态 {report['reference_status']}。",
           '固定参考记录的安装位置、朝向和两种 IMU 零偏，只按各组转动估算各自时差。未启用惯性融合。','',
           '| 独立采集 | 时差（秒） | 假设两传感器同位置 | 使用候选位置 | 误差降幅 | 独立位置差（cm） | 结论 |',
           '|---|---:|---:|---:|---:|---:|---|']
    notes=[]
    probes=[]
    for r in report['trials']:
        def field(k):
            return f"{r[k]:.5f}" if k in r else '—'
        gain='—'
        if r.get('zero_arm_rmse',0)>0:
            gain=f"{100*(1-r['fixed_rmse']/r['zero_arm_rmse']):.1f}%"
        diff=f"{r['position_difference_m']*100:.2f}" if 'position_difference_m' in r else '—'
        lines.append(f"| {r['source']} | {field('tick_to_lidar_seconds')} | {field('zero_arm_rmse')} | "
                     f"{field('fixed_rmse')} | {gain} | {diff} | {r['status']} |")
        reasons=list(dict.fromkeys(r['issues']+r.get('trial_issues',[])))
        if reasons:
            notes.append(f"- {r['source']}  "+'，'.join(REASONS[k] for k in reasons)+'。')
        if 'offset_probe_rmse' in r:
            cells=[' / '.join(f'{v:.5f}' for v in r['offset_probe_rmse'][k]) for k in 'xyz']
            probes.append(f"| {r['source']} | {field('fixed_rmse')} | "+' | '.join(cells)+' |')
    if probes:
        notes+=['','## 安装位置灵敏度','',
                '分别对各轴偏移 −5 cm 和 +5 cm，其他条件保持不变。表中为残差均方根，单位 m/s²。'
                '若多个候选位置的残差几乎相同，本段数据难以区分这些位置。','',
                '| 采集 | 固定候选 | 前后轴 − / + | 左右轴 − / + | 高度轴 − / + |',
                '|---|---:|---:|---:|---:|',*probes]
    return '\n'.join(lines+['','两列误差为去除各段常量重力后的加速度残差均方根，单位 m/s²。'
        '每组均使用完整 IMU 时间窗。首尾覆盖不足的组只统计有数据的内部窗口。','',*notes,'',
        'PARTIAL 表示缺少独立三轴安装位置，REVIEW 表示仍需复核，CONSISTENT_ONLY 表示两组候选互相支持。'
        '参考记录为 REVIEW 时不能据此确认标定。零位移对照用于检验安装位置的作用，降幅不等于地图精度提升。',''])


def run(reference,trials,root):
    used=set()
    source,ref=reference_fit(reference,root,used)
    records=[]
    failed=False
    for group in trials:
        for dest,item in reports(group):
            name=item['source']
            folder=register_capture(root,name,used)
            try:
                result=check_trial(folder,dest,item,ref)
            except (ValueError,KeyError,OSError,np.linalg.LinAlgError) as exc:
                result=dict(status='ERROR',verified=False,issues=['INPUT_ERROR'],error=str(exc))
                failed=True
            records.append(dict(result,source=name,trial_folder=str(dest)))
    report=dict(verified=False,reference=str(reference),source=source,
                reference_status=ref['status'],reference_issues=ref['issues'],trials=records)
    out=Path(tempfile.mkdtemp(prefix='mount_check_',dir=root))
    text=summary(report)
    save(out/'verification.json',report)
    (out/'summary.md').write_text(text,encoding='utf-8')
    print(text,'独立复核报告',out/'summary.md')
    return int(failed)
