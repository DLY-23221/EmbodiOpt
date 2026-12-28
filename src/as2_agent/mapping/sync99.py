"""Keep device time, DDS source time and PC monotonic receipt time distinct."""
import json
import cv2
import numpy as np
from motion612 import decode
from wire43 import save


def rows(out, name):
    path = out/(name+'.jsonl')
    result = []
    if not path.exists():
        return [], True
    with path.open('rb') as fp:
        for line in fp:
            if not line.endswith(b'\n'):
                return result, True
            item = json.loads(line)
            if item['seq'] != len(result)+1:
                raise ValueError(f'{name} 索引不连续')
            result.append(item)
    return result, False


def segments(stamps, max_gap):
    if not len(stamps):
        return []
    diff = np.diff(np.asarray(stamps,dtype=np.int64))
    cuts = [0,*(np.flatnonzero((diff<=0)|(diff>max_gap))+1).tolist(),len(stamps)]
    return list(zip(cuts,cuts[1:]))


def timing(stamps, unit):
    delta = np.diff(np.array(stamps,dtype=np.int64))*unit
    valid = delta[delta>0]
    result = dict(count=len(stamps), nonpositive=int((delta<=0).sum()))
    if len(valid):
        result.update(hz=round(1/float(np.median(valid)),2),
                      p95_ms=round(float(np.percentile(valid,95))*1000,3),
                      max_ms=round(float(valid.max())*1000,3))
    return result


def packet(out, row):
    raw = (out/'lidar'/f"{row['seq']:09d}.cdr").read_bytes()
    if len(raw)!=row['bytes']:
        raise ValueError('雷达包长度不符')
    channels = {}
    base, delta, note = decode(raw,row['stamp_ns'],channels=channels)
    if delta is None or note.get('unit_guess')!='s' or abs(note['raw_min']-row['stamp_ns']*1e-9)>.002:
        raise ValueError(f"雷达点时间与帧首时间不一致 {row['seq']} {note}")
    if not np.isfinite(base).all(1).any():
        raise ValueError('没有有效 XYZ')
    return base, delta-delta.min(), channels


def nearest(sorted_ns, targets):
    a = np.array(sorted_ns,np.int64)
    if not len(a) or np.any(np.diff(a)<0):
        raise ValueError('接收时间必须有序')
    i = np.searchsorted(a,targets)
    l, r = np.maximum(0,i-1),np.minimum(len(a)-1,i)
    return np.where(abs(a[l]-targets)<=abs(a[r]-targets),l,r)


def compare(a,b):
    dt = np.asarray(a,dtype=np.int64)-np.asarray(b,dtype=np.int64)
    return dict(median_ms=round(float(np.median(dt))*1e-6,3),
                p95_abs_ms=round(float(np.percentile(abs(dt),95))*1e-6,3))


def edge_residual(image,uv):
    """A diagnostic under the current camera model. Low error is not proof of calibration."""
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),1),60,140)
    if not edges.any():
        return None
    dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    x,y=uv.T
    valid=(x>=0)&(y>=0)&(x<dist.shape[1])&(y<dist.shape[0])
    return round(float(np.median(dist[y[valid],x[valid]])),2) if valid.sum()>=30 else None


def projection(out,scan,cam,ch):
    """Use range jumps along each ring, with no assumed vertical ordering."""
    from depth43 import project_pair
    if 'ring' not in ch or abs(cam['rx_ns']-scan['rx_ns'])>60_000_000:
        return None
    image=cv2.imread(str(out/'camera'/f"{cam['seq']:09d}.jpg"))
    if image is None or image.shape[:2]!=(1080,1920):
        return None
    idx=np.lexsort((ch['timestamp'],ch['ring']))
    raw=ch['laser_xyz'][idx]
    r=np.linalg.norm(raw,axis=1)
    good=((np.diff(ch['ring'][idx])==0)&(np.diff(ch['timestamp'][idx])<.002)&
          (abs(np.diff(r))>.35)&(np.minimum(r[1:],r[:-1])>.6)&(np.maximum(r[1:],r[:-1])<10.))
    i=np.flatnonzero(good)
    close=i+(r[i+1]<r[i])
    _,_,uv,_=project_pair(raw[close])
    return dict(scan=scan['seq'],camera=cam['seq'],projected=len(uv),
                median_edge_px=edge_residual(image,uv))


def imu_samples(records):
    """Collapse consecutive repeats of the same IMU observation, never reorder LowState."""
    samples=[]
    repeated=0
    issues=set()
    for row in records:
        if samples:
            prev=samples[-1]
            if row['publisher']!=prev['publisher']:
                issues.add('imu_PUBLISHER_CHANGED')
            elif row['tick']<prev['tick']:
                issues.add('IMU_CLOCK_RESET')
            elif row['tick']==prev['tick']:
                # Joint states, transport and receipt timestamps may still advance.
                if all(row.get(k)==prev.get(k) for k in ('gyro','accel','quat','rpy')):
                    repeated+=1
                    continue
                issues.add('IMU_TICK_CONFLICT')
        samples.append(row)
    return samples,repeated,sorted(issues)


def camera_stats(out,cam,lidar,warn):
    from collections import Counter
    receipt=np.array([r['rx_ns'] for r in cam],dtype=np.int64)
    gaps=np.flatnonzero(np.diff(receipt)>240_000_000)
    result=dict(gaps_over_240ms=len(gaps))
    if len(gaps):
        warn('CAMERA_GAP')
    if len(receipt)>1 and receipt[-1]>receipt[0]:
        result['effective_hz']=round(float((len(receipt)-1)*1e9/(receipt[-1]-receipt[0])),2)
    if cam:
        result['rpc']=compare(receipt,[r['request_ns'] for r in cam])
        if lidar:
            t=np.array([r['rx_ns'] for r in lidar])
            near=receipt[nearest(receipt,t)]
            result['nearest_lidar_rx']=compare(near,t)
            result['lidar_with_camera_60ms']=int(np.sum(abs(near-t)<=60_000_000))
    if (out/'camera_requests.jsonl').is_file():
        calls,partial=rows(out,'camera_requests')
        result['request_counts']=dict(Counter(r['status'] for r in calls))
        result['error_codes']=dict(Counter(str(r['code']) for r in calls if r.get('code')))
        if partial:
            warn('CAMERA_REQUESTS_PARTIAL')
    return result


def audit(out, *, report_path=None):
    if not out.is_dir():
        raise ValueError('找不到采集目录')
    info = dict(schema=99, calibration_verified=False, imu_fusion_ready=False,
                camera_clock='HOST_REQUEST_RECEIVE_ONLY', warnings=[])
    warn = info['warnings'].append
    streams = {}
    for name in ('lidar','camera','imu'):
        data, partial = rows(out,name)
        streams[name] = data
        if partial or not data:
            warn(name+'_MISSING_OR_PARTIAL')
        note = info[name] = dict(receive=timing([r['rx_ns'] for r in data],1e-9))
        if data and 'source_ns' in data[0]:
            note['dds'] = timing([r['source_ns'] for r in data],1e-9)
            if len({r['publisher'] for r in data})>1:
                warn(name+'_PUBLISHER_CHANGED')
        status=out/(name+'.json')
        if status.exists():
            note['recorder']=json.loads(status.read_text())
            if note['recorder']['errors'] or note['recorder']['dds_lost']:
                warn(name+'_RECEIVER_ERRORS')
    lidar,cam,imu = (streams[k] for k in ('lidar','camera','imu'))
    stamps = [r['stamp_ns'] for r in lidar]
    info['lidar']['device'] = timing(stamps,1e-9)
    info['segments'] = [[i+1,j] for i,j in segments(stamps,155_000_000)]
    if len(info['segments'])>1:
        warn('LIDAR_DISCONTINUITY')
    if lidar:
        if len({r['frame'] for r in lidar})!=1:
            warn('LIDAR_FRAME_CHANGED')
        sample = []
        projection_checks=[]
        pairs=nearest([r['rx_ns'] for r in cam],np.array([r['rx_ns'] for r in lidar])) if cam else []

        for i in np.unique(np.linspace(0,len(lidar)-1,min(32,len(lidar)),dtype=int)):
            try:
                base, offsets, ch = packet(out,lidar[i])
                if cam:
                    check=projection(out,lidar[i],cam[pairs[i]],ch)
                    if check:
                        projection_checks.append(check)
                sample.append(dict(seq=lidar[i]['seq'],points=len(base),
                                   rings=len(np.unique(ch.get('ring',[]))),
                                   span_ms=round(float(offsets.max())*1e3,3)))
            except (ValueError,OSError) as e:
                warn(str(e))
        info['lidar']['point_time_samples']=sample
        info['camera']['projection_checks']=projection_checks
        if cam and not any(x['median_edge_px'] is not None for x in projection_checks):
            warn('NO_USABLE_PROJECTION_CHECK')
    info['camera'].update(camera_stats(out,cam,lidar,warn))
    if imu:
        imu,repeated,issues=imu_samples(imu)
        info['imu'].update(repeated_samples=repeated,unique_samples=len(imu))
        for issue in issues:
            if issue not in info['warnings']:
                warn(issue)
        ticks=np.array([r['tick'] for r in imu],dtype=np.int64)
        time_info = info['imu']['tick_ms_assumed']=timing(ticks,.001)
        if time_info.get('hz',0)<100 or time_info.get('max_ms',0)>30 or time_info['nonpositive']:
            warn('IMU_RATE_OR_GAP')
        gyro = np.asarray([r['gyro'] for r in imu],float)
        acc = np.asarray([r['accel'] for r in imu],float)
        static = np.linalg.norm(gyro,axis=1)<.04
        norm = np.linalg.norm(acc[static],axis=1)
        gravity = float(np.median(norm)) if len(norm) else None
        info['imu'].update(low_rotation_samples=int(static.sum()),gravity_norm=gravity)
        if gravity is None or not 9.2<gravity<10.5:
            warn('CHECK_STATIC_ACCEL')
        # Compare the device tick slope with host receipt across the session.
        elapsed=(imu[-1]['rx_ns']-imu[0]['rx_ns'])*1e-9
        if elapsed>1:
            ratio=float((ticks[-1]-ticks[0])*.001/elapsed)
            info['imu']['device_to_host_rate']=ratio
            if abs(ratio-1)>.02:
                warn('CHECK_IMU_TICK_UNIT')
        if not np.any(np.linalg.norm(gyro,axis=1)>.15):
            warn('NO_ROTATION_FOR_SYNC')
        if lidar:
            t=np.array([r['rx_ns'] for r in lidar])
            rx=np.array([r['rx_ns'] for r in imu])
            ids=nearest(rx,t)
            info['imu']['nearest_lidar_rx']=compare(rx[ids],t)
            # Diagnostic only. DDS delay and end-of-sweep latency are not clock calibration.
            info['imu']['tick_minus_lidar_start_at_receive']=compare(ticks[ids]*1000000,stamps)
    report_path=report_path or out/'audit.json'
    save(report_path,info)
    print('雷达连续区间（含首尾）',info['segments'][:10],'总段数',len(info['segments']))
    for name,field in [('lidar','device'),('camera','receive'),('imu','tick_ms_assumed')]:
        print(name,info[name].get(field,{}))
    print('IMU 同时刻重复测量',info['imu'].get('repeated_samples',0),
          '相机有效帧率',info['camera'].get('effective_hz','--'),
          '画面间隔超过 240 ms 次数',info['camera']['gaps_over_240ms'])
    print('需检查',info['warnings'][:10], '详细报告',report_path)
    return info
