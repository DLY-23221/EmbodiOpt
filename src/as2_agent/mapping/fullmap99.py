"""Stage 4. Offline GLIM geometry and loop diagnostics, no map installation or DDS."""
from pathlib import Path
import json
import re
import shutil
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from depth43 import TL,parameters
from wire43 import save
from as2_agent.mapping import occupancy99
from as2_agent.mapping import replay99
from as2_agent.mapping import sync99


def chunks(scans,inertial):
    """Ranges of recorded frames, half-open. Short LiDAR gaps require continuous IMU."""
    if not scans:
        return []
    limit=500_000_000 if inertial else 155_000_000
    cuts=[0]
    for i,(a,b) in enumerate(zip(scans,scans[1:]),1):
        if (a['publisher']!=b['publisher'] or a['frame']!=b['frame'] or
                not 0<b['stamp_ns']-a['stamp_ns']<=limit):
            cuts.append(i)
    return list(zip(cuts,cuts[1:]+[len(scans)]))


def time_shift(shift,reference,current):
    # Change in median host pairing only. It cannot verify sensor synchronization.
    def lag(a):
        try:
            x=float(a['imu']['tick_minus_lidar_start_at_receive']['median_ms'])
        except (KeyError,TypeError,ValueError):
            raise ValueError('缺少雷达与 IMU 时钟对照') from None
        if not np.isfinite(x):
            raise ValueError('无效的时钟差')
        return x
    return float(shift)+(lag(reference)-lag(current))*.001


def trial_mount(folder,root):
    """Explicit opt-in to reproduce the small-loop experiment. Never emit verified calibration."""
    from as2_agent.mapping import mount99
    report=json.loads((folder/'verification.json').read_text())
    trials=report.get('trials',[])
    if (report.get('reference_status')!='CANDIDATE_ONLY' or report.get('reference_issues')
            or not trials or any(k.get('status')!='CONSISTENT_ONLY' for k in trials)):
        raise ValueError('需要独立采集一致的 mount_check_* 复核目录')
    used=set()
    ref=root/Path(report['reference']).name
    source,fit=mount99.reference_fit(ref,root,used)
    if source!=report['source'] or fit['status']!='CANDIDATE_ONLY' or fit['issues']:
        raise ValueError('复核记录与参考标定不一致')
    for k in trials:
        mount99.register_capture(root,k['source'],used)
    base=root/source
    if json.loads((base/'session.json').read_text()).get('calibration')!=parameters():
        raise ValueError('参考采集雷达配置不一致')
    transform=fit['lever']['translation_m']+fit['rotation_xyzw']
    return transform,fit['tick_to_lidar_seconds'],json.loads((base/'audit.json').read_text())


def match_scans(tr,scans):
    stamps=np.array([s['stamp_ns'] for s in scans],dtype=np.int64)
    ids=sync99.nearest(stamps,np.rint(tr[:,0]*1e9).astype(np.int64))
    if np.any(abs(tr[:,0]-stamps[ids]*1e-9)>.002) or np.any(np.diff(ids)!=1):
        raise ValueError('GLIM 输出位姿缺失或时间不匹配')
    gaps=np.flatnonzero(np.diff(stamps[ids])>155_000_000).tolist()
    # Preserve the single-segment trajectory validator. No interpolation across cuts.
    for block in np.split(tr,np.add(gaps,1).astype(int)):
        replay99.trajectory(block)
    return ids,gaps


def graph_info(text):
    lines=text.splitlines()
    header={k:int(v) for k,v in (line.split(':') for line in lines[:3])}
    n=header['num_submaps']
    pairs=[tuple(sorted(map(int,line.split()[-2:]))) for line in lines[3:]
           if line.startswith('matching_cost ')]
    if (n<1 or len(pairs)!=header['num_matching_cost_factors']
            or any(not 0<=a<b<n for a,b in pairs)):
        raise ValueError('GLIM 子图或约束编号不一致')
    distant=sorted({(a,b) for a,b in pairs if b-a>=2})
    return dict(header,nonlocal_pairs=[list(x) for x in distant],
                ends_linked=(0,n-1) in distant)


def submap_points(folder):
    lines=(folder/'data.txt').read_text().splitlines()
    start=next(i+1 for i,s in enumerate(lines) if s.strip()=='T_world_origin:')
    t=np.loadtxt(lines[start:start+4])
    pts=np.fromfile(folder/'points_compact.bin',dtype='<f4').reshape(-1,3)
    if (not len(pts) or not np.isfinite(pts).all() or t.shape!=(4,4)
            or not np.isfinite(t).all() or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=.0001)):
        raise ValueError('子图点云或位姿异常')
    return pts@t[:3,:3].T+t[:3,3]


def register(target,source,initial=None):
    """Point-to-plane ICP. Hold out source points from this fit to check overlap."""
    from as2_agent.mapping.refine99 import _planes
    bad=dict(usable=False)
    if min(len(source),len(target))<500:
        return dict(bad,reason='SPARSE')
    rng=np.random.default_rng(42)
    p=target[rng.choice(len(target),min(28000,len(target)),replace=False)]
    q=source[rng.choice(len(source),min(14000,len(source)),replace=False)]
    tree,good,norm=_planes(p)
    r,t=(np.eye(3),np.zeros(3)) if initial is None else initial
    test=q[::4]
    q=q[np.arange(len(q))%4!=0]
    for radius in (.32,.14,.07):
        for _ in range(12):
            x=q@r.T+t
            dist,ids=tree.query(x,distance_upper_bound=radius)
            use=(dist<radius)&good[ids.clip(max=tree.n-1)]
            if use.mean()<.15 or use.sum()<100:
                return dict(bad,reason='LOW_OVERLAP')
            u=x[use]
            n=norm[ids[use]]
            err=np.sum((u-p[ids[use]])*n,axis=1)
            w=1/np.sqrt(1+(err/(.25*radius))**2)
            j=np.column_stack((n,np.cross(u,n)))*w[:,None]
            step,_,_,sv=np.linalg.lstsq(j,-err*w,rcond=None)
            if sv[-1]<.003*sv[0]:
                return dict(bad,reason='WEAK_GEOMETRY')
            dr=Rotation.from_rotvec(step[3:]).as_matrix()
            t=dr@t+step[:3]
            r=dr@r
            if np.linalg.norm(step)<.00005:
                break
    distance=tree.query(test@r.T+t)[0]
    overlap=float(np.mean(distance<.10))
    median=float(np.median(distance))
    return dict(usable=overlap>=.60 and median<=.055,overlap_10cm=overlap,median_m=median,
                translation=t.tolist(),rotation=r.tolist())


def relative(tr,i,j):
    a,b=Rotation.from_quat(tr[[i,j],4:]).as_matrix()
    return a.T@b,a.T@(tr[j,1:4]-tr[i,1:4])


def compare_pair(folder,scans,ids,before,after,i,j,*,gap=False):
    # i and j denote single scans. Each must have its own *continuous* next pose.
    def scan(k):
        p=replay99.points(folder,scans[ids[k]])
        r,t=relative(after,k,k+1)
        return occupancy99.correct(p,np.eye(3),np.zeros(3),r,t,after[k+1,0]-after[k,0])
    result=register(scan(i),scan(j),relative(before,i,j) if gap else None)
    result['seq']=[scans[ids[k]]['seq'] for k in (i,j)]
    if not result['usable']:
        return result
    r,t=np.array(result['rotation']),np.array(result['translation'])
    for name,tr in [('before',before),('after',after)]:
        pred,xyz=relative(tr,i,j)
        # Compare body centres, not laser origins, in the first observation's axes.
        delta=xyz-t-(pred-r)@TL
        result[name+'_xy_m']=float(np.linalg.norm(delta[:2]))
        result[name+'_z_m']=float(delta[2])
        result[name+'_deg']=float(np.rad2deg(Rotation.from_matrix(pred.T@r).magnitude()))
    return result


def agrees(result):
    return (result.get('usable') and result['after_xy_m']<=.10
            and abs(result.get('after_z_m',0))<=.08 and result['after_deg']<=3.)


def loop_supported(graph,pairs,extent):
    return (graph['ends_linked'] and extent>=1. and sum(agrees(p) for p in pairs)>=2
            and all(agrees(p) for p in pairs if p['usable']))


def review(folder,scans,ids,gaps,before,after,graph):
    checks=[]
    valid=set(range(len(ids)-1))-set(gaps)
    for i in gaps:
        check=dict(left=scans[ids[i]]['seq'],right=scans[ids[i+1]]['seq'],
                   gap_ms=round((after[i+1,0]-after[i,0])*1e3,3))
        if i-1 in valid and i+1 in valid:
            check.update(compare_pair(folder,scans,ids,before,after,i-1,i+1,gap=True))
        else:
            check.update(usable=False,reason='MISSING_BRACKET')
        checks.append(check)
    pairs=[]
    # Do not search the middle of a run for an easier endpoint. A moved finish
    # is allowed: compare relative transforms instead of pinning the endpoints.
    t=after[:,0]
    r=Rotation.from_quat(after[:,4:])
    slow=((np.linalg.norm(np.diff(after[:,1:4],axis=0),axis=1)<.015)&
          ((r[:-1].inv()*r[1:]).magnitude()<.02))
    def ends(order,k):
        result=[]
        for i in order:
            if abs(t[i]-t[k])>3.:
                break
            if i in valid and slow[i] and (not result or abs(t[i]-t[result[-1]])>.38):
                result.append(i)
                if len(result)==3:
                    break
        return result
    for i,j in zip(ends(range(len(t)-1),0),ends(range(len(t)-2,-1,-1),-1)):
        if t[j]-t[i]>4:
            pairs.append(compare_pair(folder,scans,ids,before,after,i,j))
    extent=float(np.linalg.norm(after[:,1:3]-after[0,1:3],axis=1).max())
    return dict(gap_checks=checks,endpoint_checks=pairs,extent_from_start_m=extent,
                loop_supported=bool(loop_supported(graph,pairs,extent)),
                gaps_supported=all(agrees(k) for k in checks))


def leveled(tr,level,origin):
    rot=Rotation.from_quat(tr[:,4:]).as_matrix()
    axes=level@rot[0].T
    shift=origin-axes@tr[0,1:4]
    centres=tr[:,1:4]@axes.T+shift-(axes@rot)@TL
    return axes,shift,centres


def picture_ids(scans,cameras):
    if not cameras:
        return [None]*len(scans)
    rx=np.array([k['rx_ns'] for k in cameras],dtype=np.int64)
    times=np.array([k['rx_ns'] for k in scans],dtype=np.int64)
    valid=np.flatnonzero(np.diff(rx)<0)
    if len(valid):
        return [None]*len(scans)
    nearest=sync99.nearest(rx,times)
    return [cameras[j]['seq'] if abs(t-rx[j])<=60_000_000 else None
            for t,j in zip(times,nearest)]


def viewer(folder,dest,rows,poses,pixels,shape,info):
    cams=picture_ids(rows,sync99.rows(folder,'camera')[0])
    frames=[[int(x),int(y),r['seq'],round((r['stamp_ns']-rows[0]['stamp_ns'])*1e-9,3),
             c,round(float(px),3),round(float(py),3),round(float(np.rad2deg(yaw)),1)]
            for (x,y),r,c,(px,py,yaw) in zip(pixels,rows,cams,poses)]
    data=dict(camera=(folder/'camera').resolve().as_uri()+'/',width=shape[1],height=shape[0],
              frames=frames,loop=info['loop_supported'],maps=info['graph']['num_submaps'],
              gaps=len(info['gap_checks']))
    page=Path(__file__).with_suffix('.html').read_text()
    (dest/'index.html').write_text(page.replace('__REPLAY__',json.dumps(data,allow_nan=False)))
    return sum(c is not None for c in cams)


def geometry(dest,folder,ids,scans,gaps,before,after,info):
    graph=info['graph']
    row=scans[ids[0]]
    # Registered submaps in the same floor frame as stage 5.
    level,origin=occupancy99.floor_transform(replay99.points(folder,row))
    _,_,raw=leveled(before,level,origin)
    axes,shift,path=leveled(after,level,origin)
    rotations=axes@Rotation.from_quat(after[:,4:]).as_matrix()
    poses=np.column_stack((path[:,:2],np.arctan2(rotations[:,1,0],rotations[:,0,0])))
    np.savez(dest/'poses.npz',stamp=after[:,0],scan_seq=[scans[i]['seq'] for i in ids],
             rotations=rotations,origins=path+rotations@TL,body_xy_yaw=poses,
             before_xyz=raw,after_xyz=path,gap_after_index=np.array(gaps,dtype=int))
    folders=[dest/'graph'/f'{i:06d}' for i in range(graph['num_submaps'])]
    count=sum((s/'points_compact.bin').stat().st_size//12 for s in folders)
    blocks=(submap_points(s)@axes.T+shift for s in folders)
    return write_geometry(dest,folder,[scans[i] for i in ids],poses,raw,path,gaps,info,count,blocks)


def write_geometry(dest,folder,rows,poses,raw,path,gaps,info,count,blocks):
    header=('ply\nformat binary_little_endian 1.0\ncomment metres, forward left up\n'
            f'element vertex {count}\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
    ply=dest/'global.ply'
    lo,hi=path[:,:2].min(0),path[:,:2].max(0)
    with ply.open('wb') as out:
        out.write(header.encode('ascii'))
        for p in blocks:
            out.write(p.astype('<f4').tobytes())
            lo=np.minimum(lo,p[:,:2].min(0))
            hi=np.maximum(hi,p[:,:2].max(0))
    if ply.stat().st_size!=len(header)+count*12:
        raise ValueError('子图点云长度不符')
    cloud=np.memmap(ply,'<f4','r',offset=len(header),shape=(count,3))
    pixels,shape=preview(dest,cloud,lo,hi,raw,path,gaps)
    photos=viewer(folder,dest,rows,poses,pixels,shape,info)
    return dict(camera_pairs=photos,points=count,xy_min_m=lo.tolist(),xy_max_m=hi.tolist(),
                max_correction_m=float(np.linalg.norm(path-raw,axis=1).max()))


def preview(dest,cloud,lo,hi,raw,path,gaps):
    # Look down, +X up and +Y left. Thin the display only, never the PLY.
    scale=min(80.,1540./max(.1,float(np.max(hi-lo))))
    height,width=np.ceil((hi-lo)*scale).astype(int)+80
    width=max(width,900)
    image=np.full((height+76,width,3),(36,27,21),np.uint8)
    def uv(xy):
        return np.rint((hi-xy)[:,::-1]*scale+[40,104]).astype('int32')
    for i in range(0,len(cloud),200000):
        p=cloud[i:i+200000]
        pts=uv(p[(p[:,2]>.15)&(p[:,2]<1.9),:2])
        image[pts[:,1],pts[:,0]]=(209,213,208)
    for centres,color,thick in [(raw,(60,155,248),2),(path,(190,221,65),3)]:
        q=uv(centres[:,:2])
        for part in np.split(q,np.add(gaps,1).astype(int)):
            cv2.polylines(image,[part],False,color,thick,cv2.LINE_AA)
    for i in gaps:
        cv2.circle(image,tuple(q[i]),8,(120,90,248),2,cv2.LINE_AA)
    cv2.circle(image,tuple(q[0]),11,(255,255,255),2,cv2.LINE_AA)
    cv2.drawMarker(image,tuple(q[-1]),(190,221,65),cv2.MARKER_CROSS,14,2)
    for label,x,color in [('AS2   /   GLIM',24,(255,255,255)),('Odom',212,(60,155,248)),
                          ('Optimized',322,(190,221,65)),('LiDAR gap',480,(120,90,248)),
                          ('O start    + end',645,(245,245,245))]:
        cv2.putText(image,label,(x,32),0,.65,color,2,cv2.LINE_AA)
    cv2.putText(image,'Geometry only    |    z = 0.15 to 1.90 m    |    +X up    +Y left',
                (24,66),0,.54,(190,178,167),1,cv2.LINE_AA)
    cv2.line(image,(width-150,63),(width-150+round(scale),63),(255,255,255),3)
    cv2.putText(image,'1 m',(width-60,68),0,.5,(255,255,255),1,cv2.LINE_AA)
    if not cv2.imwrite(str(dest/'route.png'),image):
        raise OSError('无法写入轨迹图')
    return q,image.shape


def restart_config(path):
    # A new IMU estimator after the dropout. Keep the ordinary 3 s startup intact.
    text,n=re.subn(r'("initialization_window_size"\s*:\s*)3\.0\b',r'\g<1>0.8',path.read_text())
    if n!=1:
        raise ValueError('无法确认 GLIM 惯性重启窗口')
    path.write_text(text)


def solve(folder,dest,scans,cal,*,restart=False):
    dest.mkdir(mode=0o700)
    imu,alignment=[],None
    if cal:
        scans,imu,alignment=replay99.aligned_input(folder,cal,scans)
        if len(scans)<60:
            raise ValueError('惯性初始化可用扫描不足')
    mode='imu' if imu else 'lidar'
    replay99.config(dest/'config',cal,indoor=True)
    if restart and imu:
        restart_config(dest/'config/config_odometry_cpu.json')
        alignment['restart_window_s']=.8
    print('GLIM 室内全局优化',dest,mode,len(scans),'帧',flush=True)
    replay99.child([dest/'config',dest/'graph',mode],dest,
                   lambda f:replay99.stream(f,folder,scans,imu))
    graph=graph_info((dest/'graph/graph.txt').read_text())
    before,after=[np.loadtxt(dest/'graph'/f'{x}_lidar.txt',ndmin=2) for x in ('odom','traj')]
    if before.shape!=after.shape or before.shape[1]!=8 or not len(after) or not np.allclose(
            before[:,0],after[:,0],rtol=0,atol=1e-6):
        raise ValueError('GLIM 优化前后时间不一致')
    ids,gaps=match_scans(after,scans)
    match_scans(before,scans)
    info=dict(mode=mode,alignment=alignment,candidate_only=True,calibration_verified=False,
              graph=graph,trajectory_frames=len(after),first_pose_seq=scans[ids[0]]['seq'],
              last_pose_seq=scans[ids[-1]]['seq'],input_frames=len(scans))
    info.update(review(folder,scans,ids,gaps,before,after,graph))
    save(dest/'loop.json',info)
    info.update(geometry(dest,folder,ids,scans,gaps,before,after,info))
    save(dest/'loop.json',info)
    return info


def report(out,data):
    save(out/'full_map.json',data)
    lines=['# 笨笨 · 实验室三维建图与回环复核','',f"输入 `{data['source']}`，雷达 {data['scans']} 帧。",
           '仅用于离线复核。未发布运行地图。分段结果使用各自的坐标原点，不可直接叠加。','']
    if data.get('trial_mount'):
        lines.append('本轮允许使用候选 IMU 安装参数，外参尚未完成独立实测标定。')
    if 'estimated_shift_s' in data:
        lines.append(f"相对时间估计从 {data['reference_shift_s']:.6f} 秒变为 {data['estimated_shift_s']:.6f} 秒，使用接收时间差做近似修正。")
    if data.get('fallback'):
        lines.extend(['','已回退到纯雷达。'+data['fallback']])
    if data.get('joined',{}).get('supported'):
        j=data['joined']
        lines.extend(['','## 双段拼接通过本次内部复核','',
                      '[整趟回放](joined/index.html) · [三维点云](joined/global.ply) · [配准证据](joined/join.json)',
                      '', '![拼接路线](joined/route.png)','',
                      f"记录 {j['trajectory_frames']} 帧位姿，配对 {j['camera_pairs']} 张画面。"
                      '仅用断点两侧点云估计两张图的相对变换。首尾单独检验，未在断点插值。',
                      '', '| 比较 | 帧号 | 10 cm 内重合率 | 平面差 cm | 角度差 ° |',
                      '|---|---|---:|---:|---:|'])
        for label,rows in [('断点',j['bridge']),('首尾',j['return_checks'])]:
            for r in rows:
                if r['usable']:
                    lines.append(f"| {label} | {r['seq']} | {r['overlap_10cm']:.1%} | {r['after_xy_m']*100:.2f} | {r['after_deg']:.2f} |")
    elif 'single_loop_supported' in data:
        lines.extend(['','本轮单段首尾复核有支持。' if data['single_loop_supported'] else '未确认单段完整回环，需复核分段或首尾观测。'])
    for k in data['parts']:
        name=k['name']
        lines.extend(['',f"## {name}　原始帧 {k['first']} 至 {k['last']}",''])
        if 'status' in k:
            lines.append(k['status'])
            continue
        g=k['graph']
        lines.extend([f"使用 {'雷达与候选 IMU' if k['mode']=='imu' else '纯雷达'}。"
                      f"共 {g['num_submaps']} 张子图，{len(g['nonlocal_pairs'])} 对非相邻子图有约束。"
                      f"首尾复核{'有支持' if k['loop_supported'] else '证据不足'}。{'断点需复核。' if not k['gaps_supported'] else ''}",
                      '',f"[地图和现场画面回放]({name}/index.html) · [三维点云]({name}/global.ply) · [计算明细]({name}/loop.json)",
                      '',f"![几何与轨迹]({name}/route.png)",'',
                      '| 检查 | 点云帧号 | 优化前平面差 cm | 优化后平面差 cm | 优化后角度差 ° |',
                      '|---|---|---:|---:|---:|'])
        for label,checks in [('首尾',k['endpoint_checks']),('断点',k['gap_checks'])]:
            for p in checks:
                seq=p.get('seq') or [p['left'],p['right']]
                values=' | '.join(f'{p[x]*m:.2f}' if x in p else '待复核' for x,m in
                                  [('before_xy_m',100),('after_xy_m',100),('after_deg',1)])
                lines.append(f'| {label} | {seq[0]} / {seq[1]} | {values} |')
    lines+=['','平面差来自同次采集的轨迹相对变换与点云配准的比较，不能代表绝对精度。'
            '回环复核只检查首尾局部几何与约束，不能证明已经覆盖全部区域。轨迹图不表示可通行范围。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def run(folder,checks,root,mount=None):
    if not (replay99.BUILD/'glim99').is_file():
        raise ValueError('请先安装项目 GLIM')
    if shutil.disk_usage(folder).free<2*1024**3:
        raise ValueError('离线处理可用空间不足 2 GiB，采集记录保留')
    meta=json.loads((folder/'session.json').read_text())
    if meta.get('schema')!=99 or meta.get('calibration')!=parameters():
        raise ValueError('采集格式或雷达配置不一致')
    scans,partial=sync99.rows(folder,'lidar')
    if partial or not scans:
        raise ValueError('雷达索引不完整，保留原始记录')
    out=Path(tempfile.mkdtemp(prefix='full_',dir=root)).resolve()
    print('第四阶段候选图目录',out,flush=True)
    data=dict(candidate_only=True,source=str(folder),scans=len(scans),parts=[],
              warnings=checks['warnings'],trial_mount=str(mount) if mount else None)
    cal=None
    if mount:
        transform,ref_shift,ref=trial_mount(mount,root)
        try:
            shift=time_shift(ref_shift,ref,checks)
            data.update(reference_shift_s=ref_shift,estimated_shift_s=shift)
            cal=(transform,shift)
        except ValueError as exc:
            data['fallback']=str(exc)
    report(out,data)
    def attempt(start,end,candidate,*,restart=False):
        name=f"part_{len(data['parts'])+1:03d}"
        entry=dict(name=name,first=start+1,last=end)
        data['parts'].append(entry)
        if end-start<20:
            entry['status']='不足 20 帧，保留原始数据。'
        else:
            try:
                if restart:
                    entry.update(solve(folder,out/name,scans[start:end],candidate,restart=True))
                else:
                    entry.update(solve(folder,out/name,scans[start:end],candidate))
            except (ValueError,RuntimeError,OSError,np.linalg.LinAlgError) as exc:
                entry['status']=str(exc)
                print(name,'处理未完成',exc,flush=True)
        report(out,data)
        if 'status' not in entry:
            print(name,'首尾复核','有支持' if entry['loop_supported'] else '待确认',
                  '断点数',len(entry['gap_checks']),'复核通过',sum(agrees(p) for p in entry['gap_checks']),
                  '本机回放',(out/name/'index.html').as_uri(),flush=True)
        return entry
    intervals=chunks(scans,cal is not None)
    cut=None
    if cal and len(intervals)==1 and 'IMU_RATE_OR_GAP' in checks['warnings']:
        from as2_agent.mapping import join99
        cut=join99.split(folder,scans,cal[1])
        if cut:
            print('IMU 与雷达共同中断，分别建图并用实测点云复核',cut,cut+1,flush=True)
            intervals=[(0,cut),(cut,len(scans))]
            data['split_after_seq']=cut
    for start,end in intervals:
        result=attempt(start,end,cal,restart=(start==cut))
        if cal and end-start>=20 and ('status' in result or not result['gaps_supported']):
            print('本段惯性候选未完成或断点复核未通过，另存连续雷达段。',flush=True)
            for lo,hi in chunks(scans[start:end],False):
                attempt(start+lo,start+hi,None)
    if cut and len(data['parts'])==2 and all('status' not in k and k['gaps_supported'] for k in data['parts']):
        try:
            paths=[out/k['name'] for k in data['parts']]
            data['joined']=join99.join(folder,scans,paths,out/'joined',cal[1])
        except (ValueError,RuntimeError,OSError,np.linalg.LinAlgError) as exc:
            print('拼接待复核',exc)
            data['joined']=dict(supported=False,error=str(exc))
    data['single_loop_supported']=(len(data['parts'])==1 and
             all('status' not in k and k['loop_supported'] and k['gaps_supported'] for k in data['parts']))
    report(out,data)
    if data.get('joined',{}).get('supported'):
        print('两段配准与留出的首尾复核通过，整趟回放',(out/'joined/index.html').as_uri())
    else:
        print('单段首尾复核有支持。' if data['single_loop_supported'] else '未确认单段完整回环，保留各段结果。')
    print('第四阶段报告',out/'summary.md')
    return int(not any('status' not in k for k in data['parts']))
