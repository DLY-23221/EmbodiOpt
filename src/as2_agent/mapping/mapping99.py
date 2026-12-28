"""AS2 continuous mapping CLI. No motion publisher, follow runtime or automatic promotion."""
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

import cv2
import numpy as np
import host43
from depth43 import parameters, project_pair
from link43 import xyz
from wire43 import cdr_header,save

from as2_agent import ROOT
SESSIONS=ROOT/'reports/mapping99'
ROLES=('lidar','camera','imu')
RESERVE=3*1024**3


def recent(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def preview(out, state, overlay):
    seq=state['camera'].get('count',0)
    pic=cv2.imread(str(out/'camera'/f'{seq:09d}.jpg')) if seq else None
    if pic is None:
        pic=np.zeros((540,960,3),np.uint8)
    else:
        pic=cv2.resize(pic,(960,540))
    scan=state['lidar'].get('count',0)
    paired=abs(state['camera'].get('last_rx_ns',0)-state['lidar'].get('last_rx_ns',0))<=60_000_000
    if overlay and seq and scan and paired:
        raw=(out/'lidar'/f'{scan:09d}.cdr').read_bytes()
        p=xyz(raw,cdr_header(raw)[0])
        _,body,uv,_=project_pair(p[::4])
        u,v=(uv//2).T
        valid=(u>=0)&(v>=0)&(u<959)&(v<539)
        u,v=u[valid],v[valid]
        colors=cv2.applyColorMap(np.clip(body[valid,0]*36,0,255).astype('uint8'),cv2.COLORMAP_TURBO) if len(u) else None
        if colors is not None:
            for du,dv in ((0,0),(1,0),(0,1),(1,1)):
                pic[v+dv,u+du]=colors[:,0]
    return pic


def calibration_cue(elapsed):
    """Two comparable sets of operator prompts. No motion commands."""
    if elapsed<5 or elapsed>=55:
        return '保持静止'
    phase=(elapsed-5)%25
    if phase<8:
        return '遥控器支持时，缓慢俯仰并回正'
    if phase<16:
        return '遥控器支持时，缓慢向两侧倾斜并回正'
    return '缓慢向左右转向并回正'


def minutes_left(free,rate=26_000_000):
    return max(0,free-RESERVE)/rate/60.


def monitor(a,out,proc):
    origin=time.monotonic()
    start=None
    printed=-1
    initial_free=shutil.disk_usage(out).free
    overlay=True
    while True:
        now=time.monotonic()
        state={k:recent(out/(k+'.json')) for k in ROLES}
        lag={k: now-s['last_rx_ns']*1e-9 if s.get('last_rx_ns') else math.inf for k,s in state.items()}
        absent=[k for k in ROLES if lag[k]>1.5]
        if start is None and not absent:
            start=now
            print('三路正在记录。预览使用各路最新帧，时间同步请看离线报告。',flush=True)
        elapsed=now-start if start is not None else 0.
        text='  '.join(f"{k} {s['count']} ({lag[k]:.2f}s)" if s.get('count') else f"{k} waiting"
                       for k,s in state.items())
        free=shutil.disk_usage(out).free
        budget=''
        if getattr(a,'full_lab',False):
            rate=max(26_000_000,(initial_free-free)/max(elapsed,10.))
            remaining=minutes_left(free,rate)
            budget=f"   Disk ~{remaining:.1f} min"+("   RETURN" if remaining<2 else "")
        if printed!=int(now-origin):
            if start is not None and getattr(a,'calibrate',False) and a.seconds==60:
                print('采集提示',calibration_cue(elapsed))
            print(f'{elapsed:.1f}s  {text}  {free/2**30:.1f} GiB{budget}',flush=True)
            printed=int(now-origin)
        if free<RESERVE:
            return 'DISK_RESERVE'
        for k,p in proc.items():
            if p.poll() is not None:
                return 'WORKER_EXIT_'+k
        if start is None and now-origin>20:
            return 'NO_INPUT_'+'_'.join(absent)
        if start is not None and max(lag.values())>15:
            return 'DISCONNECTED_'+'_'.join(absent)
        if a.seconds and elapsed>=a.seconds:
            return 'DURATION'
        if a.no_preview:
            time.sleep(.2)
            continue
        try:
            pic=preview(out,state,overlay)
        except (ValueError,OSError,cv2.error) as exc:
            print('预览暂时不可用，三路原始数据继续写入',exc,flush=True)
            overlay=False
            pic=np.zeros((540,960,3),np.uint8)
        cv2.rectangle(pic,(0,0),(960,52),(15,15,15),-1)
        cv2.putText(pic,text,(10,21),0,.57,(0,120,255) if absent else (60,220,120),1,cv2.LINE_AA)
        cv2.putText(pic,f"Q save   L lidar overlay    {elapsed:.1f}s   waiting: {','.join(absent) or '-'}{budget}",
                    (10,44),0,.55,(245,245,245),1,cv2.LINE_AA)
        cv2.imshow('AS2 read only',pic)
        key=cv2.waitKey(110)&255
        if key in (27,ord('q'),ord('Q')) or cv2.getWindowProperty('AS2 read only',cv2.WND_PROP_VISIBLE)<1:
            return 'OPERATOR'
        if key in (ord('l'),ord('L')):
            overlay=not overlay


def capture(a):
    from as2_agent.mapping import sync99
    if getattr(a,'full_lab',False):
        from as2_agent.mapping import fullmap99
        if a.verify_imu or a.calibrate:
            raise ValueError('完整建图和标定采集请分开执行')
        if a.trial_mount:
            fullmap99.trial_mount(a.trial_mount,SESSIONS)
        if not (ROOT/'build/glim99/glim99').is_file():
            raise ValueError('请先安装项目 GLIM')
        print('完整实验室走查。首尾同一视角各停稳约 6 秒，沿途在设备区和门前后短暂停留。')
    elif getattr(a,'trial_mount',None):
        raise ValueError('--trial-mount 仅用于 --full-lab 离线候选图')
    if a.verify_imu:
        from as2_agent.mapping import mount99
        mount99.reference_fit(a.verify_imu,SESSIONS,set())
        a.calibrate=True
    if not re.fullmatch('[A-Za-z0-9_.:-]{1,15}',a.interface) or not 0<=a.domain<=232:
        raise ValueError('网卡或 DDS 域无效')
    if a.seconds is not None and (not math.isfinite(a.seconds) or a.seconds<=0):
        raise ValueError('--seconds 必须为正数')
    nic=host43.nic(a.interface)
    if nic['carrier']!=1 or not nic['has_ipv4'] or nic.get('pci_fault'):
        raise ValueError(f'有线网卡尚未就绪 {nic}')
    if not a.no_preview and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        raise ValueError('没有图形会话，请加 --no-preview')
    out=SESSIONS/('capture_'+datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8])
    out.mkdir(mode=0o700,parents=True)
    if shutil.disk_usage(out).free<RESERVE:
        raise ValueError('可用空间不足 3 GiB')
    if getattr(a,'full_lab',False):
        print(f'按近期写入量预估可采集约 {minutes_left(shutil.disk_usage(out).free):.1f} 分钟。Disk 是磁盘余量估算，无固定时长。')
    before=host43.counters(a.interface)
    meta=dict(schema=99,nic=nic,domain=a.domain,created=datetime.now().astimezone().isoformat(),
              clock='monotonic_ns',calibration=parameters(),status='RECORDING')
    save(out/'session.json',meta)
    print('只读连续采集，原图和原始点云仅存本机',out,'\n按 Q 或 Ctrl+C 保存，L 切换雷达投影。',flush=True)
    if a.calibrate:
        print('标定采集。首尾停稳，前后半段各做一次缓慢俯仰、侧倾和左右转向。仅用遥控器已有的姿态功能，程序不控制运动。',flush=True)
    proc={}
    end='ERROR'
    try:
        if not a.no_preview:
            cv2.namedWindow('AS2 read only',cv2.WINDOW_NORMAL)
        # Let LowState accumulate before the first complete LiDAR revolution.
        # Start the other readers even if no IMU packet arrives.
        for role in ('imu','camera','lidar'):
            if role=='lidar':
                until=time.monotonic()+.75
                while time.monotonic()<until and proc['imu'].poll() is None:
                    if recent(out/'imu.json').get('count',0)>=100:
                        break
                    time.sleep(.02)
            proc[role]=subprocess.Popen([sys.executable,'-I','-S','-u',ROOT/'core/capture99.py',
                        role,'--out',out,'--interface',a.interface,'--domain',str(a.domain)],
                        start_new_session=True)
        end=monitor(a,out,proc)
    except KeyboardInterrupt:
        end='OPERATOR'
    finally:
        (out/'STOP').touch()
        for p in proc.values():
            try:
                p.wait(timeout=4)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        if not a.no_preview:
            cv2.destroyAllWindows()
        meta.update(status=end,ended=datetime.now().astimezone().isoformat(),
                    exits={k:p.returncode for k,p in proc.items()},
                    network_delta=host43.diff(before,host43.counters(a.interface)))
        save(out/'session.json',meta)
    print('采集结束',end,meta['exits'],out)
    audit=sync99.audit(out)
    ok=end in ('OPERATOR','DURATION') and not any(meta['exits'].values())
    if not ok or any(not audit[k]['receive']['count'] for k in ROLES):
        return 1
    if getattr(a,'full_lab',False):
        return fullmap99.run(out,audit,SESSIONS,a.trial_mount)
    if a.calibrate:
        from as2_agent.mapping import calibrate99
        return calibrate99.run([out],SESSIONS,capture_checks=audit,
                               refine=bool(a.verify_imu),reference=a.verify_imu)
    return 0


def session(folder):
    if folder is None:
        choices=sorted(SESSIONS.glob('capture_*/session.json'))
        if not choices:
            raise ValueError('没有本机连续采集记录')
        folder=choices[-1].parent
    if recent(folder/'session.json').get('status') in (None,'RECORDING'):
        raise ValueError('没有已结束的采集记录')
    print('读取',folder)
    return folder.resolve()


def register(sub):
    rec=sub.add_parser('capture',help='只读连续录制三路原始数据，按 Q 保存')
    rec.add_argument('--interface',default='enp129s0')
    rec.add_argument('--domain',type=int,default=0)
    rec.add_argument('--seconds',type=float,help='三路就绪后的时长，默认持续到手动结束')
    rec.add_argument('--no-preview',action='store_true')
    rec.add_argument('--calibrate',action='store_true',help='采集结束后自动离线标定本次记录，不写入运行参数')
    rec.add_argument('--verify-imu',type=Path,metavar='REFERENCE',help='结束后用本次记录复核指定单组标定目录')
    rec.add_argument('--full-lab',action='store_true',help='结束后自动运行第四阶段全场建图与回环复核')
    rec.set_defaults(action99=capture)
    nav=sub.add_parser('navigation-map',help='第五阶段，生成离线三维占据和二维导航候选')
    nav.add_argument('--folder',type=Path,required=True,help='第四阶段已复核的 joined 或 part_* 目录')
    nav.add_argument('--sections',type=Path,help='可选，和轨迹版本绑定的通道截面 JSON')
    nav.set_defaults(action99=offline)
    stage=sub.add_parser('stage6',help='离线验证门口、狭窄通道和跨次重定位')
    stage.add_argument('--folder',required=True,type=Path,help='第五阶段含 sections.json 的离线候选目录')
    stage.add_argument('--door',choices=('UNKNOWN','CLOSED','OPEN'),default='UNKNOWN',help='历史采集时会议室门状态')
    stage.add_argument('--queries',type=Path,help='独立的静止三帧记录根目录')
    stage.add_argument('--near',type=Path,help='可选，只做离线对照的近场 diagnostic.json')
    stage.set_defaults(action99=offline)
    semantic=sub.add_parser('stage7',help='标注巡检区域、参考照片和观察站位，仅离线候选')
    semantic.add_argument('--folder',type=Path,required=True,help='人工修订后的导航图')
    semantic.add_argument('--marks',type=Path,required=True,help='与原图轨迹绑定的区域、图片标注与巡检视角')
    semantic.set_defaults(action99=offline)
    view=sub.add_parser('stage7-check',help='人工站定后只读复核观察点，保存三帧原图和点云')
    view.add_argument('--folder',type=Path,required=True,help='第七阶段语义图目录')
    view.add_argument('--station',required=True,help='观察点，例如 MEETING-C 或 CART-L')
    view.add_argument('--interface',default='enp129s0')
    view.add_argument('--domain',type=int,default=0)
    view.add_argument('--replay',type=Path,help='离线复核三帧记录，旧图须同一相机标定')
    view.set_defaults(action99=offline)
    patrol=sub.add_parser('stage8',help='复核三个会议室实拍视角并生成独立巡检图')
    patrol.add_argument('--folder',type=Path,required=True)
    patrol.add_argument('--meeting',type=Path,nargs=3,required=True,metavar='QUERY')
    patrol.set_defaults(action99=offline)
    clean=sub.add_parser('clean-map',help='本机手工修订二维占用并重新复核通道，仅候选图')
    clean.add_argument('--folder',type=Path,required=True,help='含通道截面的候选地图')
    mode=clean.add_mutually_exclusive_group()
    mode.add_argument('--edits',type=Path,help='从编辑网页导出的 JSON，省略时生成编辑页')
    mode.add_argument('--run',type=Path,help='叠加同版底图的实机记录目录，按当前占用增量标注')
    clean.add_argument('--seq',type=int,help='定位到实机记录中的帧号，默认最后一帧有效位姿')
    clean.add_argument('--door',choices=('UNKNOWN','CLOSED','OPEN'),default='UNKNOWN')
    clean.set_defaults(action99=offline)
    full=sub.add_parser('full-map',help='仅离线，重放完整采集并检查 GLIM 全局优化')
    full.add_argument('--folder',type=Path,required=True,help='已结束的 capture_* 目录')
    full.set_defaults(action99=offline)
    for cmd in (rec,full):
        cmd.add_argument('--trial-mount',type=Path,help='使用已交叉复核的 mount_check_* 做离线惯性试算，默认纯雷达')
    check=sub.add_parser('verify-imu',help='用已有独立采集交叉复核雷达与 IMU 安装位置')
    check.add_argument('--reference',type=Path,required=True,help='单组 calibration_* 目录，需已执行 --refine')
    check.add_argument('--trials',type=Path,nargs='+',required=True,help='其他 calibration_* 目录，需已执行 --refine')
    check.set_defaults(action99=offline)
    cal=sub.add_parser('calibrate',help='只读复核雷达与 IMU 时差、外参及逐点运动补偿')
    cal.add_argument('--folder',type=Path,nargs='+',help='一个或多个采集目录，默认最近一次')
    cal.add_argument('--segment',type=int,help='连续雷达段编号，从 1 开始')
    cal.add_argument('--refine',action='store_true',help='短距离标定另用静止参考帧复核，保留原始结果')
    cal.set_defaults(action99=offline)
    verify=sub.add_parser('verify-glim',help='复核新图的门口、定位验收和巡检站位')
    verify.add_argument('--folder',type=Path,required=True,help='GLIM 导出目录')
    verify.add_argument('--trials',type=Path,help='当前版本的独立定位实测记录')
    verify.add_argument('--door',choices=['OPEN','CLOSED','UNKNOWN'],default='UNKNOWN')
    verify.add_argument('--seats',type=float,nargs=4,help='两个座位区的 X1 Y1 X2 Y2')
    verify.set_defaults(action99=offline)
    review=sub.add_parser('review-grid',help='离线复核低回波，保留三维结构和原栅格')
    review.add_argument('--folder',type=Path,required=True,help='含 aligned.npz、occupied.xyz 和 grid.npz 的 GLIM 目录')
    review.add_argument('--capture',type=Path,required=True,help='同次原始 capture_* 目录')
    review.set_defaults(action99=offline)
    near=sub.add_parser('check-near',help='用三次独立采集检查近场测距偏差，保留原始数据')
    near.add_argument('--reference',type=Path,required=True,help='第一次平地姿态采集')
    near.add_argument('--validation',type=Path,required=True,help='独立平地姿态采集')
    near.add_argument('--folder',type=Path,required=True,help='只用于评估的第三次采集')
    near.set_defaults(action99=offline)
    for name,desc in [('audit','离线核查时钟、断流和 IMU'),('glim','单段离线 GLIM 建图，默认纯雷达')]:
        cmd=sub.add_parser(name,help=desc)
        cmd.add_argument('--folder',type=Path,help='采集目录，默认最近一次')
        cmd.set_defaults(action99=offline)
        if name=='glim':
            cmd.add_argument('--indoor',action='store_true',help='室内细分子图，另存结构层和低回波复核图')
            cmd.add_argument('--segment',type=int,help='连续段编号，从 1 开始')
            cmd.add_argument('--imu-calibration',type=Path,help='经实测的时间偏移及 IMU 外参 JSON')
            cmd.add_argument('--closed-loop',action='store_true',help='仅在原位同朝向结束时评估首尾位姿差')


def offline(a):
    if a.op=='stage8':
        from as2_agent.inspection import patrol99
        return patrol99.prepare(a,SESSIONS)
    if a.op=='stage7-check':
        from as2_agent.mapping import semantic99
        return semantic99.check(a)
    if a.op=='stage7':
        from as2_agent.mapping import semantic99
        return semantic99.run(a,SESSIONS)
    if a.op=='clean-map':
        from as2_agent.mapping import cleanup99
        return cleanup99.run(a,SESSIONS)
    if a.op=='stage6':
        from as2_agent.mapping import passage99
        return passage99.run(a,SESSIONS)
    if a.op=='navigation-map':
        from as2_agent.mapping import navigation99
        return navigation99.run(a.folder.resolve(),SESSIONS,a.sections)
    if a.op=='check-near':
        from as2_agent.mapping import near_floor99
        return near_floor99.run([session(x) for x in (a.reference,a.validation,a.folder)],SESSIONS)
    if a.op=='review-grid':
        from as2_agent.mapping import surface99
        surface99.review_grid(session(a.capture),a.folder.resolve())
        return 0
    if a.op=='verify-imu':
        from as2_agent.mapping import mount99
        return mount99.run(a.reference,a.trials,SESSIONS)
    if a.op=='calibrate':
        from as2_agent.mapping import calibrate99
        return calibrate99.run([session(f) for f in (a.folder or [None])],SESSIONS,a.segment,refine=a.refine)
    if a.op=='verify-glim':
        from as2_agent.mapping import validate99
        return validate99.run(a)
    folder=session(a.folder)
    from as2_agent.mapping import sync99
    checks=sync99.audit(folder)
    if a.op=='full-map':
        from as2_agent.mapping import fullmap99
        return fullmap99.run(folder,checks,SESSIONS,a.trial_mount)
    if a.op=='audit':
        return int(bool(checks['warnings']))
    from as2_agent.mapping import replay99
    return replay99.run(a,folder,checks)
