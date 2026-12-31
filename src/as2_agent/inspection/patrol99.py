"""Stage 8. Bind an inspection round to one immutable GLIM map and its field views."""
import hashlib
from datetime import datetime, timedelta
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from as2_agent.mapping import atlas99
from as2_agent.localization import map86
from as2_agent.mapping import passage99
from as2_agent.inspection import semantic85 as sem
from as2_agent.mapping import semantic99 as stage
from as2_agent.inspection.assets85 import ATLAS_STATIONS, POINT_GOALS, MEETING_PATROL, MEETING_SURVEY as ROOM
from wire43 import save



def meeting_slot(data,pose):
    """Use the mapped side of the threshold and the camera direction, not the CLI label."""
    if not sem.in_room(data,pose):
        return ROOM[0]
    candidates=sorted((abs(math.remainder(pose[2]-data['stations'][key][2],math.tau)),key)
                      for key in ROOM[1:])
    if abs(candidates[0][0]-candidates[1][0])<1.e-6:
        raise ValueError('两个室内观察方向无法区分')
    return candidates[0][1]


def entry(samples,grid,lo,state):
    if state=='OPEN' and passage99.clear(grid,lo,samples,.42):
        return samples
    return None


def stops(data,zones,door='UNKNOWN'):
    result=[]
    for key in zones:
        if key+'-C' not in data['stations']:
            raise ValueError(key+' 没有观察点')
        result.append(key+'-C')
        if key=='MEETING' and door=='OPEN':
            result.extend(MEETING_PATROL[1:])
    return result


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def open_map(folder):
    meta,grid,lo,_,_=passage99.inputs(folder)
    snap=sem._Snapshot(folder,meta['revision'])
    parent=Path(meta['manual99']['parent'])
    stage.lineage(meta,stage.read(parent/'mapping.json'),snap.data)
    audit=stage.read(folder/'inspection99.json')
    if (audit['revision']!=snap.revision or not audit['candidate_only'] or audit['live']
            or snap.data.get('live') is not False or not snap.data.get('candidate_only')):
        raise ValueError('巡检地图版本不符')
    return snap,grid,lo,parent,audit


def recheck(source,folders,out):
    from as2_agent.localization import fine99
    from as2_agent.localization import lidar86
    snap,grid,lo,parent,audit=open_map(source)
    meta=stage.read(parent/'survey.json')
    refs=map86.load(parent)
    bank=fine99.Reference(parent,meta)
    indexes=(lidar86.index_for(parent,meta),bank.index)
    data=snap.data
    samples={}
    sources=set()
    for query in folders:
        captured=stage.read(query/'station.json')
        if (captured['revision']!=snap.revision or captured['station'] not in ROOM
                or captured.get('replay') or not captured.get('captured_at')):
            raise ValueError('请提供同一语义图上的会议室原始三帧采样')
        frames=map86.replay_pairs(query,meta['revision'])
        ids=[digest(query/f'pair_{i}.npz') for i in range(3)]
        if len(set(ids))!=3 or sources.intersection(ids):
            raise ValueError('会议室三组样本有重复')
        sources.update(ids)
        _,row=map86.estimate_frames(parent,frames,meta,refs,indexes=indexes)
        pose,record=fine99.retry(parent,frames,meta,row,bank)
        if pose is None or not passage99.clear(grid,lo,[pose],.42):
            raise ValueError(query.name+' 定位或全机身检查未通过')
        pose=np.asarray(pose).tolist()
        name=meeting_slot(data,pose)
        if name in samples:
            raise ValueError('实拍结果重复指向 '+name+'，保留原图')
        shift=stage.offset(data['stations'][name],pose)
        samples[name]=dict(folder=str(query.resolve()),sha256=ids,pose=pose,offset=shift,
                           recorded_as=captured['station'],captured_at=captured['captured_at'])
        save(out/(name+'.json'),dict(record,replay=True,field=samples[name]))
        print(name,query.name,'与原候选站位差',shift,flush=True)
    if set(samples)!=set(ROOM):
        raise ValueError('需要门外和室内两个方向的独立观测')
    proposed=audit['meeting']['open_only']
    if not proposed:
        raise ValueError('缺少穿门候选，请先复核门框')
    # Preserve the verified approach and arc. Replace the old final yaw sweep
    # by the two recorded viewpoints, including their small translation.
    arc=np.asarray(proposed['poses'])
    end=np.flatnonzero(np.linalg.norm(arc[:,:2]-arc[-1,:2],axis=1)<1.e-6)[0]
    c,left,right=[samples[n]['pose'] for n in ROOM]
    path=[c,*arc[:end+1].tolist(),left,right]
    if entry(path,grid,lo,'OPEN') is None:
        raise ValueError('实拍站位与原入室路线之间未通过 42 厘米扫掠')
    with np.load(source/'before.npz',allow_pickle=False) as raw:
        before=raw['grid_xy']
    audit['meeting']['open_only']=dict(poses=path,stations={n:samples[n]['pose'] for n in ROOM},
            length_m=sum(math.dist(a[:2],b[:2]) for a,b in zip(path,path[1:])),
            requires_edits=not passage99.clear(before,lo,path,.42))
    audit['field']=samples
    marks=stage.read(source/'marks.json')
    for name,item in samples.items():
        data['stations'][name]=item['pose']
        data['station_info'][name]=dict(kind='FIELD',view=name,requires_open=name!=ROOM[0],
                requires_edits=not passage99.clear(before,lo,[item['pose']],.42))
        with np.load(Path(item['folder'])/'pair_0.npz',allow_pickle=False) as pair:
            (out/'photos'/(name+'.jpg')).write_bytes(pair['jpeg'].tobytes())
    room=marks['zones']['MEETING']
    room['stations']={n:n for n in ROOM}
    room['note']=data['zones']['MEETING']['note']='巡检时结合门外与室内右侧画面判断人员和照明。历史门状态不用于本轮通行。'
    data['zones']['MEETING']['door_state']='UNKNOWN'
    data['stage']=8
    new=sem._Snapshot(out,snap.revision)
    new.data=data
    new.save(data)
    audit.update(source=str(source.resolve()),connections=stage.connections(new))
    if any('blocked' in edge for edge in audit['connections']):
        raise ValueError('新站位未通过门外路线复核')
    audit['semantic_sha256']=digest(out/'semantic.json')
    save(out/'inspection99.json',audit)
    save(out/'marks.json',marks)
    sem.render(out,out/'zones.html')
    atlas99.render(out,data,audit,marks,grid,lo)


def prepare(args,root):
    source=args.folder.resolve()
    with tempfile.TemporaryDirectory(prefix='.patrol_',dir=root) as tmp:
        out=Path(tmp)
        for name in ('current.npz','grid.npz','mapping.json','edits.json','before.npz','sections.json','audit.json'):
            shutil.copyfile(source/name,out/name)
        shutil.copytree(source/'photos',out/'photos')
        recheck(source,args.meeting,out)
        destination=out.with_name(out.name[1:])
        if destination.exists():
            raise FileExistsError(destination)
        out.rename(destination)
    print('巡检地图',destination/'index.html','原图和运行地图不变')
    return 0


def verified(folder):
    snap,grid,lo,parent,audit=open_map(folder)
    if snap.data.get('stage')!=8 or digest(folder/'semantic.json')!=audit.get('semantic_sha256'):
        raise ValueError('第八阶段巡检图或观察点已改变，请重新复核')
    return snap,grid,lo,parent,audit


def visit_reference(folder,data):
    snap,grid,lo,parent,audit=verified(folder)
    meta=stage.read(parent/'survey.json')
    if (snap.data!=data or meta.get('source')!='GLIM99'
            or meta.get('revision')!=data['parent_revision']):
        raise ValueError('巡检图和 GLIM 参考图不一致，未起步。')
    return (parent,meta,grid,lo,data),audit


CART_SETBACK_M=.60


def cart_photo_pose(source):
    """Shift the navigation goal back along the measured optical heading."""
    x,y,yaw=source
    return [x-CART_SETBACK_M*math.cos(yaw),y-CART_SETBACK_M*math.sin(yaw),yaw]


def cart_reference(folder,data):
    """The cart station alone has an explicit setback from the recorded pose."""
    reference,audit=visit_reference(folder,data)
    _,meta,grid,lo,_=reference
    goal=data['stations']['CART-C']
    view=audit['views']['CART-C']['review']
    source=view.get('pose')
    info=data['station_info']['CART-C']
    if (view.get('revision')!=meta['revision'] or not source or info['requires_edits']
            or sem.in_room(data,goal) or not passage99.clear(grid,lo,[goal],.42)):
        raise ValueError('小车观察点与实拍、GLIM 参考图或可通行地面不一致，未起步。')
    if source!=goal:
        # The reference image still belongs to the original pose. Only accept
        # the explicit, measured-axis offset, never an arbitrary edited station.
        if (info.get('kind')!='ADJUSTED' or info.get('source_pose')!=source
                or info.get('shift_m')!=CART_SETBACK_M or goal!=cart_photo_pose(source)
                or not passage99.clear(grid,lo,[source,goal],.42)):
            raise ValueError('小车拍照点偏移与实拍朝向或可通行地面不符。')
    return reference


def meeting_photo_pose(source,adjustment):
    """Translate from the recorded body frame once, retaining the taught camera yaw."""
    anchor=adjustment.get('anchor') if isinstance(adjustment,dict) else None
    delta=adjustment.get('offset_body_m') if isinstance(adjustment,dict) else None
    if not all(isinstance(a,list) and len(a)==n and all(type(v) in (int,float)
               and math.isfinite(v) for v in a) for a,n in ((anchor,3),(delta,2),(source,3))):
        raise ValueError('会议室观察点缺少有效的参考位姿或机身偏移。')
    x,y,yaw=anchor
    forward,left=delta
    c,s=math.cos(yaw),math.sin(yaw)
    return [x+c*forward-s*left,y+s*forward+c*left,source[2]]


def station_reference(folder,data,station):
    """Resolve one measured exterior stop against the same verified GLIM snapshot."""
    if station=="CART-C":
        return cart_reference(folder,data)
    if station not in ATLAS_STATIONS:
        raise ValueError("未配置该公共区域巡检观察点。")
    reference,audit=visit_reference(folder,data)
    _,meta,grid,lo,_=reference
    info=data.get('station_info',{}).get(station,{})
    goal=data['stations'].get(station)
    zone=data['zones'][station[:-2]]
    if (not goal or sem.in_room(data,goal) or not passage99.clear(grid,lo,[goal],.42)):
        raise ValueError(station+' 观察点超出门外可通行区域，未起步。')
    # verified() already replays the signed-off grid edits. Check whether the
    # measured footprint depends on those edits, without changing live LiDAR.
    with np.load(folder/'before.npz',allow_pickle=False) as old:
        edited=not passage99.clear(old['grid_xy'],lo,[goal],.42)
    if info.get('requires_edits')!=edited:
        raise ValueError(station+' 观察点与地面修订记录不一致。')
    view=info.get('view')
    if station==ROOM[0]:
        field=audit.get('field',{}).get(station,{})
        row=stage.read(folder/(station+'.json'))
        source=field.get('pose')
        if (zone.get('access')!='door' or not zone.get('door') or not source
                or view!=station or info.get('requires_open') is not False
                or row.get('revision')!=meta['revision'] or row.get('field')!=field
                or row.get('pose')!=source
                or len(set(field.get('sha256',[])))!=3):
            raise ValueError('会议室门外观察点与实拍复核不一致，未起步。')
        if info.get('kind')=='ADJUSTED':
            change=audit.get('meeting',{}).get('exterior_adjustment')
            expected=meeting_photo_pose(source,change)
            if (info.get('source_pose')!=source or math.dist(goal,expected)>1.e-8
                    or info.get('shift_m')!=round(math.dist(source[:2],goal[:2]),4)
                    or not passage99.clear(grid,lo,[source,goal],.42)):
                raise ValueError('会议室观察点与登记的机身偏移或通行图不符。')
        elif info.get('kind')!='FIELD' or source!=goal:
            raise ValueError('会议室门外观察点与实拍复核不一致，未起步。')
    else:
        if (zone.get('access')!='open' or info.get('kind')!='KEYFRAME'
                or info.get('source_pose')!=goal or info.get('shift_m')!=0
                or not isinstance(view,str) or not view.isdecimal()
                or int(view)>=len(meta['frames']) or str(int(view))!=view):
            raise ValueError(station+' 缺少对应的建图关键帧，未起步。')
        frame=meta['frames'][int(view)]
        image=folder/'photos'/(view+'.jpg')
        if (frame.get('pose')!=goal or not image.is_file()
                or audit.get('views',{}).get(view)!=dict(frame,image_sha256=digest(image))):
            raise ValueError(station+' 观察点与建图位姿或照片不一致，未起步。')
    return reference


def meeting_visit(folder,reference,*,exit_only=False):
    """Validate the original survey before deriving a right-only patrol route."""
    from as2_agent.inspection.meeting85 import MeetingVisit
    _,_,grid,lo,data=reference
    audit=stage.read(folder/'inspection99.json')
    gate=audit.get('meeting',{}).get('open_only')
    if not gate:
        return None
    stations=data['stations']
    path=gate['poses']
    if (audit['revision']!=data['revision'] or gate['stations']!={k:stations.get(k) for k in ROOM}
            or path[0]!=stations[ROOM[0]] or path[-2:]!=[stations[k] for k in ROOM[1:]]
            or not passage99.clear(grid,lo,path,.42)):
        raise ValueError('穿门路线与当前巡检图不一致。')
    change=audit['meeting'].get('interior_adjustment')
    if change is not None:
        # The last two poses are the photos. The preceding pose is the
        # surveyed end of the entrance curve, before the old lateral jog.
        if (not isinstance(change,dict) or change.get('method')!='ENTRY_ARC_END'
                or len(path)<4 or change.get('xy_m')!=path[-3][:2]):
            raise ValueError('会议室转身点与入室路线末端不一致。')
    for key in ROOM[1:]:
        info=data['station_info'][key]
        field=audit['field'][key]
        if (not sem.in_room(data,stations[key]) or info.get('requires_open') is not True
                or info.get('view')!=key or len(set(field['sha256']))!=3):
            raise ValueError('会议室内观察点缺少实拍复核。')
        if change is None:
            if info.get('kind')!='FIELD' or field['pose']!=stations[key]:
                raise ValueError('会议室内观察点与实拍位置不一致。')
            continue
        # Keep the camera evidence at its actual pose. Only the navigation
        # target moves, and both headings share one checked turning centre.
        row=stage.read(folder/(key+'.json'))
        source=field['pose']
        if (info.get('kind')!='ADJUSTED' or info.get('source_pose')!=source
                or not data.get('parent_revision') or row.get('revision')!=data['parent_revision']
                or row.get('field')!=field
                or row.get('pose')!=source or not sem.in_room(data,source)
                or stations[key]!=[*change['xy_m'],source[2]]
                or info.get('shift_m')!=round(math.dist(source[:2],change['xy_m']),4)):
            raise ValueError('会议室转身点与实拍记录、朝向或偏移不符。')
    return MeetingVisit(data,grid,lo,path,patrol=not exit_only)


def check_home(folder,data,home):
    reference,_=visit_reference(folder,data)
    _,_,grid,lo,_=reference
    pose=home.get('pose')
    if (home.get('revision')!=data['revision'] or home.get('parent_revision')!=data['parent_revision']
            or home.get('semantic_sha256')!=digest(folder/'semantic.json')
            or home.get('source')!='MAP_CLICK' or not isinstance(pose,list) or len(pose)!=3
            or not all(type(x) in (int,float) and math.isfinite(x) for x in pose)
            or sem.in_room(data,pose) or not passage99.clear(grid,lo,[pose],.42)):
        raise ValueError('固定返回点与当前巡检图不匹配或空间不足，请在会议室外重新设置。')
    return sem.plan(folder,data['stations']['CART-C'],pose,expected_revision=data['revision'])


def read_home(folder,data):
    path=folder/'home99.json'
    if not path.exists():
        return None
    home=stage.read(path)
    check_home(folder,data,home)
    return home


def plan(folder,snap,zones,start=None,*,home=False,start_grid=None,entry_plan=None,shadow_profile=None,
         shadow_avoid=()):
    from as2_agent.inspection.pose85 import arrival_radius
    names=stops(snap.data,zones)
    if home:
        marker=read_home(folder,snap.data)
        if not marker:
            raise ValueError('当前巡检图未设置固定返回点。')
        names.append('HOME')
    paths=[]
    current=start
    for name in names:
        goal=marker['pose'] if name=='HOME' else snap.data['stations'][name]
        staging=name==ROOM[0] and entry_plan is not None
        if staging:
            goal=entry_plan[0].tolist()
        if current is not None:
            if sem.in_room(snap.data,current)!=sem.in_room(snap.data,goal):
                raise ValueError('当前位置在门的另一侧。需现场核实开门和进出路线。')
            if not staging and name in POINT_GOALS and math.dist(current[:2],goal[:2])<=arrival_radius(name,atlas=True):
                path=[current[:2]]
                goal=[*current[:2],goal[2]]
            else:
                rolling=name in POINT_GOALS and start_grid is not None
                shadow={} if shadow_profile is None else {"shadow_profile":shadow_profile}
                if len(shadow_avoid):
                    shadow["avoid"]=shadow_avoid
                path=sem.plan(folder,current,goal,expected_revision=snap.revision,
                              rolling=rolling,start_grid=start_grid if rolling else None,**shadow)
            paths.append(dict(end=name,xy=path,metres=round(sum(math.dist(a,b) for a,b in zip(path,path[1:])),3)))
        current=goal
    result=dict(revision=snap.revision,stops=names,start=start,paths=paths,
                conditional=list(MEETING_PATROL[1:]) if 'MEETING' in zones else [],live=False)
    if entry_plan is not None and ROOM[0] in names:
        result['pending_entry85']=entry_plan[:,:2].tolist()
    return result


def frame_time(first,first_ns,stamp_ns):
    # Old bursts only have the first reception time and per-scan sensor stamps.
    if stamp_ns<first_ns:
        raise ValueError('历史采样时钟倒退')
    t=datetime.fromisoformat(first)+timedelta(seconds=(stamp_ns-first_ns)/1e9)
    return t.isoformat(timespec='milliseconds')


def recorded(traces,revision):
    batch=[]
    for name,item in traces:
        path=Path(item['folder'])
        if [digest(path/f'pair_{i}.npz') for i in range(3)]!=item['sha256']:
            raise ValueError(name+' 原始采样已变化')
        for i,frame in enumerate(map86.replay_pairs(path,revision)):
            with np.load(path/f'pair_{i}.npz',allow_pickle=False) as pair:
                stamp=int(pair['stamp_ns'])
                if not i:
                    first=stamp
                time=(str(pair['captured_at'].item()) if 'captured_at' in pair
                      else frame_time(item['captured_at'],first,stamp))
                frame.update(sensor_time=stamp,captured_at=time,station=name,pose=item['pose'])
            batch.append(frame)
    return batch


def preview_route(folder, snap, grid, lo, zones, pose=None, *, home=False, start=None):
    if start is not None:
        if pose is not None:
            raise ValueError("现场定位不能与离线起点混用")
        if start == "HOME":
            marker = read_home(folder, snap.data)
            if not marker:
                raise ValueError("巡检图未设置返回点")
            pose = marker["pose"]
        else:
            pose = snap.data["stations"][stops(snap.data, [start])[0]]
    room = meeting_visit(folder, (None, None, grid, lo, snap.data)) if 'MEETING' in zones else None
    if pose is not None and sem.in_room(snap.data,pose) and (home or zones):
        from as2_agent.inspection.meeting85 import MeetingExit
        if home and not read_home(folder,snap.data):
            raise ValueError("当前巡检图未设置固定返回点。")
        if zones and zones[0]=="MEETING":
            raise ValueError("本轮会议室巡检需从门外开始")
        template=room or meeting_visit(folder,(None,None,grid,lo,snap.data),exit_only=True)
        if template is None:
            raise ValueError("已定位在会议室内，缺少已标定的出门路线")
        leg=MeetingExit(template)
        approach=leg.plan_approach(lambda a,b:sem.plan(folder,a,b,expected_revision=snap.revision,
                              rolling=True,start_grid=(grid,lo)),pose,leg.entry_plan[0],None)
        xy=[list(map(float,q[:2])) for q in approach]
        return dict(revision=snap.revision,stops=["EXIT_APPROACH"],start=pose,live=False,
                    paths=[dict(end="EXIT_APPROACH",xy=xy,metres=round(sum(math.dist(a,b)
                                for a,b in zip(xy,xy[1:])),3))],
                    pending_exit85=leg.entry_plan[:,:2].tolist(),
                    conditional=stops(snap.data,zones)+(["HOME"] if home else []))
    return plan(folder, snap, zones, pose, home=home, start_grid=(grid, lo),
                entry_plan=room.entry_plan if room else None)


def offline(agent,zones,*,room_check='both',home=False,start=None):
    from as2_agent.inspection import lab85
    import os
    folder=agent.lab_atlas
    snap,grid,lo,parent,audit=verified(folder)
    data=snap.data
    if not agent.lab_replay:
        pose=None
        if agent.motion_preview:
            agent.video.close()
            agent.model.unload()
            meta=stage.read(parent/'survey.json')
            out,frames=map86.capture_query(agent,folder,title='巡检起点定位')
            # Use the live start matcher for every exterior station, without motion.
            from as2_agent.inspection.cart99 import CartFix
            fix=CartFix(None,(parent,meta,grid,lo,data))
            burst=[dict(raw=f["points"],jpeg=f["jpeg"],stamp_ns=f["sensor_time"],
                        other=None,excluded=()) for f in frames]
            pose,status,review=fix.register(burst)
            record=dict(revision=meta["revision"],candidate_only=True,status=status,
                        pose=None if pose is None else pose.tolist(),cart99=review)
            save(out/'relocalize.json',dict(record,replay=False))
            if pose is None:
                raise ValueError('起点未定位，未发运动指令。记录 '+str(out))
            pose=np.asarray(pose).tolist()
        result=preview_route(folder,snap,grid,lo,zones,pose,home=home,start=start)
        if 'CART' in zones:
            result['cart_photo_station']='CART-C'
        if 'MEETING' in zones:
            result['room_check']=room_check
        path=agent.out/f'route{agent.turn:03d}.json'
        save(path,result)
        names=result['stops']
        length=sum(x['metres'] for x in result['paths'])
        answer=('只读预演　' if pose else '离线规划　')+' → '.join(names)+'。'
        if result['paths']:
            origin = '本次定位点' if pose else start or '首个观察点'
            answer+=f'从{origin}算起，候选路线共 {length:.2f} 米。'
        if 'CART' in zones:
            answer+='正式巡检需到 CART-C 停稳拍照，起点画面不计作到站。'
        if result.get("pending_exit85"):
            answer+="预估里程计至门外，穿门前需实时核实通行条件。"
        elif result['conditional']:
            what={'both':'人员和照明','people':'人员','light':'照明'}[room_check]
            answer+=f'会议室检查{what}。'
            if result.get('pending_entry85'):
                answer+='已规划到室内右侧 MEETING-R，里程只计至门外。'
            answer+='实机核实可通行后只去室内右侧，结合门外与室内照片判断。'
        answer+=('只采集起点数据，未发运动指令。' if pose else '未连接设备，未执行巡检。')
        return dict(status='COMPLETE',planned=names,metres=length,route=path.name,
                    report=os.path.relpath(folder/'index.html',agent.out)),answer
    traces=audit['field']
    def acquire(zone):
        items=[(n,traces[n]) for n in sem.STATIONS if n.rsplit('-',1)[0]==zone and n in traces]
        if not items:
            return [],dict(outcome='没有对应的实拍巡检记录')
        return recorded(items,data['parent_revision']),dict(mode='历史回放',live=False,stations=[n for n,_ in items])
    def judge(zone,frames):
        result=lab85.decide(zone,frames,agent.model,agent.video.detect,data,room_check=room_check)
        return dict(result,model='Qwen3.5-4B / YOLO11s-seg')
    out=lab85.new_folder('replay_')
    result=lab85.run_round(out,zones,'历史回放 / '+data['revision'],acquire,judge,room_check=room_check)
    report=os.path.relpath(out/'index.html',agent.out)
    items={k:{field:v[field] for field in ('status','door','light','light_source','people','count','reason',
                                         'raw_counts','frame_counts') if field in v}
           for k,v in result['zones'].items()}
    answer='历史回放，未连接设备。'
    for zone,item in items.items():
        if zone!='MEETING' and zone in result['completed']:
            answer+=lab85.ZONE_NAMES[zone]+lab85.inventory_text(zone,item)+'。'
    if 'MEETING' in items:
        room=items['MEETING']
        answer+='会议室'+lab85.room_label(room)+'。'
    answer+=f'待复核 {result["pending"]} 处。报告 {out}/index.html'
    print('回放明细',out/'index.html',flush=True)
    return dict(status=result['status'],items=items,report=report,replay=True),answer
