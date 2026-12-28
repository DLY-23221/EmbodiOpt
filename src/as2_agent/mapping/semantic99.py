"""Build an offline inspection atlas from a reviewed grid and paired GLIM views."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from as2_agent.inspection import assets85
from as2_agent.mapping import atlas99
import depth43
from as2_agent.localization import map86
from as2_agent.mapping import passage99
from as2_agent.inspection import semantic85 as sem
from as2_agent.mapping import validate99
from wire43 import save

from as2_agent import ROOT


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lineage(cleaned,base,marks):
    parent=cleaned.get('manual99',{}).get('parent_revision')
    trajectory=cleaned.get('poses_sha256')
    if (not parent or not trajectory or parent!=base.get('revision') or
            parent!=marks.get('parent_revision') or trajectory!=base.get('poses_sha256')
            or trajectory!=marks.get('poses_sha256')):
        raise ValueError('标注、原图和修订图必须使用同一版 GLIM 轨迹和参考图')


def fuse(observations,polygon):
    """One labelled surface per *slot*. Positions are proxies, never inventory counts."""
    if len({o['view'] for o in observations})<2 or len({tuple(o['pose']) for o in observations})<2:
        raise ValueError('需两个不同视角复核同一目标')
    points=np.array([o['xy'] for o in observations])
    delta=float(np.linalg.norm(points[:,None]-points,axis=2).max())
    center=np.median(points,axis=0)
    if (not np.isfinite(delta) or delta>.30 or
            cv2.pointPolygonTest(np.asarray(polygon,np.float32),tuple(center),False)<0):
        raise ValueError('目标跨视角位置相差超过 30 厘米或估计位置不在标注区域内')
    return dict(xy=center.tolist(),spread_m=round(delta,4),observations=observations)


def fit_pose(pose,grid,lo,available):
    """Search the nearest 5 cm lattice point within 30 cm. Preserve the camera heading."""
    offsets=sorted((i*i+j*j,i,j) for i in range(-6,7) for j in range(-6,7) if i*i+j*j<=36)
    for _,i,j in offsets:
        p=[pose[0]+i*.05,pose[1]+j*.05,pose[2]]
        if available(p) and passage99.clear(grid,lo,[p],.42):
            return p
    return None


def indoor_edge(path,grid,lo,state):
    if state=='OPEN' and path and passage99.clear(grid,lo,path['poses'],.42):
        return path
    return None


def cart_views(queries,folder,meta,refs):
    """Relocalize the original three-frame bursts. Do not reuse old atlas coordinates."""
    from as2_agent.localization import fine99
    from as2_agent.localization import lidar86
    bank=fine99.Reference(folder,meta)
    indexes=(lidar86.index_for(folder,meta),bank.index)
    for name,relative in queries.items():
        path=ROOT/'reports/inspection/references'/relative
        record=read(path/'station.json')
        if name not in ('CART-C','CART-L','CART-R') or record['station']!=name:
            raise ValueError('小车视角标记与原始采样不符')
        frames=map86.replay_pairs(path,record['atlas']['revision'])
        _,row=map86.estimate_frames(folder,frames,meta,refs,indexes=indexes)
        pose,review=fine99.retry(folder,frames,meta,row,bank)
        if pose is None:
            raise ValueError(name+' 重新定位失败，不能沿用旧图位置')
        yield name,(np.asarray(pose,float).tolist(),frames[0]['points'],frames[0]['image'],dict(query=relative,review=review))


def keyframe(folder,source,meta,name):
    index=int(name)
    row=meta['frames'][index]
    scan=folder/f'scan99_{index:04d}.npz'
    if (index<0 or row['sample']!=index or
            hashlib.sha256(scan.read_bytes()).hexdigest()!=row['sample_digest']):
        raise ValueError('建图参考帧与点云不一致')
    photo=source/'camera'/('%09d.jpg'%row['camera_seq'])
    with np.load(scan,allow_pickle=False) as f:
        if not np.array_equal(f['pose4'],row['pose']):
            raise ValueError('点云位姿与参考帧不一致')
        return row['pose'],f['raw'],cv2.imread(str(photo)),dict(row,image_sha256=hashlib.sha256(photo.read_bytes()).hexdigest())


def estimates(boxes,view,sample):
    pose,raw,image,_=sample
    if image is None or image.shape[:2]!=(1080,1920):
        raise ValueError(view+' 需使用原始 1920 × 1080 相机帧')
    _,body,uv,alt=depth43.project_pair(raw)
    mid=(uv+alt)*.5
    for box in boxes:
        x,y,u,v=box
        if not (0<=x<u<=1920 and 0<=y<v<=1080):
            raise ValueError('图像标注越界')
        mask=((mid>=box[:2]) & (mid<box[2:])).all(axis=1)
        xyz=map86.world_points(body[mask],pose)
        if not len(xyz):
            raise ValueError(view+' 标注区域没有雷达支持')
        yield dict(view=view,pose=pose,box=box,points=len(xyz),
                   xy=np.median(xyz[:,:2],axis=0).tolist())


def annotate(snap,marks,views,rot):
    if set(marks['zones'])!=set(sem.ZONES):
        raise ValueError('需要六处巡检区域')
    for key,mark in marks['zones'].items():
        u,v,x,y=mark['rect']
        rect=np.array([[x,v],[x,y],[u,y],[u,v]])
        zone=snap.data['zones'][key]
        zone.update(polygon=np.round(rect@rot.T,4).tolist(),note=mark['note'])
        if key=='MEETING':
            zone.update(door=np.round(np.array(mark['door'])@rot.T,4).tolist(),
                        door_state='UNKNOWN',checks=['people','lighting'])
        else:
            zone.update(expected=assets85.EXPECTED[key],checks=['count'])
        names=mark['targets']
        if len(names)!=assets85.EXPECTED.get(key,2) or len(set(names))!=len(names):
            raise ValueError(key+' 参考位置数与清单不符')
        groups=[[] for _ in names]
        for view,boxes in mark['views'].items():
            if len(boxes)!=len(names):
                raise ValueError(key+' 标注框与参考位置未一一对应')
            for group,obs in zip(groups,estimates(boxes,view,views[view])):
                group.append(obs)
        anchors=[dict(fuse(obs,zone['polygon']),label=name) for name,obs in zip(names,groups)]
        if any(math.dist(a['xy'],b['xy'])<.30 for i,a in enumerate(anchors) for b in anchors[:i]):
            raise ValueError(key+' 的不同目标标到了同一位置，请复核')
        zone['landmarks']=anchors
    snap.validate(snap.data)


def stations(snap,marks,views,grid,lo):
    table=snap.data['stations']
    distance=snap.distances(crossing=False)
    details={}
    def available(p):
        return not sem.in_room(snap.data,p) and distance[snap.index(p)]>=sem.CLEARANCE
    for zone,mark in marks['zones'].items():
        for name,view in mark['stations'].items():
            if zone=='MEETING' or name not in sem.STATIONS or name.rsplit('-',1)[0]!=zone:
                raise ValueError('观察点与区域不一致')
            original=views[view][0]
            found=fit_pose(original,grid,lo,available)
            if found is None:
                raise ValueError(name+' 周围未找到可用站位')
            shift=math.dist(original[:2],found[:2])
            table[name]=found
            details[name]=dict(view=view,source_pose=original,shift_m=round(shift,4),
                               kind='ADJUSTED' if shift else 'RELOCALIZED' if view.startswith('CART-') else 'KEYFRAME')
    seats=[v for a in snap.data['zones']['MEETING']['landmarks'] for v in a['xy']]
    simulated=validate99.doorway(snap.path.parent,snap,seats,'OPEN')
    entry=indoor_edge(simulated.pop('proposed',None),grid,lo,'OPEN')
    if entry:
        table.update(entry['stations'])
        for name in entry['stations']:
            details[name]=dict(kind='PROPOSED',requires_open=name!='MEETING-C')
    for name,p in table.items():
        if not passage99.clear(grid,lo,[p],.42) or sem.in_room(snap.data,p)!=(name in ('MEETING-L','MEETING-R')):
            raise ValueError(name+' 站位与通行图不符')
    with np.load(snap.path.parent/'before.npz',allow_pickle=False) as old:
        before=old['grid_xy']
    for name,p in table.items():
        details[name]['requires_edits']=not passage99.clear(before,lo,[p],.42)
    if entry:
        entry['requires_edits']=not passage99.clear(before,lo,entry['poses'],.42)
    snap.data['station_info']=details
    snap.save(snap.data)
    return dict(seats=seats,geometry=simulated,open_only=entry,door_state='UNKNOWN')


def connections(snap):
    """Outdoor routes use the closed polygon even for two points near the doorway."""
    nodes=snap.data['stations']
    pairs=[('CART-C',name) for name in ('CART-L','CART-R') if name in nodes]
    main=[key+'-C' for key in sem.ZONES]
    pairs+=list(zip(main,main[1:]))
    results=[]
    for a,b in pairs:
        edge=dict(start=a,end=b)
        try:
            if a not in nodes or b not in nodes:
                raise ValueError('缺少候选站位')
            route=sem.plan(snap.path.parent,nodes[a],nodes[b],expected_revision=snap.revision)
            edge.update(xy=route,length_m=round(sum(math.dist(p,q) for p,q in zip(route,route[1:])),3))
        except ValueError as error:
            edge.update(blocked=str(error))
        results.append(edge)
    return results


def build(folder,marks,root):
    cv2.setNumThreads(2)
    meta,grid,lo,_,_=passage99.inputs(folder)
    if 'manual99' not in meta:
        raise ValueError('请选择已复核的修订地图')
    parent=Path(meta['manual99']['parent'])
    base=read(parent/'mapping.json')
    lineage(meta,base,marks)
    survey=read(parent/'survey.json')
    if survey['revision']!=base['revision'] or survey['source']!='GLIM99':
        raise ValueError('三维参考库与底图不匹配')
    refs=map86.load(parent)
    views=dict(cart_views(marks['cart_queries'],parent,survey,refs))
    for mark in marks['zones'].values():
        for name in [*mark['stations'].values(),*mark['views']]:
            if name not in views:
                views[name]=keyframe(parent,Path(base['source']),survey,name)
    angle=math.radians(marks['axes_deg'])
    rot=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    with tempfile.TemporaryDirectory(dir=root,prefix='.stage7_') as temp:
        out=Path(temp)
        for name in ('current.npz','mapping.json','grid.npz','edits.json','before.npz','sections.json','audit.json'):
            shutil.copyfile(folder/name,out/name)
        passage99.inputs(out)
        snap=sem._Snapshot(out,meta['revision'])
        snap.data.update(candidate_only=True,live=False,calibration_verified=base.get('calibration_verified',False),
                         poses_sha256=meta['poses_sha256'],parent_revision=base['revision'])
        annotate(snap,marks,views,rot)
        meeting=stations(snap,marks,views,grid,lo)
        routes=connections(snap)
        audit=dict(revision=snap.revision,source=str(folder),candidate_only=True,live=False,
                   width_m=.42,meeting=meeting,connections=routes,
                   views={name:sample[3] for name,sample in views.items()})
        save(out/'marks.json',marks)
        save(out/'inspection99.json',audit)
        sem.render(out,out/'zones.html')
        (out/'photos').mkdir()
        for name,(_,_,_,info) in views.items():
            if 'query' in info:
                with np.load(ROOT/'reports/inspection/references'/info['query']/'pair_0.npz',allow_pickle=False) as pair:
                    photo=pair['jpeg'].tobytes()
            else:
                photo=(Path(base['source'])/'camera'/('%09d.jpg'%info['camera_seq'])).read_bytes()
                if hashlib.sha256(photo).hexdigest()!=info['image_sha256']:
                    raise ValueError('参考照片发生变化')
            (out/'photos'/(name+'.jpg')).write_bytes(photo)
        atlas99.render(out,snap.data,audit,marks,grid,lo)
        destination=root/('semantic_'+out.name[len('.stage7_'):])
        if destination.exists():
            raise FileExistsError(destination)
        out.rename(destination)
    return destination


def run(a,root):
    dest=build(a.folder.resolve(),read(a.marks),root)
    data=sem.load(dest)
    report=read(dest/'inspection99.json')
    print('离线语义地图',dest/'index.html')
    print('区域',len(data['zones']),'候选观察姿态',len(data['stations']),'现场验证未完成，未发布')
    edges=report['connections']
    print('门外及备选视角连通',sum('xy' in e for e in edges),'/',len(edges),
          '模拟开门扫掠',bool(report['meeting']['open_only']),'实际门状态未知')
    for e in edges:
        if 'blocked' in e:
            print(e['start'],e['end'],e['blocked'])
    return 0


def station_target(data,name):
    if name not in data['stations']:
        raise ValueError('本图未设置该观察点。已有 '+', '.join(data['stations']))
    return data['stations'][name]


def offset(target,observed):
    if observed is None:
        return None
    return dict(distance_m=round(math.dist(target[:2],observed[:2]),4),
                yaw_deg=round(math.degrees(math.remainder(observed[2]-target[2],math.tau)),2))


def check(args):
    """Independent localization. A station name is not a pose prior or a calibration target."""
    from as2_agent.localization import fine99
    folder=args.folder.resolve()
    meta,grid,lo,_,_=passage99.inputs(folder)
    snap=sem._Snapshot(folder,meta['revision'])
    goal=station_target(snap.data,args.station)
    parent=Path(meta['manual99']['parent'])
    lineage(meta,read(parent/'mapping.json'),snap.data)
    survey=read(parent/'survey.json')
    if (survey.get('source')!='GLIM99' or survey['revision']!=snap.data['parent_revision']
            or not snap.data.get('candidate_only') or snap.data.get('live') is not False):
        raise ValueError('需要同一版本的离线语义图与 GLIM 定位库')
    refs=map86.load(parent)
    trial=dict(station=args.station,target=goal,revision=snap.revision,candidate_only=True,
               live=False,replay=bool(args.replay),pose=None,offset=None)
    if args.replay:
        source=args.replay.resolve()
        revision=read(source/'relocalize.json')['revision']
        trial['source_revision']=revision
        if revision==survey['revision']:
            frames=map86.replay_pairs(source,revision)
        else:
            frames=fine99.load_query(source,survey,set())
        label=source/'station.json'
        if label.exists() and read(label)['station']!=args.station:
            raise ValueError('回放数据来自其他站位')
        out=Path(tempfile.mkdtemp(dir=folder,prefix='replay_'))
        trial['source']=str(source)
    else:
        print('人工选择观察视角，程序不发运动指令。站位名称仅用作记录，不参与定位。')
        out,frames=map86.capture_query(args,folder,title='观察点复核 '+args.station)
        trial['captured_at']=frames[0].get('captured_at')
        (out/'photo.jpg').write_bytes(frames[0]['jpeg'])
    save(out/'station.json',trial)
    _,record=map86.estimate_frames(parent,frames,survey,refs)
    pose,record=fine99.retry(parent,frames,survey,record)
    save(out/'relocalize.json',dict(record,replay=trial['replay']))
    delta=offset(goal,pose)
    if pose is not None:
        trial.update(pose=np.asarray(pose).tolist(),offset=delta,
                     footprint_clear=passage99.clear(grid,lo,[pose],.42),
                     inside_meeting=sem.in_room(snap.data,pose))
        print('相对候选站位相距 %.2f 米，朝向差 %+.1f°。'%(delta['distance_m'],delta['yaw_deg']))
        print('室内' if trial['inside_meeting'] else '门外或开放区',
              '静态包络通过' if trial['footprint_clear'] else '静态包络未通过')
    else:
        print('全局定位未确认，保留记录，不用候选站位代填。')
    save(out/'station.json',trial)
    print('只读复核记录',out/'station.json','未修改站位，未授权运动。')
    return 0 if pose is not None else 1
