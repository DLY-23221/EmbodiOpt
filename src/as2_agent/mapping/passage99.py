"""Stage six offline passage tests. No candidate changes a published map or a live command."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from as2_agent.mapping import navigation99 as nav
from wire43 import save


def supported(world,origins,deltas,level,grid,lo):
    """The calibrated ray must terminate on independently measured ground."""
    d=world-origins
    end=world+d*(deltas/np.maximum(np.linalg.norm(d,axis=1),1e-8))[:,None]
    xy=np.floor(end[:,:2]*50).astype(int)-lo
    ok=(deltas>0)&(abs(end[:,2]-level)<.04)&((xy>=0)&(xy<grid.shape)).all(1)
    ok[ok]=grid[tuple(xy[ok].T)]==0
    return ok


def recheck(kind,conflict,xy,*,seen,samples,grounded):
    # A single unsupported low voxel vetoes the entire column. Earlier crossing
    # rays alone are insufficient. Keep all mixed, remote and high columns.
    mask=np.zeros_like(conflict,dtype=bool)
    mask[tuple(xy[seen].T)]=True
    veto=seen&((samples<1)|(samples!=grounded))
    mask[tuple(xy[veto].T)]=False
    return mask&conflict&(kind==nav.LOW)


def bias_trial(folder,out,calibration,grid,lo,meta):
    from as2_agent.mapping import near_floor99 as near
    from as2_agent.mapping import sync99
    from depth43 import TL
    from as2_agent.mapping.surface99 import _indices
    data=json.loads(calibration.read_text())
    model={int(k):v for k,v in data['offsets'].items()}
    source,scans,p,chosen=nav.inputs(Path(meta['geometry']))
    if (not data.get('diagnostic_only') or data.get('verified') is not False or
            source.resolve()!=Path(meta['source']).resolve() or
            hashlib.sha256((source/'lidar.jsonl').read_bytes()).hexdigest() in data['index_sha256']
            or len(set(data['index_sha256']))!=3 or len(model)!=data['stable_bins']):
        raise ValueError('需要独立于本次建图的标定和复核记录')
    with np.load(folder/'projection.npz') as f:
        if not np.array_equal(f['selected'],chosen):
            raise ValueError('采样帧不匹配')
        levels=f['baseline']
    with np.load(folder/'review.npz') as f:
        keys,seen,remote,disputed=[f[k] for k in ('low_keys','low_seen','low_remote','conflict_xy')]
        if not np.array_equal(f['candidate_xy'],grid) or not np.array_equal(f['origin_index'],lo):
            raise ValueError('低回波证据与地图不匹配')
    with np.load(folder/'evidence.npz') as f:
        kind=f['kind_xy']
    def code(k):
        return (k[:,0].astype(np.int64)*65536+k[:,1])*65536+k[:,2]
    xy=keys[:,:2]-lo
    if (len(levels)!=len(chosen) or kind.shape!=grid.shape or disputed.shape!=grid.shape or
            ((xy<0)|(xy>=grid.shape)).any() or len(xy)!=len(seen) or len(xy)!=len(remote)):
        raise ValueError('低回波观测维度或位置不匹配')
    wanted=np.flatnonzero(seen&~remote&disputed[tuple(xy.T)])
    wanted=wanted[np.argsort(code(keys[wanted]))]
    idx=code(keys[wanted])
    samples,calibrated,grounded=np.zeros((3,len(keys)),np.int32)
    t,r,s=p['origins'],p['rotations'],p['stamp']
    for j,i in enumerate(chosen):
        if not np.isfinite(levels[j]):
            continue
        raw,offset,ch=sync99.packet(source,scans[p['scan_seq'][i]-1])
        sensor=raw-TL
        radius=np.linalg.norm(sensor,axis=1)
        mask=(radius>.45)&(radius<1.)&((abs(raw[:,0])>.42)|(abs(raw[:,1])>.25))
        rays=np.column_stack((sensor[mask],offset[mask])).astype('<f4')
        if not len(rays):
            continue
        dt=s[i+1]-s[i]
        world=nav.occ.correct(rays,r[i],t[i],r[i+1],t[i+1],dt)
        hit=_indices(idx,code(np.floor(world.astype('<f4').astype(float)*50).astype(int)))
        sel=(hit>=0)&nav.low_returns(world[:,2],levels[j],meta.get('low_min_m',.06))
        if not sel.any():
            continue
        ids=wanted[hit[sel]]
        src=np.flatnonzero(mask)[sel]
        angles=near.beam_key(ch['laser_xyz'][src],ch['ring'][src])
        ok,delta=near.lookup(angles,radius[src],model)
        orig=t[i]+np.clip(rays[sel,3:4].astype(float)/dt,0,1)*(t[i+1]-t[i])
        floor=supported(world[sel],orig,delta,levels[j],grid,lo)
        for counts,test in ((samples,ids),(calibrated,ids[ok]),(grounded,ids[floor])):
            np.add.at(counts,test,1)
    maybe=recheck(kind,disputed,xy,seen=seen,samples=samples,grounded=grounded)
    maybe&=(grid==100)
    np.savez_compressed(out/'low_trial.npz',origin_index=lo,cell_m=.02,candidate_only=True,
                        hypothesis_xy=maybe,low_keys=keys,samples=samples,grounded=grounded,calibrated=calibrated)
    route=np.floor(p['body_xy_yaw'][:,:2]*50).astype(int)-lo
    inside=((route>=0)&(route<grid.shape)).all(1)
    u=tuple(route[inside].T)
    report=dict(calibration=str(calibration),disputed=int(disputed.sum()),hits=int(samples.sum()),
                calibrated=int(calibrated.sum()),on_ground=int(grounded.sum()),columns=int(maybe.sum()),
                center_before=int((grid[u]==100).sum()),center_affected=int(maybe[u].sum()),
                candidate_only=True,live=False)
    save(out/'low_trial.json',report)
    return maybe,report


def clear(grid,lo,poses,width):
    """Bound the motion of every body point between consecutive samples."""
    points=np.array(poses,float)
    if (points.ndim!=2 or points.shape[1]!=3 or not len(points) or
            not np.isfinite(points).all() or width not in (.42,.38)):
        return False
    points[:,2]=np.unwrap(points[:,2])
    delta=np.diff(points,axis=0)
    reach=np.linalg.norm(delta[:,:2],axis=1)+np.hypot(.36,width/2)*abs(delta[:,2])
    if np.sum(reach)>30:
        return False
    # Any point on a segment lies within 2 mm of its nearest sampled pose.
    steps=np.maximum(np.ceil(reach/.004).astype(int),1)
    knots=np.r_[0,np.cumsum(steps)]
    samples=np.column_stack([np.interp(np.arange(knots[-1]+1),knots,v) for v in points.T])
    return bool(nav.footprint(grid,lo,samples,width,padding=.002).all())


def paths(length):
    """Centreline offsets and derivatives in the measured section frame."""
    s=np.linspace(-length/2,length/2,int(np.ceil(length/.04))+1)
    u=2*s/length
    yield 'AXIAL',s,0*u,0*u
    for deg in range(2,21,2):
        for sign in (1,-1):
            slope=sign*np.tan(np.deg2rad(deg))
            yield 'DIAGONAL',s,s*slope,0*u+slope
    for shift in np.arange(.04,.401,.04):
        for sign in (1,-1):
            d=sign*shift
            # Smooth lane change with level ends, plus single bends in both directions.
            yield 'S_CURVE',s,d*u*(3-u*u)/2,d*3*(1-u*u)/length
            if 8*shift/length**2<=1.6:
                for deg in (0,-8,8):
                    m=np.tan(np.deg2rad(deg))
                    yield 'BEND',s,m*s+d*(1-u*u),m-4*d*u/length


def cross(grid,lo,cut,width,*,door='UNKNOWN'):
    """Find a short, continuous swept path through the entire test strip."""
    if cut.get('door') and door!='OPEN':
        return None
    center=np.array([cut['x_m'],cut['y_m']])
    yaw=np.deg2rad(cut['yaw_deg'])
    w,l=cut['width_m'],cut['length_m']
    if not (.72<=l<=5 and width in (.38,.42) and width<w<=5):
        return None
    forward=np.array([np.cos(yaw),np.sin(yaw)])
    side=np.array([-forward[1],forward[0]])
    for name,s,y,slope in paths(l):
        # Lateral projection of both ends in the local frame must fit the strip.
        edge=(.36*abs(slope)+width/2)/np.hypot(1.,slope)
        start=np.max(-w/2+edge-y)
        end=np.min(w/2-edge-y)
        if end<start:
            continue
        offsets=np.linspace(start,end,int(np.ceil((end-start)/.005))+1)
        xy=center+np.outer(s,forward)+np.outer(y,side)
        base=np.column_stack([xy,yaw+np.arctan(slope)])
        shifts=np.outer(offsets,np.r_[side,0.])
        index=np.arange(len(offsets))
        # Screen discrete poses cheaply, then check each whole segment.
        for k in np.unique(np.round(np.linspace(0,len(s)-1,11)).astype(int)):
            index=index[nav.footprint(grid,lo,base[k]+shifts[index],width,padding=.002)]
            if not len(index):
                break
        if not len(index):
            continue
        groups=np.split(index,np.where(np.diff(index)>1)[0]+1)
        for ids in sorted(groups,key=len,reverse=True):
            for j in sorted(ids,key=lambda a:abs(a-ids.mean())):
                candidate=base+shifts[j]
                if not nav.footprint(grid,lo,candidate,width,padding=.002).all():
                    continue
                if clear(grid,lo,candidate,width):
                    return dict(family=name,offset_m=float(offsets[j]),poses=candidate.tolist(),
                                width_m=width,length_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()))
    return None


def check_section(grid,lo,cut,state):
    # The first stage-5 section file predates explicit door flags.
    requires_door=bool(cut.get('door') or '会议室' in cut['name'] or '门口' in cut['name'])
    cut=dict(cut,door=requires_door)
    pose=[cut['x_m'],cut['y_m'],np.deg2rad(cut['yaw_deg'])]
    straight=nav.corridor(grid,lo,pose,cut['length_m']+.72,cut['width_m'])
    return dict(cut=cut,door=state if requires_door else None,straight=straight,
                normal=cross(grid,lo,cut,.42,door=state),narrow=cross(grid,lo,cut,.38,door=state))


def end_hits(grid,lo,kinds,cut):
    """Diagnose the original 38 cm straight strip, including the two omitted ends."""
    xy=np.array([cut['x_m'],cut['y_m']])
    a=np.deg2rad(cut['yaw_deg'])
    width,length=cut['width_m'],cut['length_m']
    offset=nav.corridor(grid,lo,[*xy,a],length,width)['offset_m']
    if offset is None:
        return None
    u=np.array([np.cos(a),np.sin(a)])
    v=np.array([-u[1],u[0]])
    hits=[]
    pad=(abs(u).sum())*.01
    for sign in (-1,1):
        center=xy+offset*v+sign*(length/2+.18)*u
        idx=np.mgrid[-16:17,-16:17].reshape(2,-1).T+np.floor(center*50).astype(int)-lo
        d=(idx+lo+.5)*.02-center
        selected=(abs(d@u)<=.18+pad)&(abs(d@v)<=.19+pad)
        selected&=(abs(d)<=.18*abs(u)+.19*abs(v)+.01).all(1)
        keep=selected&((idx>=0)&(idx<grid.shape)).all(1)
        cells=tuple(idx[keep].T)
        block=grid[cells]==100
        kind=kinds[cells][block]
        hits.append(dict(occupied=len(kind),unknown=int((grid[cells]<0).sum()+np.sum(selected&~keep)),
                         only_low=int((kind==nav.LOW).sum()),wall=int(((kind&nav.WALL)!=0).sum()),
                         drop=int(((kind&nav.DROP)!=0).sum())))
    return dict(offset_m=offset,entry=hits[0],exit=hits[1])


def inputs(folder):
    from as2_agent.localization import map86
    meta=json.loads((folder/'mapping.json').read_text())
    if (not meta.get('candidate_only') or meta.get('live') is not False or meta['cell_m']!=nav.CELL
            or meta['projection']!='local_ground'):
        raise ValueError('需要第五阶段离线局部地面导航图')
    with np.load(folder/'grid.npz') as f:
        grid,lo=f['grid_xy'],f['origin_index']
        if (not f['candidate_only'] or f['cell_m']!=nav.CELL or list(grid.shape)!=meta['shape_xy']
                or not np.array_equal(lo,meta['origin_index']) or not np.isin(grid,[-1,0,100]).all()):
            raise ValueError('栅格与地图参数不符')
    if 'manual99' in meta:
        from as2_agent.mapping.cleanup99 import reviewed
        expected,kinds=reviewed(folder,lo,meta['manual99']['parent_revision'])
        if not np.array_equal(expected,grid):
            raise ValueError('人工修订记录与栅格不一致')
    else:
        with np.load(folder/'evidence.npz') as f:
            kinds=f['kind_xy']
            if not np.array_equal(f['origin_index'],lo) or kinds.shape!=grid.shape:
                raise ValueError('占用证据与地图坐标不一致')
        with np.load(folder/'review.npz') as f:
            if not np.array_equal(f['origin_index'],lo) or not np.array_equal(f['candidate_xy'],grid):
                raise ValueError('细栅格与复核图不符')
    if (map86.digest(nav.coarse(grid,lo,(kinds&nav.WALL)>0))!=meta['revision'] or
            map86.digest(map86.unpack(folder/'current.npz'))!=meta['revision']):
        raise ValueError('细栅格、规划栅格和版本不符')
    spec=json.loads((folder/'sections.json').read_text())
    cuts=nav.sections(spec,meta['poses_sha256'],lo,[])
    if not cuts:
        raise ValueError('需要至少一个与轨迹版本对应的通道截面')
    for cut,src in zip(cuts,spec['sections']):
        cut.pop('measurements')
        cut['door']=bool(src.get('door'))
    return meta,grid,lo,kinds,cuts


def run(args,root):
    import cv2
    from as2_agent.localization import fine99
    folder=args.folder.resolve()
    meta,grid,lo,kinds,cuts=inputs(folder)
    if 'manual99' in meta and (args.near or args.queries):
        raise ValueError('近场和重定位请用原始三维图复核，人工修订只影响导航候选')
    dest=Path(tempfile.mkdtemp(prefix='verification_',dir=root))
    print('第六阶段离线复核',dest,flush=True)
    cv2.setNumThreads(2)
    rows=[]
    for cut in cuts:
        row=check_section(grid,lo,cut,args.door)
        row['ends']=end_hits(grid,lo,kinds,cut)
        rows.append(row)
        print(cut['name'],'全程直行净宽 cm',round(100*row['straight']['width_m'],2),
              '42 / 38 cm 扫掠',*[row[k]['family'] if row[k] else '—' for k in ('normal','narrow')],flush=True)
    report=dict(candidate_only=True,live=False,measured=False,folder=str(folder),revision=meta['revision'],
                poses_sha256=meta['poses_sha256'],sections=rows,localization=None,low_trial=None)
    if 'manual99' in meta:
        report['manual99']=meta['manual99']
    save(dest/'verification.json',report)
    if args.near:
        if hashlib.sha256((Path(meta['geometry'])/'poses.npz').read_bytes()).hexdigest()!=meta['poses_sha256']:
            raise ValueError('原始轨迹与建图时不一致')
        mask,trial=bias_trial(folder,dest,args.near.resolve(),grid,lo,meta)
        report['low_trial']=trial
        print('近场对照影响中心冲突帧',trial['center_affected'],'/',trial['center_before'],flush=True)
        alternate=grid.copy()
        alternate[mask]=0
        report['counterfactual']=[check_section(alternate,lo,c,args.door) for c in cuts]
        save(dest/'verification.json',report)
    if args.queries:
        report['localization']=stats=fine99.replay(folder,args.queries.resolve(),dest)
        save(dest/'verification.json',report)
        print('跨次重定位候选',stats['baseline'],'→',stats['candidates'],'/',stats['count'],
              '跳过',len(stats['skipped']),'组。没有实测坐标，未验证绝对误差。')
    render(dest,report,grid,lo)
    print('只读复核报告',dest/'index.html')
    return 0


def render(dest,report,grid,lo):
    import cv2
    # Raster origin is at the upper left. World X is up, Y is left.
    image=np.full((*grid.shape,3),(47,34,21),np.uint8)
    image[grid==0]=(225,231,217)
    image[grid==100]=(82,111,213)
    if not cv2.imwrite(str(dest/'ground.png'),image[::-1,::-1]):
        raise OSError('写入通行图失败')
    content=dict(report,origin=lo.tolist(),shape=list(grid.shape))
    payload=json.dumps(content,allow_nan=False,ensure_ascii=False).replace('<',r'\u003c')
    html=Path(__file__).with_suffix('.html').read_text()
    (dest/'index.html').write_text(html.replace('__DATA__',payload))


def arrow(pose,lo,shape):
    xy=np.floor(np.asarray(pose[:2])/nav.CELL).astype(int)-lo
    if np.any(xy<0) or np.any(xy>=shape):
        return None
    center=(shape-xy-1)[::-1]
    return center,center-np.rint(40*np.array([np.sin(pose[2]),np.cos(pose[2])])).astype(int)


def plot_pose(folder,output,pose,revision):
    """Mark one read-only fix. The arrow is a heading indication, not a planned leg."""
    import cv2
    meta=json.loads((folder/'mapping.json').read_text())
    if meta['revision']!=revision or meta.get('candidate_only') is not True:
        return
    image=cv2.imread(str(folder/'grid.png'))
    if image is None or list(image.shape[:2])!=meta['shape_xy']:
        return
    points=arrow(pose,meta['origin_index'],meta['shape_xy'])
    if points is None:
        return
    center,tip=map(tuple,points)
    for color,size in [((45,25,12),11),((255,235,90),6)]:
        cv2.circle(image,center,16,color,size,cv2.LINE_AA)
        cv2.arrowedLine(image,center,tip,color,size,cv2.LINE_AA,tipLength=.34)
    if cv2.imwrite(str(output/'position.png'),image):
        print('候选位置与朝向（上方 +X，左侧 +Y）',(output/'position.png').resolve().as_uri())
