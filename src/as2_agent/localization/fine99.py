"""Read-only, three-scan GLIM relocalization against the original 2 cm occupied voxels."""
import math
import json
import hashlib

import numpy as np
from scipy.spatial import cKDTree

from as2_agent.localization import lidar86 as lidar
from as2_agent.localization import map86 as visual
from as2_agent.navigation.maps57 import match60, MATCH_MIN_SCORE, MATCH_SCORE_GAP
from depth43 import TL,ROT
from path6 import floor_plane


def evaluate(tree,world,yaw):
    """Test points withheld from refinement. Compare 25 cm translations in 24 directions."""
    if len(world)<180:
        return dict(accepted=False,reason='SPARSE')
    def likelihood(q):
        d,ids=tree.query(q,distance_upper_bound=.15)
        return float(np.mean(np.exp(-.5*(d/.05)**2))),d,ids
    score,d,ids=likelihood(world)
    unique=len(np.unique(ids[d<.15]))
    bands=[]
    for z in (.30,1.10,1.90):
        mask=(world[:,2]>z)&(world[:,2]<=z+.80)
        if mask.sum()>=30:
            bands.append(float(np.mean(d[mask]<.15)))
    support=float(np.mean(d<.15))
    info=dict(score=score,support=support,bands=bands,unique_voxels=unique,held_out=len(world),accepted=False)
    if unique<.25*len(world) or support<.70 or score<.50 or sum(b>=.60 for b in bands)<2:
        return dict(info,reason='WEAK_STRUCTURE')
    shifted=[likelihood(world+[.25*np.cos(a),.25*np.sin(a),0])[0]
             for a in yaw+np.arange(24)*np.pi/12]
    margin=score-max(shifted)
    if margin<.10:
        info['shift_scores']=shifted
    return dict(info,margin=margin,accepted=margin>=.10,
                reason='MATCH' if margin>=.10 else 'AMBIGUOUS_SHIFT')


def select(candidates):
    if not candidates:
        return None
    best,score=max(candidates,key=lambda c:c[1])
    if any(score-s<MATCH_SCORE_GAP and not visual.close(best,q) for q,s in candidates):
        return None
    return best


def agree(fixes,results,extended=()):
    if len(fixes)!=3 or any(f is None for f in fixes):
        return None
    pose=visual.consensus(fixes)
    if pose is None:
        return None
    for row in (*results,*extended):
        v=row.get('visual',{})
        # DEPTH_CONFLICT rejects the PnP fit itself. It supplies no competing
        # position against three independent, validated GLIM scan matches.
        if row.get('reason')=='SENSOR_CONFLICT' or v.get('reason')=='AMBIGUOUS':
            return None
        for known in (row.get('pose'),v.get('pose')):
            if known is not None and not visual.close(known,pose):
                return None
    return pose


def axis_review(rows,results,extended,*,mixed=False):
    """Describe directional ambiguity without issuing a position or relaxing acceptance."""
    reasons=[r['reason'] for r in rows]
    if (len(rows)!=3 or reasons.count('AMBIGUOUS_SHIFT')<(2 if mixed else 3)
            or set(reasons)-{'AMBIGUOUS_SHIFT','MATCH'}):
        return None
    best=[max((c for c in r.get('checks',()) if 'margin' in c),key=lambda c:c['score'],
              default=None) for r in rows]
    if any(c is None for c in best):
        return None
    fixes=[np.array(c['pose']) for c in best]
    if agree(fixes,results,extended) is None:
        return None
    best=[c for c,r in zip(best,reasons) if r=='AMBIGUOUS_SHIFT']
    scores=np.array([c['shift_scores'] for c in best])
    direction=np.argmax(scores,axis=1)
    angles=np.array([c['pose'][2] for c in best])+direction*np.pi/12
    # An axis is undirected. Swapping its two ends must not change the label.
    if np.min(np.abs(np.cos(angles[:,None]-angles)))<np.cos(np.deg2rad(20)):
        return None
    across=scores[np.arange(len(best))[:,None],(direction[:,None]+[6,18])%24]
    base=np.array([c['score'] for c in best])
    if np.any(base-across.max(1)<.10):
        return None
    along=scores[np.arange(len(best))[:,None],(direction[:,None]+[0,12])%24]
    axis=np.rad2deg(np.angle(np.mean(np.exp(2j*angles))))/2%180
    return dict(reason='AXIS_UNCERTAIN',axis_deg=round(float(axis),2)%180,shift_m=.25,
                base=float(base.mean()),along=np.sort(along,axis=1).mean(0).tolist(),
                across=np.sort(across,axis=1).mean(0).tolist())


def seeds_for(index,cloud):
    """Keep competing 6 m and 9 m hypotheses even when the first radius has a hit."""
    seeds=[]
    stats=[]
    ranges=np.linalg.norm(cloud[:,:2],axis=1)
    for radius in (lidar.EXT_RADIUS,lidar.NEAR_RADIUS):
        live=lidar.columns(cloud[ranges<radius])
        options=[]
        coarse={}
        match60(index.fixed,live,coarse,diagnostic_poses=options,template_limit=180)
        stats.append(dict(radius_m=radius,reason=coarse.get('reason'),proposals=len(options)))
        for score,tf in options:
            if score<MATCH_MIN_SCORE or options[0][0]-score>=MATCH_SCORE_GAP:
                break
            q=tf*[.05,.05,1.]
            if not any(math.dist(q[:2],s[:2])<.03 and abs(visual.wrap(q[2]-s[2]))<.01 for s in seeds):
                seeds.append(q)
    return seeds,stats


def possible(coarse,test,seed):
    # Even an accepted refinement can move the seed by 15 cm and rotate it
    # by 5 degrees. Include those extremes, the final 15 cm support radius
    # and the half-diagonal of the coarse voxel. Only reject impossible fits.
    shift=2*np.sin(np.deg2rad(2.5))*np.linalg.norm(test[:,:2],axis=1)
    bound=.15+.15+shift+np.sqrt(3)*.10+1e-6
    d=coarse.query(visual.world_points(test,seed),distance_upper_bound=float(bound.max()))[0]
    return np.mean(d<=bound)>=.70


def split_scan(cloud,height):
    """Reproduce the training/validation split for any proposed pose."""
    _,ix=np.unique(np.floor(cloud/.08).astype(int),axis=0,return_index=True)
    measured=cloud[ix].copy()
    measured[:,2]+=height
    order=np.random.default_rng(99).permutation(len(measured))
    return measured[order[::2]],measured[order[1::2]]


class Reference:
    def __init__(self,folder,meta,index=None):
        geo=json.loads((folder/'mapping.json').read_text())
        if (geo.get('live') is not False or not geo.get('candidate_only') or
                geo['revision']!=meta['revision'] or meta.get('source')!='GLIM99'):
            raise ValueError('需要同一版本的离线 GLIM 占据图与定位库')
        expected=geo.get('occupied_sha256')
        if expected and expected!=hashlib.sha256((folder/'occupied.xyz').read_bytes()).hexdigest():
            raise ValueError('占据体素文件已变化')
        points=np.memmap(folder/'occupied.xyz',dtype='<f4',mode='r').reshape(-1,4)
        if not np.allclose(points[:,3],.02) or not np.isfinite(points).all():
            raise ValueError('三维占据体素与细图不符')
        if not expected:
            # Original stage-5 exports predate the digest. Re-project the fixed-height
            # obstacle layer and compare to the one recorded from these voxels.
            with np.load(folder/'evidence.npz') as old:
                mask=old['raw_xy']==100
                lo=old['origin_index']
            z=np.floor(points[:,2]*50)
            low_layer=round(geo.get('low_min_m',.06)*50)
            xy=np.floor(points[((z>=low_layer)&(z<48))|(z<-3),:2]*50).astype(int)-lo
            if ((xy<0)|(xy>=mask.shape)).any():
                raise ValueError('占据体素超出原栅格')
            projected=np.zeros_like(mask)
            projected[tuple(xy.T)]=True
            if not np.array_equal(mask,projected):
                raise ValueError('占据体素与保存的原始投影不一致')
        self.revision=meta['revision']
        self.tree=cKDTree(points[(points[:,2]>.30)&(points[:,2]<2.68),:3])
        bins=np.floor(self.tree.data/.20).astype(np.int32)
        if not len(bins):
            raise ValueError('无可用三维结构')
        local=(bins-bins.min(axis=0)).T
        _,first=np.unique(np.ravel_multi_index(local,local.max(axis=1)+1),return_index=True)
        self.coarse=cKDTree(bins[first]*.20+.10)
        self.index=index if index is not None else lidar.index_for(folder,meta,radius=lidar.EXT_RADIUS)

    def frame(self,raw,*,check_pose=None):
        cloud=lidar.cloud(raw,radius=lidar.EXT_RADIUS)
        base=raw[np.isfinite(raw).all(1)]@ROT['CAD_Z90'].T+TL
        plane=floor_plane(*base.T)
        if plane is None or len(cloud)<500:
            return None,dict(reason='SPARSE_OR_FLOOR')
        height=-float(plane[0][2])
        if not .20<height<.43:
            return None,dict(reason='FLOOR')
        # Keep measured points rather than voxel centres, avoid over-weighting near walls.
        train,test=split_scan(cloud,height)
        seeds,search=seeds_for(self.index,cloud)
        if not seeds:
            return None,dict(reason='NO_SEEDS',search=search)
        ranked=[]
        checks=[]
        skipped=0
        for seed in seeds:
            if not possible(self.coarse,test,seed):
                skipped+=1
                continue
            pose=lidar.refine_scan(self.tree,train,seed)
            if pose is None or not visual.close(pose,seed):
                continue
            if any(math.dist(c['pose'][:2],pose[:2])<.01 and
                   abs(visual.wrap(c['pose'][2]-pose[2]))<.005 for c in checks):
                continue
            issue=check_pose(pose) if check_pose is not None else None
            if issue:
                checks.append(dict(pose=pose.tolist(),reason=issue))
                continue
            info=evaluate(self.tree,visual.world_points(test,pose),pose[2])
            checks.append(dict(info,pose=pose.tolist()))
            if 'margin' in info:
                ranked.append((pose,info['score']))
        pose=select(ranked)
        reason='NO_SUPPORT' if not ranked else 'AMBIGUOUS_POSE'
        if pose is not None:
            best=max((r for r in checks if 'margin' in r),key=lambda c:c['score'])
            reason=best['reason']
            if not best['accepted']:
                pose=None
        return pose,dict(reason=reason,checks=checks,seeds=len(seeds),excluded=skipped,search=search,height_m=height)

    def burst(self,frames,baseline):
        if len(frames)!=3 or len(baseline['results'])!=3:
            raise ValueError('需要三帧配对观测')
        fixes,rows=zip(*(self.frame(f['points']) for f in frames))
        extra=(baseline.get('extended') or {}).get('frames',())
        pose=agree(fixes,baseline['results'],extra)
        partial=axis_review(rows,baseline['results'],extra) if pose is None else None
        reason='MATCH' if pose is not None else 'UNRESOLVED'
        return pose,dict(reason=partial['reason'] if partial else reason,frames=rows,
                         axis_review=partial,pose=pose.tolist() if pose is not None else None)


def retry(folder,frames,meta,record,bank=None):
    if (record.get('pose') is not None or meta.get('source')!='GLIM99' or
            not (folder/'occupied.xyz').is_file() or not (folder/'mapping.json').is_file()):
        return record.get('pose'),record
    bank=bank or Reference(folder,meta)
    if bank.revision!=record['revision'] or bank.revision!=meta['revision']:
        raise ValueError('复核地图版本不一致')
    pose,review=bank.burst(frames,record)
    print('GLIM 三维复核',review['reason'],[r['reason'] for r in review['frames']])
    axis=review['axis_review']
    if axis:
        print('三帧指向同一片区域，沿地图 %.1f° 方向的位置仍不确定，未输出完整坐标。'%axis['axis_deg'])
    return pose,dict(record,fine99=review,pose=review['pose'])


def load_query(folder,meta,seen):
    source=json.loads((folder.parent/'survey.json').read_text())
    if source['revision']==meta['revision'] or source['calibration']!=meta['calibration']:
        raise ValueError('同图记录或标定不一致')
    frames=visual.replay_pairs(folder,source['revision'])
    hashes={hashlib.sha256(f['points'].tobytes()).digest() for f in frames}
    if (len(hashes)!=3 or hashes&seen or any(f['image'] is None for f in frames)):
        raise ValueError('重复点云或图像无效')
    seen.update(hashes)
    return frames


def replay(folder,root,dest):
    """Compare on the same stationary triplets. No use of source poses or room labels."""
    import cv2
    from wire43 import save
    meta=json.loads((folder/'survey.json').read_text())
    refs=visual.load(folder)
    indexes=(lidar.index_for(folder,meta),lidar.index_for(folder,meta,radius=lidar.EXT_RADIUS))
    bank=Reference(folder,meta,indexes[1])
    groups=sorted(f.parent for f in root.rglob('query_*/pair_2.npz')
                  if (f.parent.parent/'survey.json').is_file())
    if not groups:
        raise ValueError('查询库中未找到独立静止三帧记录')
    rows=[]
    skipped=[]
    seen=set()
    for d in groups:
        try:
            frames=load_query(d,meta,seen)
        except (ValueError,KeyError,OSError) as exc:
            skipped.append(dict(folder=str(d),reason=str(exc)))
            continue
        print('跨图回放',len(rows)+1,'/',len(groups),d.name,flush=True)
        _,record=visual.estimate_frames(folder,frames,meta,refs,indexes=indexes)
        old=record['pose']
        _,record=retry(folder,frames,meta,record,bank)
        seq=len(rows)+1
        file=f'query_{seq:02}.json'
        save(dest/file,dict(record,folder=str(d),baseline_pose=old,measured=False))
        reason='BASELINE' if old is not None else record['fine99']['reason']
        rows.append(dict(query=d.name,file=file,pose=record['pose'],reason=reason,
                         axis_review=record.get('fine99',{}).get('axis_review')))
    return dict(count=len(rows),baseline=sum(r['reason']=='BASELINE' for r in rows),
                candidates=sum(r['pose'] is not None for r in rows),rows=rows,skipped=skipped,measured=False)
