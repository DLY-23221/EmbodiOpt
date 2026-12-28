"""Offline range-bias experiment. No points or safety decisions are modified."""
import hashlib
import tempfile
from pathlib import Path

import numpy as np
from depth43 import TL
from path6 import floor_plane
from wire43 import save
from as2_agent.mapping import sync99


def beam_key(sensor_xyz,ring):
    # Ring alone does not determine elevation in the body frame.
    az=np.arctan2(sensor_xyz[:,1],sensor_xyz[:,0])
    return np.rint(np.rad2deg(az)*2).astype(np.int64)*65536+ring.astype(np.int64)


def sample(folder):
    scans,partial=sync99.rows(folder,'lidar')
    if partial or not scans or len({(s['frame'],s['publisher']) for s in scans})!=1:
        raise ValueError('雷达采集缺失、索引不完整或来源改变')
    rows=[]
    for row in scans[::2]:
        raw,_,channels=sync99.packet(folder,row)
        if 'ring' not in channels:
            raise ValueError('缺少 ring，不能按线束复核')
        sensor=raw-TL
        x,y,z=sensor.T
        ranges=np.linalg.norm(sensor,axis=1)
        # Exclude *all* near test returns when estimating the reference floor.
        ref=(x>0)&(z<0)&(ranges>1.)&(ranges<3.4)
        model=floor_plane(*raw[ref].T)
        if model is None:
            continue
        az_ok=(x>0)&(abs(y)<x*np.tan(np.deg2rad(28)))
        elev=np.degrees(np.arctan2(z,np.hypot(x,y)))
        sel=az_ok&(elev>-55)&(elev<-17)&(ranges>.45)&(ranges<1.)
        if not sel.any():
            continue
        key=beam_key(channels['laser_xyz'][sel],channels['ring'][sel])
        ray=sensor[sel]/ranges[sel,None]
        a,b,c=model[0]
        slope=ray@np.array([a,b,-1.])
        predicted=(TL[2]-c-a*TL[0]-b*TL[1])/slope
        valid=(slope>.15)&(predicted>.30)&(predicted<1.5)
        rows.append(np.column_stack((key,np.full(len(key),row['seq']),ranges[sel],
                                     predicted,slope))[valid])
    if not rows or not any(len(row) for row in rows):
        raise ValueError('没有足够的近场回波或独立地面参考')
    return np.concatenate(rows)


def groups(rows):
    # One observation per beam bin per scan, including multiecho packets.
    order=np.lexsort((rows[:,1],rows[:,0]))
    values=rows[order]
    first=np.r_[True,np.any(np.diff(values[:,:2],axis=0)!=0,axis=1)]
    values=values[first]
    return {int(block[0,0]):block for block in np.split(values,np.flatnonzero(np.diff(values[:,0]))+1)}


def fit(train,validation):
    check=groups(validation)
    result={}
    for key,a in groups(train).items():
        b=check.get(key)
        if len(a)<40 or b is None or len(b)<20:
            continue
        residual=a[:,3]-a[:,2]
        offset=float(np.median(residual))
        if not .03<offset<.40 or np.ptp(np.percentile(residual,[10,90]))>.08:
            continue
        # Varying incidence is needed to distinguish the floor from a fixed return.
        if np.ptp(np.percentile(a[:,3],[5,95]))<.05:
            continue
        delta=b[:,3]-b[:,2]-offset
        p90=float(np.percentile(abs(delta),90))
        if p90>.05 or abs(np.median(delta))>.025:
            continue
        lo=max(a[:,2].min(),b[:,2].min())
        hi=min(a[:,2].max(),b[:,2].max())
        if hi<=lo:
            continue
        result[key]=dict(offset_m=offset,min_m=float(lo),max_m=float(hi),
                         training=len(a),validation=len(b),validation_p90_m=p90)
    return result


def lookup(keys,ranges,model):
    delta=np.zeros(len(keys))
    if model:
        codes=np.array(sorted(model))
        i=np.minimum(np.searchsorted(codes,keys),len(codes)-1)
        lo,hi,bias=np.array([[model[k][name] for name in ('min_m','max_m','offset_m')]
                             for k in codes]).T
        valid=(codes[i]==keys)&(ranges>=lo[i])&(ranges<=hi[i])
        delta[valid]=bias[i[valid]]
    return delta>0,delta


def run(folders,root):
    # A copy of the training record is not a test set.
    digests=[hashlib.sha256((p/'lidar.jsonl').read_bytes()).hexdigest() for p in folders]
    if len(set(digests))!=3:
        raise ValueError('估计、筛选和测试需要三份独立的采集')
    train,validation,test=map(sample,folders)
    model=fit(train,validation)
    ok,delta=lookup(test[:,0],test[:,2],model)
    info=dict(verified=False,diagnostic_only=True,sources=[f.name for f in folders],
              index_sha256=digests,stable_bins=len(model),holdout_points=len(test),
              evaluated=int(ok.sum()),offsets=model)
    if ok.any():
        # Vertical deviation from an independently fitted plane. Positive
        # values indicate short returns. No snapping to the estimated floor.
        before=(test[:,3]-test[:,2])*test[:,4]
        after=before-delta*test[:,4]
        info['absolute_height_mm_median_p95']=[
            np.round(np.percentile(abs(v[ok])*1000,[50,95]),2).tolist()
            for v in (before,after)]
        info['worsened_over_20mm']=int(np.sum(ok&(abs(after)>abs(before)+.02)))
    path=Path(tempfile.mkdtemp(dir=root,prefix='near_floor_'))
    save(path/'diagnostic.json',info)
    print('仅做离线测距诊断，未改点云或地图。方向数',len(model),
          '测试点数',int(ok.sum()),'绝对高度残差中位数和 P95（毫米）',
          info.get('absolute_height_mm_median_p95'),'报告',path)
    return 0
