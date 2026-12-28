"""Stage 5. Local ground evidence and 3D ray tracing from verified GLIM poses, offline only."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

from as2_agent.mapping import occupancy99 as occ
from as2_agent.mapping import replay99
from as2_agent.mapping import sync99
from depth43 import TL,parameters
from wire43 import save

CELL=.02


def batch(dest,writer):
    """Use the project's pinned, local OctoMap. No system installation."""
    root=replay99.BUILD/'root/usr'
    lib=root/'lib/x86_64-linux-gnu'
    source=Path(__file__).with_name('octree99.cpp')
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        exe=Path(tmp)/'octree99'
        subprocess.run(['g++','-O3','-DNDEBUG','-std=c++17','-I'+str(root/'include'),source,
                        lib/'liboctomap.a',lib/'liboctomath.a','-o',exe],check=True)
        log=dest/'octree.log'
        with log.open('wb') as fp,subprocess.Popen([exe,dest/'occupied'],stdin=subprocess.PIPE,
                stdout=fp,stderr=fp) as proc:
            try:
                with proc.stdin as stream:
                    writer(stream)
            except BrokenPipeError:
                raise RuntimeError(f'三维地图写入失败，查看 {log}') from None
            except BaseException:
                proc.kill()
                raise
            if proc.wait():
                raise RuntimeError(f'三维地图生成失败，查看 {log}')


def intervals(stamp,seq,gaps,scans):
    if (stamp.ndim!=1 or seq.shape!=stamp.shape or len(seq)<2 or seq.dtype.kind not in 'iu'
            or not np.isfinite(stamp).all() or seq[0]<1 or seq[-1]>len(scans)
            or (np.diff(seq.astype(np.int64))<=0).any() or (np.diff(stamp)<=0).any()):
        raise ValueError('位姿时间或雷达序号异常')
    rows=[scans[i-1] for i in seq]
    if (len({(r['publisher'],r['frame']) for r in rows})!=1 or
            any(r['seq']!=i or abs(t-r['stamp_ns']*1e-9)>2e-6 for t,i,r in zip(stamp,seq,rows))):
        raise ValueError('采集记录和位姿来源不一致')
    valid=(np.diff(stamp)<=.155)&(np.diff(stamp)>=.04)&(np.diff(seq)==1)
    if not np.array_equal(np.flatnonzero(~valid),gaps):
        raise ValueError('缺失位姿与登记断点不一致')
    return valid


def floor_offset(xyz,origin):
    """Single-storey survey. A broad, low-slope consensus sets the local z datum only."""
    xy=xyz[:,:2]-origin[:2]
    d2=np.einsum('ij,ij->i',xy,xy)
    z=xyz[:,2]
    use=(d2>=1.1**2)&(d2<2.6**2)&(abs(z)<.13)&(origin[2]-z>.26)&(origin[2]-z<.53)
    if use.sum()<250:
        return None
    xy,z=xy[use],z[use]
    # One vote per 10 cm patch. Reflections and densely sampled edges must not set the datum.
    ij=np.floor(xy*10).astype(int)
    key=(ij[:,0]+26)*52+ij[:,1]+26
    count=np.bincount(key)
    idx=np.flatnonzero(count>=3)
    if len(idx)<65:
        return None
    h=np.bincount(key,z)[idx]/count[idx]
    a=np.column_stack(((idx//52-25.5)*.1,(idx%52-25.5)*.1,np.ones(len(idx))))
    mask=abs(h-np.median(h))<.035
    for _ in range(2):
        if (mask.sum()<max(60,.60*len(h)) or
                np.linalg.eigvalsh(np.cov(a[mask,:2].T))[0]<.035):
            return None
        fit=np.linalg.lstsq(a[mask],h[mask],rcond=None)[0]
        mask=abs(h-a@fit)<.025
    if np.linalg.norm(fit[:2])>.035 or abs(fit[2])>.105 or mask.sum()<.6*len(h):
        return None
    return float(np.median(h[mask]))


def smooth(raw,cuts):
    """Reject isolated reference jumps. Never bridge missing estimates or pose gaps."""
    out=np.full(len(raw),np.nan)
    raw=np.asarray(raw,float)
    for part in np.split(np.arange(len(raw)),np.asarray(cuts,int)+1):
        for i in part:
            if not np.isfinite(raw[i]):
                continue
            values=raw[max(part[0],i-2):min(part[-1],i+2)+1]
            near=values[np.isfinite(values)]
            if len(near)>=2 and abs(np.median(near)-raw[i])<.025:
                out[i]=np.median(near)
    return out


def inputs(base):
    if (base/'join.json').exists():
        meta=json.loads((base/'join.json').read_text())
        if meta.get('supported') is not True:
            raise ValueError('分段拼接未通过')
        folder=Path(meta['source'])
    else:
        meta=json.loads((base/'loop.json').read_text())
        full=json.loads((base.parent/'full_map.json').read_text())
        if not (meta.get('loop_supported') and meta.get('gaps_supported') and
                any(p['name']==base.name and p.get('loop_supported') for p in full['parts'])):
            raise ValueError('单段回环和断点尚未通过复核')
        folder=Path(full['source'])
    cfg=json.loads((folder/'session.json').read_text())
    scans,partial=sync99.rows(folder,'lidar')
    if (cfg.get('schema')!=99 or cfg.get('calibration')!=parameters() or partial
            or cfg.get('status') in (None,'RECORDING') or not scans):
        raise ValueError('需要同一标定下的完整采集')
    with np.load(base/'poses.npz',allow_pickle=False) as f:
        p=dict(f)
    s,r,t,seq,yaw=[p[k] for k in ('stamp','rotations','origins','scan_seq','body_xy_yaw')]
    valid=intervals(s,seq,p['gap_after_index'],scans)
    if (r.shape!=(len(s),3,3) or t.shape!=(len(s),3) or yaw.shape!=t.shape
            or not all(np.isfinite(x).all() for x in (r,t,yaw))
            or not np.allclose(np.linalg.det(r),1,atol=1e-5)
            or not np.allclose(r@r.transpose(0,2,1),np.eye(3),atol=1e-5)
            or not np.allclose((t-r@TL)[:,:2],yaw[:,:2],atol=.0001)
            or not np.allclose(np.arctan2(r[:,1,0],r[:,0,0]),yaw[:,2],atol=.0001)):
        raise ValueError('无效机身或雷达位姿')
    tr=np.column_stack((s,t,Rotation.from_matrix(r).as_quat()))
    chosen=np.array([i for i in occ.select_frames(tr) if valid[i]],int)
    if len(chosen)<3:
        raise ValueError('可用位姿太少')
    return folder,scans,p,chosen


def scan(folder,scans,p,i):
    t,r,s=p['origins'],p['rotations'],p['stamp']
    dt=s[i+1]-s[i]
    raw=replay99.points(folder,scans[int(p['scan_seq'][i])-1])
    world=occ.correct(raw,r[i],t[i],r[i+1],t[i+1],dt)
    if not np.isfinite(world).all():
        raise ValueError('无效三维坐标')
    return raw,world


def trace(dest,folder,scans,p,chosen):
    """Always integrate unflattened world XYZ. Height corrections only affect 2D labels."""
    t,s=p['origins'],p['stamp']
    offsets=[]
    def write(fp):
        for k,i in enumerate(chosen):
            if k%100==0:
                print('三维射线更新',k+1,'/',len(chosen),flush=True)
            raw,world=scan(folder,scans,p,i)
            offsets.append(floor_offset(world,t[i]))
            edges=np.searchsorted(raw[:,3],np.linspace(0,raw[-1,3],9))
            edges[-1]=len(raw)
            fp.write(struct.pack('<I',8))
            for a,b in zip(edges,edges[1:]):
                if a==b:
                    fp.write(struct.pack('<I',0))
                    continue
                u=.5*(raw[a,3]+raw[b-1,3])/(s[i+1]-s[i])
                o=t[i]+np.clip(u,0,1)*(t[i+1]-t[i])
                fp.write(struct.pack('<I3f',b-a,*o))
                fp.write(world[a:b].astype('<f4').tobytes())
        fp.write(struct.pack('<I',0))
    batch(dest,write)
    cut=np.searchsorted(chosen,p['gap_after_index'],side='right')-1
    baseline=smooth(offsets,cut)
    np.savez_compressed(dest/'projection.npz',selected=chosen,raw=np.array(offsets,float),baseline=baseline)
    return baseline


LOW,WALL,DROP,LEVEL=1,2,4,8
OPPOSING=16  # Positive counterpart to a drop. Never an obstacle by itself.
LOW_LAYER=round(occ.LOW_MIN_M/CELL)


def low_returns(z,level,minimum=occ.LOW_MIN_M):
    # Quantize the boundaries like the OctoMap coordinates, so a point
    # exactly 10 cm above a nonzero floor cannot round below the threshold.
    z=np.asarray(z,dtype='<f4')
    return (z>=np.float32(level+minimum))&(z<np.float32(level+.20))


class Evidence:
    """Match local heights back to raw OctoMap keys. Preserve all conflicting hit classes."""
    def __init__(self,lo,shape):
        self.lo=np.asarray(lo,int)
        if max(shape)>4100 or min(shape)<1:
            raise ValueError('轨迹范围超出室内地图上限')
        self.floor=np.zeros(shape,np.uint32)
        self.absolute=np.zeros(shape,np.uint32)
        # Only the two bands near ground and near the top of the body
        # require individual height labels. Middle and deep voxels always block.
        self.labels=np.zeros((*shape,37),np.uint8)

    @staticmethod
    def layers(z):
        # raw [-.18,.32) and [.82,1.06) are indexable in 37 slots
        return np.where(z>=41,z-16,z+9)

    def add(self,xyz,level):
        # OctoMap coordToKey uses a float32 position and double scale.
        p=xyz.astype('<f4').astype(float)
        k=np.floor(p*50).astype(np.int32)
        k[:,:2]-=self.lo
        if np.any(k[:,:2]<0) or np.any(k[:,:2]>=self.floor.shape):
            raise ValueError('超出投影范围')
        x,y,z=k.T
        def vote(count,mask):
            ids=np.unique(x[mask]*count.shape[1]+y[mask])
            count.ravel()[ids]+=1
        vote(self.absolute,abs(p[:,2])<.04)
        if not np.isfinite(level):
            return
        h=p[:,2]-level
        vote(self.floor,abs(h)<.04)
        use=((z>=-9)&(z<16))|((z>=41)&(z<53))
        a=h[use]
        labels=np.full(len(a),LEVEL,np.uint8)
        # Preserve the symmetric +/-6 cm mixed-evidence veto for drop recovery.
        labels[(a>=.06)&(a<occ.LOW_MIN_M)]=OPPOSING
        labels[low_returns(p[use,2],level)]=LOW
        labels[(p[use,2]>=np.float32(level+.20))&(a<=.95)]=WALL
        labels[a<-.06]=DROP
        np.bitwise_or.at(self.labels,(x[use],y[use],self.layers(z[use])),labels)

    def project(self,voxels):
        if (voxels.ndim!=2 or voxels.shape[1]!=4 or not np.isfinite(voxels).all()
                or not np.allclose(voxels[:,3],CELL)):
            raise ValueError('需要 2 cm OctoMap 体素')
        x,y,z=np.floor(voxels[:,:3]*50).astype(np.int32).T
        x-=self.lo[0]
        y-=self.lo[1]
        if min(x.min(),y.min())<0 or x.max()>=self.floor.shape[0] or y.max()>=self.floor.shape[1]:
            raise ValueError('体素超出地面范围')
        raw=np.where(self.absolute>=2,0,-1).astype(np.int8)
        hazard=((z>=LOW_LAYER)&(z<48))|(z<-3)
        raw[x[hazard],y[hazard]]=100
        mask=((z>=-9)&(z<16))|((z>=41)&(z<53))
        flags=np.zeros(len(z),np.uint8)
        flags[z<-9]=DROP
        flags[(z>=16)&(z<41)]=WALL
        flags[mask]=self.labels[x[mask],y[mask],self.layers(z[mask])]
        # Without a datum a raw risk remains blocking. Ambiguous heights
        # prevent free classification until a reliable observation exists.
        missed=mask&(flags==0)
        flags[missed&(z<-3)]=DROP
        flags[missed&(z>=LOW_LAYER)&(z<10)]=LOW
        flags[missed&(z>=10)]=WALL
        self.opposing=np.zeros_like(raw,dtype=bool)
        opposite=((flags&OPPOSING)!=0)|(missed&(z>=3)&(z<LOW_LAYER))
        self.opposing[x[opposite],y[opposite]]=True
        kinds=np.zeros_like(raw,dtype=np.uint8)
        np.bitwise_or.at(kinds,(x,y),flags&(LOW|WALL|DROP))
        grid=np.where(self.floor>=2,0,-1).astype(np.int8)
        grid[x[missed],y[missed]]=-1
        grid[kinds>0]=100
        return raw,grid,kinds


def coarse(grid,lo,wall):
    """Every 5 cm cell covers up to 4x4 fine cells. Include both sides of a straddling voxel."""
    # 2 cm cells start at multiples of 20 mm. A coarse cell spans +/-25 mm.
    axes=[]
    for l,n in zip(lo,grid.shape):
        g=np.arange((l*20-25)//50+1,((l+n)*20+24)//50+1)
        axes.append(g)
    x,y=np.meshgrid(*axes,indexing='ij')
    xy=np.column_stack((x.ravel(),y.ravel()))
    start=(xy*50-25)//20-lo
    end=(xy*50+24)//20-lo
    free=np.ones(len(xy),bool)
    risk=np.zeros(len(xy),bool)
    fixed=np.zeros(len(xy),bool)
    for i in range(4):
        for j in range(4):
            a,b=(start+(i,j)).T
            overlap=(a<=end[:,0])&(b<=end[:,1])
            inside=overlap&(a>=0)&(a<grid.shape[0])&(b>=0)&(b<grid.shape[1])
            a,b=a.clip(0,grid.shape[0]-1),b.clip(0,grid.shape[1]-1)
            free&=~overlap|(inside&(grid[a,b]==0))
            risk|=inside&(grid[a,b]==100)
            fixed|=inside&wall[a,b]
    rows=np.column_stack([xy,free*2,fixed*3,risk]).astype(np.int32)
    return rows[free|risk]


def project(dest,folder,scans,p,chosen,baseline):
    t=p['origins'][:,:2]
    lo=np.floor((t.min(0)-12.1)/CELL).astype(int)
    shape=np.ceil((t.max(0)+12.1)/CELL).astype(int)-lo
    evidence=Evidence(lo,shape)
    for j,i in enumerate(chosen):
        if j%200==0:
            print('局部地面复核',j+1,'/',len(chosen),flush=True)
        _,world=scan(folder,scans,p,i)
        evidence.add(world,baseline[j])
    vox=np.fromfile(dest/'occupied.xyz',dtype='<f4').reshape(-1,4)
    raw,grid,kinds=evidence.project(vox)
    use=np.argwhere((grid!=-1)|(raw!=-1))
    if not len(use):
        raise ValueError('没有三维观测')
    begin,end=use.min(0),use.max(0)+1
    crop=tuple(map(slice,begin,end))
    lo+=begin
    np.savez_compressed(dest/'evidence.npz',origin_index=lo,cell_m=CELL,raw_xy=raw[crop],
        local_xy=grid[crop],kind_xy=kinds[crop],opposing_xy=evidence.opposing[crop],floor_frames=evidence.floor[crop],
        absolute_frames=evidence.absolute[crop])


def footprint(grid,lo,poses,width=.42,*,padding=0.):
    """Rectangle vs squares (separating axis test), for sampled poses only."""
    poses=np.asarray(poses,float).reshape(-1,3)
    half,side=.36+padding,width/2+padding
    result=np.zeros(len(poses),bool)
    radius=int(np.ceil(np.hypot(half,side)/CELL))+1
    offsets=np.mgrid[-radius:radius+1,-radius:radius+1].reshape(2,-1)
    for first in range(0,len(poses),128):
        x,y,yaw=poses[first:first+128].T[:,:,None]
        a=np.floor(x/CELL).astype(int)+offsets[0]
        b=np.floor(y/CELL).astype(int)+offsets[1]
        dx,dy=(a+.5)*CELL-x,(b+.5)*CELL-y
        a-=lo[0]
        b-=lo[1]
        inside=(a>=0)&(a<grid.shape[0])&(b>=0)&(b<grid.shape[1])
        inside[inside]=grid[a[inside],b[inside]]==0
        c,s=np.cos(yaw),np.sin(yaw)
        pad=(abs(c)+abs(s))*CELL/2
        overlap=(abs(dx*c+dy*s)<=half+pad)&(abs(-dx*s+dy*c)<=side+pad)
        overlap&=(abs(dx)<=half*abs(c)+side*abs(s)+CELL/2)&(abs(dy)<=half*abs(s)+side*abs(c)+CELL/2)
        result[first:first+len(x)]=~np.any(overlap&~inside,axis=1)
    return result


def corridor(grid,lo,pose,length,width,*,cell=CELL,offset=.5):
    """Shared lateral interval over a straight rectangular strip, in the pose frame."""
    x,y,yaw=pose
    radius=int(np.ceil(np.hypot(length,width)/2/cell))+1
    ix,iy=np.mgrid[-radius:radius+1,-radius:radius+1]+np.floor(
        np.array([x,y])/cell+.5-offset).astype(int)[:,None,None]
    dx,dy=(ix+offset)*cell-x,(iy+offset)*cell-y
    ix-=lo[0]
    iy-=lo[1]
    free=(ix>=0)&(ix<grid.shape[0])&(iy>=0)&(iy<grid.shape[1])
    free[free]=grid[ix[free],iy[free]]==0
    c,s=np.cos(yaw),np.sin(yaw)
    pad=(abs(c)+abs(s))*cell/2
    block=(~free)&(abs(dx*c+dy*s)<length/2+pad-1e-9)
    sides=(-dx*s+dy*c)[block]
    walls=np.sort(sides[abs(sides)<width/2+pad])
    edges=np.r_[-width/2-pad,walls,width/2+pad]
    k=int(np.argmax(np.diff(edges)))
    span=max(0.,float(edges[k+1]-edges[k]-2*pad))
    return dict(width_m=round(span,4),offset_m=round(float((edges[k]+edges[k+1])/2),4) if span else None)


def dips(kind,hits,lowest,votes,baseline,remote,*,opposing=False):
    """Diagnostic: a sparse shallow tail below repeatedly observed ground."""
    return ((kind==DROP)&(hits>0)&(hits<=3)&(lowest>-.12)&(votes>=10*hits)
            &baseline&(remote>=3)&np.logical_not(opposing))


class LowViews:
    """Recheck actual occupied 3D voxels, even when the local z datum changes."""
    def __init__(self,keys):
        from as2_agent.mapping.surface99 import Views
        self.keys=keys
        self.through=Views(len(keys))
        self.later=Views(len(keys))
        self.remote=np.zeros(len(keys),bool)
        self.seen=np.zeros(len(keys),bool)
        self.lo=keys.min(0,initial=0)
        self.shape=keys.max(0,initial=0)+1-self.lo
        self.index=np.full(self.shape[::-1],-1,np.int32)
        self.index[tuple((keys-self.lo).T[::-1])]=np.arange(len(keys))

    def observe(self,xyz,origins,ground=None,low=None):
        if not len(self.keys) or not len(xyz):
            return
        k=np.floor(xyz.astype('<f4').astype(float)*50).astype(int)-self.lo
        inside=((k>=0)&(k<self.shape)).all(1)
        ids=self.index[tuple(k[inside].T[::-1])]
        hit=np.unique(ids[ids>=0])
        self.later.reset(hit)
        if low is not None:
            seen=low[inside]&(ids>=0)
            self.seen[ids[seen]]=True
            d2=np.sum((xyz[inside]-origins[inside])**2,axis=1)
            self.remote[ids[seen&(d2>=1.)]]=True
        if ground is not None:
            xyz,origins=xyz[ground],origins[ground]
        if not len(xyz):
            return
        direction=xyz-origins
        slope=direction[:,:2]/np.minimum(direction[:,2:3],-1e-9)
        found=[]
        for i,plane in enumerate(self.index):
            z=(self.lo[2]+i+.5)*CELL
            ok=(xyz[:,2]<z)&(origins[:,2]>z)
            if not ok.any():
                continue
            xy=origins[:,:2]+slope*(z-origins[:,2:3])
            x,y=(np.floor(xy*50).astype(int)-self.lo[:2]).T
            ok&=(x>=0)&(x<plane.shape[1])&(y>=0)&(y<plane.shape[0])
            ids=plane[y[ok],x[ok]]
            found.append(ids[ids>=0])
        if found:
            passed=np.setdiff1d(np.unique(np.concatenate(found)),hit,assume_unique=True)
            self.through.add(passed,origins[0])
            self.later.add(passed,origins[0])


def review(dest,folder,scans,p,chosen,baseline):
    from as2_agent.mapping.surface99 import Views
    with np.load(dest/'evidence.npz') as f:
        lo,grid,kind,votes=[f[k] for k in ('origin_index','local_xy','kind_xy','floor_frames')]
        opposing=f['opposing_xy'] if 'opposing_xy' in f else False
    vox=np.memmap(dest/'occupied.xyz',mode='r',dtype='<f4').reshape(-1,4)
    keys=np.floor(vox[(vox[:,2]>-.06)&(vox[:,2]<.32),:3]*50).astype(int)
    xy=keys[:,:2]-lo
    inside=((xy>=0)&(xy<grid.shape)).all(1)
    ids=keys[inside][kind[tuple(xy[inside].T)]==LOW]
    rays=LowViews(ids)
    floor=Views(grid.size)
    remote=np.zeros(grid.shape,np.int32)
    below=np.zeros_like(remote)
    lowest=np.zeros(grid.shape,np.float32)
    for j,i in enumerate(chosen):
        level=baseline[j]
        if j%250==0:
            print('低回波多视角检查',j+1,'/',len(chosen),flush=True)
        raw,world=scan(folder,scans,p,i)
        t,s=p['origins'],p['stamp']
        origins=t[i]+np.clip(raw[:,3:4].astype(float)/(s[i+1]-s[i]),0,1)*(t[i+1]-t[i])
        if not np.isfinite(level):
            rays.observe(world,origins,np.zeros(len(world),bool))
            continue
        h=world[:,2]-level
        dist2=np.sum(raw[:,:3]**2,axis=1)
        far=(abs(h)<.04)&(dist2>=1.5**2)
        ground=(abs(h)<.04)&(dist2>=1.**2)
        rays.observe(world,origins,far,low_returns(world[:,2],level))
        xy=np.floor(world[:,:2].astype('<f4').astype(float)*50).astype(int)-lo
        inside=((xy>=0)&(xy<grid.shape)).all(1)
        code=xy[:,0]*grid.shape[1]+xy[:,1]
        floor.add(np.unique(code[ground&inside]),t[i])
        remote.ravel()[np.unique(code[far&inside])]+=1
        neg=inside&(h<-.06)
        below.ravel()[np.unique(code[neg])]+=1
        np.minimum.at(lowest.ravel(),code[neg],h[neg])
    spread=floor.ready().reshape(grid.shape)
    dipped=dips(kind,below,lowest,votes,spread,remote,opposing=opposing)
    # Need independent floor at the column and ray evidence for every low voxel.
    col=tuple((ids[:,:2]-lo).T)
    def passed(mask):
        ok=np.zeros_like(spread)
        ok[col[0][rays.seen],col[1][rays.seen]]=True
        no=rays.seen&(~mask|rays.remote)
        ok[col[0][no],col[1][no]]=False
        return ok&spread&(remote>=3)&(votes>=6)
    later=passed(rays.later.ready())
    conflict=passed(rays.through.ready())&~later
    candidate=grid.copy()
    candidate[dipped|later]=0
    np.savez_compressed(dest/'review.npz',origin_index=lo,cell_m=CELL,candidate_xy=candidate,
        shallow_xy=dipped,cleared_xy=later,conflict_xy=conflict,negative_frames=below,
        min_height_m=lowest,remote_frames=remote,spread_xy=spread,low_keys=ids,
        low_seen=rays.seen,low_remote=rays.remote,crossing_frames=rays.through.count,
        after_last_hit=rays.later.count)


def reference_ids(p,scans,cameras):
    if not cameras:
        return
    seq,pose,t,r,s=[p[k] for k in ('scan_seq','body_xy_yaw','origins','rotations','stamp')]
    dt=np.diff(s)
    speed=np.linalg.norm(np.diff(t-r@TL,axis=0),axis=1)/dt
    rate=Rotation.from_matrix(r[:-1].transpose(0,2,1)@r[1:]).magnitude()/dt
    usable=(speed<=.12)&(rate<=.18)
    usable[p['gap_after_index']]=False
    times=np.array([c['rx_ns'] for c in cameras],np.int64)
    if np.any(np.diff(times)<0):
        return
    rx=np.array([scans[i-1]['rx_ns'] for i in seq],np.int64)
    last=None
    for i,k in enumerate(sync99.nearest(times,rx)):
        if i>=len(usable) or not usable[i] or abs(times[k]-rx[i])>60_000_000:
            continue
        if last is not None and (np.linalg.norm(pose[i,:2]-pose[last,:2])<.2
                and abs(occ.map86.wrap(pose[i,2]-pose[last,2]))<.20):
            continue
        yield i,int(k)
        last=i


def references(dest,folder,scans,p):
    cameras,partial=sync99.rows(folder,'camera')
    frames=[]
    if not partial:
        for i,k in reference_ids(p,scans,cameras):
            row=scans[p['scan_seq'][i]-1]
            occ.reference(dest,folder,cameras[k],row,p['body_xy_yaw'][i].tolist(),frames)
    save(dest/'reference_index.json',frames)
    return frames


def sections(spec,digest,lo,layers):
    if spec.get('poses_sha256')!=digest:
        raise ValueError('截面坐标与本轮 GLIM 轨迹不匹配')
    results=[]
    for item in spec['sections']:
        x,y,deg,width,length=[float(item[k]) for k in ('x_m','y_m','yaw_deg','width_m','length_m')]
        if (not np.isfinite([x,y,deg,width,length]).all() or max(abs(x),abs(y))>60 or
                not .1<=width<=5 or not .72<=length<=5):
            raise ValueError('无效的通道截面')
        angle=np.deg2rad(deg)
        measurements=[]
        for grid in layers:
            m=corridor(grid,lo,[x,y,angle],length,width)
            m.update(fit42=False,fit38=False)
            if m['width_m']>.38:
                forward=np.array([np.cos(angle),np.sin(angle)])
                side=np.array([-forward[1],forward[0]])
                center=np.array([x,y])+side*m['offset_m']
                d=(length-.72)/2
                xy=center+np.outer(np.linspace(-d,d,int(np.ceil(d*100))+1),forward)
                poses=np.column_stack((xy,np.full(len(xy),angle)))
                m.update(fit42=m['width_m']>.42 and bool(footprint(grid,lo,poses,.42).all()),
                         fit38=bool(footprint(grid,lo,poses,.38).all()))
            measurements.append(m)
        results.append(dict(name=str(item['name']),x_m=x,y_m=y,yaw_deg=deg,width_m=width,
                            length_m=length,measurements=measurements))
    return results


def run(base,root,section_path=None):
    folder,scans,p,chosen=inputs(base)
    spec=json.loads(section_path.read_text()) if section_path else None
    if spec is not None and spec.get('poses_sha256')!=hashlib.sha256((base/'poses.npz').read_bytes()).hexdigest():
        raise ValueError('截面坐标与轨迹版本不符')
    dest=Path(tempfile.mkdtemp(dir=root,prefix='navigation_')).resolve()
    print('第五阶段离线输出',dest,flush=True)
    args=dest,folder,scans,p,chosen
    level=trace(*args)
    project(*args,level)
    review(*args,level)
    refs=references(dest,folder,scans,p)
    occupied_sha256=hashlib.sha256((dest/'occupied.xyz').read_bytes()).hexdigest()
    info=finish(dest,base,folder,p,level,refs,spec,occupied_sha256=occupied_sha256)
    print('局部地面支持',info['floor_fits'],'/',len(level),'低速定位参考',len(refs))
    for row in info['sections']:
        print(row['name'],'共同净宽 cm',round(row['measurements'][-1]['width_m']*100,1))
    print('未发布实机地图。离线对照',(dest/'index.html').as_uri())
    return 0


def finish(dest,base,folder,p,level,frames,spec,*,occupied_sha256=None):
    from as2_agent.localization import map86
    from as2_agent.inspection import semantic85 as sem
    from place47 import atomic
    digest=hashlib.sha256((base/'poses.npz').read_bytes()).hexdigest()
    with np.load(dest/'evidence.npz') as f:
        lo,raw,local,kind=[f[k] for k in ('origin_index','raw_xy','local_xy','kind_xy')]
    with np.load(dest/'review.npz') as f:
        grid=f['candidate_xy']
        conflict=f['conflict_xy']
        totals={k:int(f[k+'_xy'].sum()) for k in ('shallow','cleared','conflict')}
    rows=coarse(grid,lo,(kind&WALL)>0)
    if not len(rows):
        raise ValueError('没有可用的地图证据')
    np.savez_compressed(dest/'grid.npz',origin_index=lo,origin_center_m=(lo+.5)*CELL,
                        cell_m=CELL,grid_xy=grid,candidate_only=True)
    atomic(dest/'current.npz',rows)
    snap=sem._Snapshot(dest)
    snap.save(snap.data)
    metrics=map86.quality(rows)
    if len(frames)>=2:
        save(dest/'survey.json',dict(version=86,source='GLIM99',revision=snap.revision,frames=frames,
             candidate_only=True,calibration=parameters(),**metrics))
    sem.render(dest,dest/'zones.html')
    path=p['body_xy_yaw']
    ij=np.floor(path[:,:2]*50).astype(int)-lo
    inside=((ij>=0)&(ij<grid.shape)).all(1)
    valid=tuple(ij[inside].T)
    layers=[raw,local,grid]
    stats=[]
    for layer,filename in zip(layers,['absolute.png','local.png','grid.png']):
        mask=layer==0
        bgr=np.full((*grid.shape,3),(53,40,27),np.uint8)
        bgr[mask]=(219,232,222)
        bgr[layer==100]=(75,112,227)
        if layer is grid:
            bgr[conflict]=(65,193,245)
        if not cv2.imwrite(str(dest/filename),bgr[::-1,::-1]):
            raise OSError('二维地图预览写入失败')
        stats.append(dict(file=filename,observed_m2=round(float(mask.sum())*CELL**2,2),
            center_blocked=int((layer[valid]==100).sum()),
            center_unknown=int((layer[valid]<0).sum()+(~inside).sum()),
            fit42=int(footprint(layer,lo,path,.42).sum()),
            fit38=int(footprint(layer,lo,path,.38).sum())))
    checks=[]
    if spec is not None:
        checks=sections(spec,digest,lo,layers)
        save(dest/'sections.json',spec)
        big=np.full(snap.floor.shape,-1,np.int8)
        big[snap.floor>0]=0
        big[snap.occupied>0]=100
        for c in checks:
            c['coarse']=corridor(big,snap.lo,[c['x_m'],c['y_m'],np.deg2rad(c['yaw_deg'])],
                                  c['length_m'],c['width_m'],cell=.05,offset=0.)
    q=np.asarray(level)[np.isfinite(level)]
    info=dict(source=str(folder),geometry=str(base),poses_sha256=digest,revision=snap.revision,
              candidate_only=True,live=False,calibration_verified=False,projection='local_ground',
              break_after_seq=p['scan_seq'][p['gap_after_index']].tolist(),trajectory_frames=len(path),
              integrated_frames=len(level),floor_fits=len(q),reference_frames=len(frames),
              ground_p05_p50_p95_m=np.percentile(q,[5,50,95]).tolist() if len(q) else [],
              cell_m=CELL,low_min_m=occ.LOW_MIN_M,origin_index=lo.tolist(),shape_xy=list(grid.shape),quality=metrics,
              occupied_sha256=occupied_sha256,
              layers=stats,sections=checks,**totals)
    save(dest/'mapping.json',info)
    route=np.split(np.round(path[:,:2],3),p['gap_after_index']+1)
    content=dict(**info,route=[a.tolist() for a in route],geometry_url=(base/'index.html').as_uri())
    html=Path(__file__).with_suffix('.html').read_text()
    payload=json.dumps(content,allow_nan=False,ensure_ascii=False).replace('<',r'\u003c')
    (dest/'index.html').write_text(html.replace('__MAP__',payload))
    return info
