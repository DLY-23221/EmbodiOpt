"""Optional native integration test on a synthetic room. Never contacts AS2."""
from pathlib import Path
import json
import struct
import subprocess
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'core')]
from capture99 import Recorder
from depth43 import ROT,parameters
from wire43 import save
from as2_agent.localization import map86

def header(n):
    # Serialize the actual SDK schema inside its isolated interpreter.
    code="""
from pathlib import Path
import sys,tempfile
sys.path.insert(0,str(Path('sdk').resolve()))
from camera_worker import load_sdk
with tempfile.TemporaryDirectory() as d:
    load_sdk(Path(d))
    from unitree_sdk2py.idl.builtin_interfaces.msg.dds_ import Time_
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_, PointField_
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import Header_
    n=int(sys.argv[1])
    fields=[PointField_(k,i*4,7,1) for i,k in enumerate(['x','y','z','intensity'])]
    fields += [PointField_('ring',16,4,1),PointField_('timestamp',18,8,1)]
    data=PointCloud2_(Header_(Time_(1000,0),'hesai_lidar'),1,n,fields,False,
                     26,26*n,bytes(26*n),True).serialize(use_version_2=False)
    sys.stdout.buffer.write(data[:data.index(bytes(26*n)+b'\\x01')])
"""
    return subprocess.check_output([sys.executable,'-I','-S','-c',code,str(n)],cwd=ROOT)

def room(out,n=36,imu=False):
    rng=np.random.default_rng(123)
    p=rng.uniform([-4,-2,-.4],[3,2,2],(18000,3))
    for j,lim in enumerate([-4,3,-2,2,-.4,2]):
        p[3000*j:3000*(j+1),j//2]=lim
    # Dense ground below the trajectory plus an observed open corridor ahead.
    u,v=np.meshgrid(np.arange(1.45,2.75,.035),np.arange(-.68,.68,.035))
    p=np.vstack([p,np.column_stack((u.ravel(),v.ravel(),np.full(u.size,-.4)))])
    rng.shuffle(p)
    dt=np.arange(len(p))*.1/len(p)
    payload=np.zeros(len(p),dtype=[('p','<f4',3),('intensity','<f4'),('ring','<u2'),('time','<f8')])
    payload['ring']=np.arange(len(p))%128
    prefix=bytearray(header(len(p)))
    save(out/'session.json',dict(schema=99,status='SYNTHETIC',calibration=parameters()))
    with Recorder(out,'lidar') as rec:
        for i in range(n):
            stamp=10**12+i*10**8
            struct.pack_into('<iI',prefix,4,*divmod(stamp,10**9))
            payload['time']=stamp*1e-9+dt
            x=p.copy()
            if not imu:
                x[:,0]-=.25*(i*.1+dt)
            payload['p']=x@ROT['CAD_Z90']
            rec.write(stamp+10**8,prefix+payload.tobytes()+b'\x01',stamp_ns=stamp,
                      source_ns=stamp,publisher=1,frame='hesai_lidar')
    if imu:
        with Recorder(out,'imu') as rec:
            for tick in range(999900,1000000+n*100+50,2):
                rec.write(tick*1000000,tick=tick,source_ns=tick*1000000,publisher=2,
                          accel=[0,0,9.80665],gyro=[0,0,0])
        save(out/'test-only.json',dict(verified=True,T_aligned_lidar_imu=[0,0,0,0,0,0,1],
                                     tick_to_lidar_seconds=0))

def test(out,imu=False,indoor=False):
    n=70 if imu else 36
    room(out,n,imu)
    args=['--imu-calibration',str(out/'test-only.json')] if imu else []
    if indoor:
        args.append('--indoor')
    subprocess.run(['bash','follow.sh','--lab','glim','--folder',str(out),*args],check=True,cwd=ROOT)
    result=next(out.glob('glim_*/mapping.json'))
    meta=json.loads(result.read_text())
    path=result.parent
    warmup=30 if imu else 0
    assert meta['input_frames']==n and meta['before_first_pose']==warmup,meta
    assert meta['trajectory_frames']>=n-warmup-2 and meta['quality']['clear']>0,meta
    assert meta['candidate_only'] and (path/'occupied.ot').stat().st_size>1024
    if indoor:
        review=next(path.glob('surface_*/review.json'))
        info=json.loads(review.read_text())
        assert meta['indoor'] and info['candidate_only'] and not info['live']
        assert info['processed']==meta['trajectory_frames']-1
        assert (review.parent/'structure.png').stat().st_size>0
    assert map86.digest(map86.unpack(path/'current.npz'))==meta['revision']
    with np.load(path/'aligned.npz') as data:
        x=data['body_xy_yaw'][-1,0]
        expected=0 if imu else .25*(data['stamp'][-1]-data['stamp'][0])
        assert abs(x-expected)<.07,(x,expected)
        print('Synthetic room: expected %.4f m, GLIM %.4f m'%(expected,x))
    with np.load(path/'grid.npz') as data:
        assert set(np.unique(data['grid_xy']))=={-1,0,100}
    return path

if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=ROOT/'build/glim99') as tmp:
        test(Path(tmp),'--imu' in sys.argv,'--indoor' in sys.argv)
