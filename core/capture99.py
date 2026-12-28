"""One read-only recorder per stream. Run under CPython -I -S with the pinned SDK."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import time
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'core'), str(ROOT/'sdk')]
from wire43 import cdr_header, emit, save
from rx43 import PC_NAME
from joint_rx29 import TOPIC

SUFFIX = {'camera': '.jpg', 'lidar': '.cdr'}


class Recorder:
    """Publish an index entry only after committing the complete payload."""
    def __init__(self, out, name):
        self.out, self.name = out, name
        self.n = self.errors = self.lost = 0
        self.last = self.publish = 0

    def __enter__(self):
        (self.out/self.name).mkdir()
        self.log = (self.out/(self.name+'.jsonl')).open('x', buffering=1)
        self.progress()
        return self

    def progress(self):
        self.publish = time.monotonic_ns()
        save(self.out/(self.name+'.json'), dict(count=self.n, errors=self.errors,
             dds_lost=self.lost, last_rx_ns=self.last, updated_ns=self.publish))

    def write(self, rx_ns, data=None, **meta):
        seq = self.n+1
        if data is not None:
            path = self.out/self.name/(f'{seq:09d}'+SUFFIX[self.name])
            tmp = path.with_suffix('.part')
            tmp.write_bytes(data)
            tmp.replace(path)
            meta['bytes'] = len(data)
        emit(self.log, seq=seq, rx_ns=rx_ns, **meta)
        self.n, self.last = seq, rx_ns
        # Preview must see the real age of the most recent image and scan.
        if self.name!='imu' or rx_ns-self.publish >= 200_000_000:
            self.progress()

    def __exit__(self, *exc):
        self.log.close()
        self.progress()


def imu_packet(state):
    imu = state.imu_state
    return dict(tick=int(state.tick), gyro=list(imu.gyroscope), accel=list(imu.accelerometer),
                quat=list(imu.quaternion), rpy=list(imu.rpy), q=[m.q for m in state.motor_state[:12]])


def dds_cycles(a):
    """Finish the IMU tail after the last scan. Never keep an orphaned worker."""
    deadline = None
    while os.getppid()==a.owner:
        if deadline is None and (a.out/'STOP').exists():
            if a.role!='imu':
                return
            deadline = time.monotonic()+.2
        if deadline is not None and time.monotonic()>=deadline:
            return
        yield


def receive_dds(a, rec):
    from cyclonedds._clayer import ddspy_take
    from cyclonedds.core import Listener
    from cyclonedds.domain import DomainParticipant
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    os.environ['CYCLONEDDS_URI'] = (
        f'<CycloneDDS><Domain id="{a.domain}"><General><Interfaces>'
        f'<NetworkInterface name="{a.interface}"/></Interfaces></General>'
        '<Internal><SocketReceiveBufferSize min="default" max="10MB"/></Internal></Domain></CycloneDDS>')
    dp = DomainParticipant(a.domain)
    lidar = a.role == 'lidar'
    topic = Topic(dp, PC_NAME, PointCloud2_) if lidar else Topic(dp, TOPIC, LowState_)
    qos = Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(16 if lidar else 512),
              Policy.Durability.Volatile)

    def lost(reader, status):
        rec.lost = int(status.total_count)

    listener = Listener(on_sample_lost=lost)
    reader = DataReader(dp, topic, qos=qos, listener=listener)
    for _ in dds_cycles(a):
        batch = ddspy_take(reader._ref, 4 if lidar else 128)
        rx = time.monotonic_ns()
        if isinstance(batch, int):
            raise RuntimeError(f'{a.role} DDS error {batch}')
        if not batch:
            time.sleep(.001)
        for raw, info in batch:
            if not info.valid_data:
                rec.errors += 1
                continue
            meta = dict(source_ns=int(info.source_timestamp),publisher=int(info.publication_handle))
            if lidar:
                ns, frame = cdr_header(raw)
                rec.write(rx,raw,stamp_ns=ns,frame=frame,**meta)
            else:
                rec.write(rx,**meta,**imu_packet(LowState_.deserialize(raw)))


# Successful captures in the three December surveys took <=64 ms. Limit
# consecutive waits and avoid polling the same JPEG twice at ~31 requests/s.
CAMERA_TIMEOUT_S = .12
CAMERA_PERIOD_S = 1/16


def camera_loop(client, rec, stopped, interface=None):
    from host43 import counters, diff
    from rx43 import own_drops

    client.SetTimeout(CAMERA_TIMEOUT_S)
    last = None
    attempt = failures = 0
    baseline = counters(interface) if interface else {}
    with (rec.out/'camera_requests.jsonl').open('x', buffering=1) as requests:
        while not stopped():
            attempt += 1
            start = time.monotonic_ns()
            code = error = None
            data = b''
            try:
                code, buf = client.GetImageSample()
                rx = time.monotonic_ns()
                code = int(code)
                if code == 0 and buf is not None:
                    data = bytes(buf)
                if code:
                    status = {3104:'TIMEOUT',3102:'SEND_FAILED'}.get(code,'RPC_ERROR')
                elif not data.startswith(b'\xff\xd8') or not data.endswith(b'\xff\xd9'):
                    status = 'BAD_JPEG'
                else:
                    digest = hashlib.blake2s(data,digest_size=16).digest()
                    status = 'REPEATED' if digest == last else 'NEW'
                    last = digest
            except (OSError,RuntimeError) as exc:
                rx = time.monotonic_ns()
                error = type(exc).__name__
                status = 'TIMEOUT' if isinstance(exc,TimeoutError) else 'RPC_EXCEPTION'
            event = dict(seq=attempt,request_ns=start,rx_ns=rx,code=code,status=status,
                         elapsed_ms=round((rx-start)*1e-6,3),timeout_ms=CAMERA_TIMEOUT_S*1000)
            if status in ('NEW','REPEATED'):
                failures = 0
                if status=='NEW':
                    rec.write(rx,data,request_ns=start,attempt=attempt)
                    event['frame'] = rec.n
            else:
                failures += 1
                rec.errors += 1
                event.update(error=error,consecutive=failures,bytes=len(data))
                if failures in (1,3,10):
                    print('相机请求异常',status,code,event['elapsed_ms'],'ms',flush=True)
                rec.progress()
            if interface and (failures or attempt%16==0):
                # Host-wide IP counters are contextual, not proof of a camera packet loss.
                event['network_delta'] = diff(baseline,counters(interface))
                event['socket_drops'] = own_drops()
            emit(requests,**event)
            # One outstanding RPC at most. Retry on the next period, back off
            # if the service stays down. No delay is added to a single timeout.
            period = CAMERA_PERIOD_S if failures<3 else .2
            time.sleep(max(0.,period-(time.monotonic_ns()-start)*1e-9))


def camera(a, rec, rt, init, client_type):
    from unitree_sdk2py.core import channel
    channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace(
        '/tmp/cdds.LOG', escape(str(rt/'dds.log')))
    init(a.domain,a.interface)
    client = client_type()
    client.Init()
    camera_loop(client,rec,lambda: os.getppid()!=a.owner or (a.out/'STOP').exists(),a.interface)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('role',choices=('lidar','camera','imu','check'))
    p.add_argument('--out',type=Path)
    p.add_argument('--interface',default='enp129s0')
    p.add_argument('--domain',type=int,default=0)
    a = p.parse_args()
    a.owner = os.getppid()
    if not re.fullmatch(r'[A-Za-z0-9_.:-]{1,15}',a.interface) or not 0<=a.domain<=232:
        raise ValueError('网卡名或 DDS 域无效')
    import camera_worker
    with tempfile.TemporaryDirectory() as tmp:
        rt = Path(tmp)
        init, cl = camera_worker.load_sdk(rt)
        if a.role=='check':
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
            from rx43 import test_valid
            test_valid()
            msg = unitree_hg_msg_dds__LowState_()
            msg.tick = 123
            state = imu_packet(type(msg).deserialize(msg.serialize()))
            assert state['tick']==123 and len(state['gyro'])==len(state['accel'])==3
            json.dumps(state,allow_nan=False)
            camera_worker.diagnostic(cl,ROOT/'tests/fixtures/sdk.jpg')
            return
        socket.if_nametoindex(a.interface)
        with Recorder(a.out,a.role) as rec:
            if a.role=='camera':
                camera(a,rec,rt,init,cl)
            else:
                receive_dds(a,rec)

if __name__=='__main__':
    main()
