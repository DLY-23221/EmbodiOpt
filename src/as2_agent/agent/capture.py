"""On-demand samples from the same read-only paired capture as follow preview."""
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np

import host43
import link43


class Capture:
    """One record() tap per active turn. Only copy a pair when requested."""

    def __init__(self, interface, domain, out):
        self.args = SimpleNamespace(interface=interface, domain=domain, mode="observe",
                                    seconds=0, sdk_root=None)
        self.out = out
        self.pool = None
        self.pending = None
        self.pump = None
        self.done = False
        self.last = self.stamp = 0

    def start(self):
        iface = self.args.interface
        nic = host43.nic(iface)
        if nic.get("pci_fault"):
            raise RuntimeError(host43.pci_notice(iface))
        if nic.get("carrier") != 1 or nic.get("has_ipv4") is False:
            raise RuntimeError(f"网卡 {iface} 未接通或缺 IPv4，请检查机器狗网线及 ip -4 addr show {iface}。")
        dest = Path(tempfile.mkdtemp(prefix="sensors_", dir=self.out))
        self.done = False
        self.last = self.stamp = 0
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="as2-read")
        self.worker = self.pool.submit(host43.record, self.args, dest, self)

    def close(self):
        self.done = True
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None

    def poll(self, fds, start, end):
        request = self.pending
        if not request:
            return
        since, future = request
        if future.done():
            return
        pair = link43.latest(fds, self.last)
        if pair is None:
            return
        self.last, rx, tc, stamp, _, _ = pair
        if tc < max(start, since) or stamp <= self.stamp or not 0 <= time.monotonic()-tc <= .25:
            return
        self.stamp = stamp
        received = datetime.fromtimestamp(time.time() - (time.monotonic()-rx)).astimezone()
        future.set_result((pair, received.isoformat(timespec="milliseconds")))

    def sample(self):
        if self.pool is None:
            self.start()
        future = Future()
        self.pending = (time.monotonic(), future)
        try:
            deadline = time.monotonic() + (20 if not self.last else 4)
            while True:
                remaining = max(0.,deadline-time.monotonic())
                ready,_ = wait((future,self.worker),timeout=min(.032,remaining) if self.pump else remaining,
                               return_when=FIRST_COMPLETED)
                if ready or time.monotonic() >= deadline:
                    break
                if self.pump:
                    self.pump()
            if self.worker in ready:
                status = self.worker.result()
                raise RuntimeError(f"AS2 采集提前结束，{status.get('problem') or '没有新数据'}")
            if future not in ready:
                raise RuntimeError("等不到新的 AS2 相机和雷达配对帧，请检查设备、网卡和 DDS 域。")
            return future.result()
        finally:
            self.pending = None

    def frames(self, limit, interval, include_jpeg=False):
        first = previous = None
        for _ in range(limit):
            if previous is not None:
                time.sleep(max(0, previous + interval - time.monotonic()))
            (seq, rx, tc, stamp, jpg, raw), received = self.sample()
            im = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None or im.shape != (1080, 1920, 3):
                raise RuntimeError("AS2 图像解码失败或相机尺寸变化。")
            if first is None:
                first = tc
            previous = tc
            meta = dict(seq=seq, received_at=received, lidar_ns=stamp,
                        pair_gap_ms=round((rx-tc)*1000, 2))
            if self.pump:
                meta["pair_monotonic"]=tc
            if include_jpeg:
                meta["jpeg"]=bytes(jpg)
            yield round(tc-first, 3), im, meta, raw
