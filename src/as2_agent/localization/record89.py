"""Sparse paired camera + native PointCloud2 archive, private and survey-only."""
import math
import shutil
import numpy as np
from as2_agent.navigation.grid50 import wrap


def save(folder,seq,jpeg,cloud,meta):
    folder.mkdir(mode=0o700,exist_ok=True)
    if shutil.disk_usage(folder).free<3*1024**3:
        raise OSError("剩余磁盘不足 3 GiB")
    dest=folder/f"{seq:09d}.npz"
    tmp=dest.with_suffix(".part")
    with tmp.open("xb") as out:
        np.savez(out,jpeg=np.frombuffer(jpeg,np.uint8),cdr=np.frombuffer(cloud,np.uint8),**meta)
    tmp.replace(dest)


class Archive:
    def __init__(self):
        self.future=None
        self.last=None
        self.disabled=False

    def flush(self):
        if self.future is not None:
            try:
                self.future.result()
            except OSError as error:
                self.disabled=True
                print("行走配对存档暂停，继续采集静止关键帧。",error,flush=True)
            self.future=None

    def offer(self,survey,r,jpeg,cloud):
        if self.future is not None and not self.future.done():
            return
        self.flush()
        info=r["survey86"]
        if (self.disabled or not survey.independent or not jpeg or cloud is None
                or info.get("frame")!="SURVEY" or info.get("pose") is None
                or not r.get("path",{}).get("registered") or not 0<=r["gap_ms"]<=50
                or len(r["survey_boxes"])!=r["detector_count"]):
            return
        t=r["t_s"]
        p=info["pose"]
        if self.last is not None and self.last[0]==survey.active:
            _,stamp,q=self.last
            if t-stamp<.5 or (math.dist(p[:2],q[:2])<.45 and abs(wrap(p[2]-q[2]))<.32):
                return
        self.last=survey.active,t,p
        meta=dict(seq=r["seq"],stamp_ns=r["stamp_ns"],gap_ms=r["gap_ms"],
                  rx_s=r["survey_rx"],pose=p,excluded=np.asarray(r["survey_boxes"],np.int32).reshape(-1,4))
        self.future=survey.pool.submit(save,survey.active/"motion89",r["seq"],bytes(jpeg),bytes(cloud),meta)
        info["archive_queued"]=True
