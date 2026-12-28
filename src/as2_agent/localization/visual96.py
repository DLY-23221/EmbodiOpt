"""Local SuperPoint + LightGlue. Image matches propose correspondences, not poses."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from as2_agent.localization import map86 as m

MODEL = Path(__file__).resolve().parents[3] / "weights" / "lightglue_superpoint"
DIGESTS = {
    "config.json": "adea6db482a567b4f01c342b5771f18a0cdcdef047a44974f22e3bf490714471",
    "model.safetensors": "320864fabf972cd00ce314e889cf89039e44c238e08d74d2b42d9cf2e80fc867",
}


@lru_cache(maxsize=1)
def model():
    for name, expected in DIGESTS.items():
        if not (MODEL / name).is_file():
            return None
        if hashlib.sha256((MODEL / name).read_bytes()).hexdigest() != expected:
            raise ValueError("LightGlue 权重或配置校验失败")
    try:
        import torch
        from transformers import LightGlueForKeypointMatching
    except ImportError:
        return None
    preview = os.environ.get("AS2_TRACK_CPU")=="1"
    torch.set_num_threads(2 if preview else 4)
    device = "cuda" if not preview and torch.cuda.is_available() else "cpu"
    net = LightGlueForKeypointMatching.from_pretrained(
        str(MODEL), local_files_only=True, use_safetensors=True, trust_remote_code=False)
    net.keypoint_detector.config.max_keypoints = 600
    return torch, net.eval().to(device), device


def image(frame):
    gray = cv2.cvtColor(frame["image"], cv2.COLOR_BGR2GRAY)
    if gray.shape != (1080,1920):
        raise ValueError("视觉定位相机尺寸不匹配")
    # Match only the calibrated central region, excluding the robot's own casing.
    gray = gray[165:915,490:1450].copy()
    for x,y,u,v in frame.get("excluded", ()):
        cv2.rectangle(gray, (int(x)-522,int(y)-197), (int(u)-458,int(v)-133), 0, -1)
    return cv2.resize(gray, (640,496), interpolation=cv2.INTER_AREA)


def depth(frame, uv):
    """Return local medians for hypotheses only. Never modify the depth/obstacle map."""
    _,base,pix,_ = m.project_pair(frame["points"])
    if not len(uv) or len(base)<3:
        return np.empty(0,int), np.empty((0,3))
    d,ids = cKDTree(pix).query(uv, k=8, distance_upper_bound=7.)
    rows = np.flatnonzero(d[:,2]<6)
    if not len(rows):
        return rows, np.empty((0,3))
    valid = np.isfinite(d[rows])
    pts = base[np.where(valid,ids[rows],0)]
    mid = np.nanmedian(np.where(valid[:,:,None],pts,np.nan),axis=1)
    good = (np.linalg.norm(pts-mid[:,None],axis=2)<.08) & valid
    take = good.sum(axis=1)>=3
    px = uv[rows]
    for x,y,u,v in frame.get("excluded", ()):
        take &= ~((px[:,0]>=x-32)&(px[:,0]<=u+32)&(px[:,1]>=y-32)&(px[:,1]<=v+32))
    return rows[take], mid[take]


def correspondences(ref, query, info):
    engine = model()
    if engine is None:
        info["reason"] = "MODEL_UNAVAILABLE"
        return None
    torch,net,device = engine
    info.update(model="SuperPoint+LightGlue",device=device)
    pixels = np.stack([image(ref),image(query)])
    with torch.inference_mode():
        tensor = torch.from_numpy(pixels).to(device=device,dtype=torch.float32)/255
        out = net(tensor[None,:,None].repeat(1,1,3,1,1))
        matches = out.matches[0,0].cpu().numpy()
        scores = out.matching_scores[0,0].cpu().numpy()
        uv = out.keypoints[0].cpu().numpy()*[960,750]+[490,165]
    ok = (matches>=0)&(scores>.10)
    info["matches"] = int(ok.sum())
    a,x = depth(ref,uv[0,ok])
    b,y = depth(query,uv[1,matches[ok]])
    _,i,j = np.intersect1d(a,b,return_indices=True)
    info["depth_pairs"] = len(i)
    return x[i],y[j]
