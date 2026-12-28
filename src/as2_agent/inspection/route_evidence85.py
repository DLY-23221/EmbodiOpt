"""Independent proposals for route registration. None can authorize motion."""
import math
import zlib
from itertools import combinations

import cv2
import numpy as np

from as2_agent.localization.map86 import close, compose, correspondences, image_seed, relative, rot, wrap


def repeated_hint(previous,current):
    """Two different exposures agreeing in the same moving coordinate frame."""
    if (not previous or not current or previous["image"]==current["image"]
            or not 0<current["stamp"]-previous["stamp"]<=1_200_000_000):
        return None
    prior=compose(previous["pose"],relative(current["seed"],previous["seed"]))
    pose=np.asarray(current["pose"])
    if math.dist(prior[:2],pose[:2])<=.12 and abs(wrap(prior[2]-pose[2]))<=.04:
        return pose
    return None




def camera_match(fix,jpeg,stamp,seed):
    """Use a bounded set of nearby keyframes, outside the planning thread."""
    if not jpeg or not getattr(fix,"refs",None):
        return None
    frames=fix.reference[1]["frames"]
    nearby=[]
    for i,frame in enumerate(frames):
        q=frame["pose"]
        distance=math.dist(q[:2],seed[:2])
        angle=abs(wrap(q[2]-seed[2]))
        if distance<=5. and angle<=1.2:
            nearby.append((distance+2.*angle,i))
    ids=[i for _,i in sorted(nearby)[:8]]
    if not ids:
        return None
    image=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape!=(1080,1920):
        return None
    mask=np.zeros_like(image)
    mask[160:920,490:1450]=255
    keys,desc=cv2.ORB_create(nfeatures=2600).detectAndCompute(image,mask)
    if desc is None:
        return None
    # Only RGB data is available at this step. Supply an empty depth subset.
    rgb=dict(uv=np.array([pt.pt for pt in keys]),desc=desc,depth_ids=np.empty(0,int))
    matches=[]
    query=dict(rgb=rgb,xyz=np.empty((0,3)))
    for n,xyz,uv,_ in correspondences([fix.refs[i] for i in ids],query):
        pose,info=image_seed(xyz,uv)
        if pose is not None and info["inliers"]>=20:
            matches.append((info["inliers"],pose,ids[n]))
    if not matches:
        return None
    support,pose,key=max(matches,key=lambda x:x[0])
    if any(n>=.75*support and not close(pose,q) for n,q,_ in matches):
        return None
    return dict(stamp=int(stamp),image=zlib.crc32(jpeg),seed=seed.tolist(),
                keyframe=key,pose=pose.tolist(),inliers=int(support))


def corner_hint(planes,polygon,seed,radius,info):
    """Intersect measured finite segments and compare both axes at surveyed corners."""
    poly=np.asarray(polygon,float)
    if len(poly)<3:
        return None
    lines=[]
    for row in planes:
        if row.get("span_mm",0)<600 or row.get("support",0)<100:
            continue
        ends=np.asarray(row.get("ends_mm",()),float)
        if ends.shape!=(2,3) or not np.isfinite(ends).all():
            continue
        a,b=ends[:,:2]*.001
        v=b-a
        length=np.linalg.norm(v)
        if length>.55:
            lines.append((a,v/length,length))
    def axis(v):
        return math.atan2(v[1],v[0])
    def angle(x):
        return (x+math.pi/2)%math.pi-math.pi/2
    guesses=[]
    for (a,u,l1),(b,v,l2) in combinations(sorted(lines,key=lambda l:-l[2])[:8],2):
        if abs(u@v)>.35:
            continue
        t,h=np.linalg.solve(np.column_stack((u,-v)),b-a)
        if min(abs(t),abs(t-l1))>.45 or min(abs(h),abs(h-l2))>.45:
            continue
        vertex=a+t*u
        for i,target in enumerate(poly):
            x=axis(poly[i-1]-target)
            y=axis(poly[(i+1)%len(poly)]-target)
            for m,n in ((u,v),(v,u)):
                e1=angle(x-axis(m)-seed[2])
                e2=angle(y-axis(n)-seed[2])
                if max(abs(e1),abs(e2))>.12 or abs(e1-e2)>.08:
                    continue
                yaw=wrap(seed[2]+.5*(e1+e2))
                xy=target-rot(yaw)@vertex
                if math.dist(xy,seed[:2])<=radius:
                    guesses.append((i,np.r_[xy,yaw]))
    if not guesses or any(i!=guesses[0][0] or not close(q,guesses[0][1]) for i,q in guesses):
        return None
    key,pose=guesses[0]
    info.update(vertex=key,offset_m=round(math.dist(pose[:2],seed[:2]),3))
    return pose


def false_corridor(room,pose,route,occupied):
    """Detect a detour behind a long band parallel to a surveyed room wall."""
    if len(room)<3 or len(route)<2 or len(occupied)<10:
        return False
    room=np.asarray(room)
    def world(q):
        return np.asarray(q)@rot(pose[2]).T+pose[:2]
    walls=world(occupied)
    path=world(route)
    # A simplified guide can skip the entire wall span in a single segment.
    lengths=np.r_[0.,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
    samples=np.arange(0,min(lengths[-1],6.),.05)
    path=np.column_stack([np.interp(samples,lengths,q) for q in path.T])
    for a,b in zip(room,np.roll(room,-1,axis=0)):
        length=math.dist(a,b)
        if length<.7:
            continue
        tangent=(b-a)/length
        normal=np.array([tangent[1],-tangent[0]])
        gap=(pose[:2]-a)@normal
        if abs(gap)>3.6 or abs(gap)<.75:
            continue
        if gap<0:
            normal=-normal
        depth=(walls-a)@normal
        along=(walls-a)@tangent
        keep=(depth>.45)&(depth<abs(gap)-.15)&(along>=0)&(along<=length)
        if keep.sum()<10:
            continue
        # Only the observed span can occlude a passage. Isolated points,
        # the ends of the wall and the far side of the room do not count.
        offset=np.median(depth[keep])
        bins=np.unique(np.floor(along[keep&(abs(depth-offset)<.14)]/.10).astype(int))
        if len(bins)<6:
            continue
        u=(path-a)@tangent
        d=(path-a)@normal
        for run in np.split(bins,np.flatnonzero(np.diff(bins)>2)+1):
            if len(run)<6:
                continue
            behind=(d>0)&(d<offset-.18)&(u>=.10*run[0])&(u<=.10*(run[-1]+1))
            if behind.any():
                return True
    return False
