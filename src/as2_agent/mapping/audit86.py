"""Compare read-only lab snapshots on recorded, same-revision teach-turn views."""
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from scipy.spatial import cKDTree

from as2_agent.inspection import semantic85 as sem
from as2_agent.localization.map86 import HOME, ROOT, digest, landmarks, quality
from as2_agent.localization.multiview85 import MultiView, register_views, support
from place47 import CELL, atomic, features, unpack


def candidate(rows):
    copy=rows.copy()
    copy[(rows[:,3]>=3)&(rows[:,4]>=3)&(rows[:,2]>=rows[:,3]),2]=0
    if not np.array_equal(features(copy),landmarks(rows)):
        raise ValueError("结构格不一致")
    return copy


def histories(base,revision):
    paths=sorted((ROOT/"runs").glob("AS2_*mission_*/report/summary.json"),
                 key=lambda p:p.stat().st_mtime_ns,reverse=True)
    for path in paths:
        trace=path.with_name("trace.jsonl")
        if not trace.is_file():
            continue
        try:
            task=json.loads(path.read_text()).get("mission78") or {}
            if task.get("revision")!=revision or task.get("operation")!="teach-turn":
                continue
            m=MultiView(base,revision)
            with trace.open() as f:
                for line in f:
                    view=(json.loads(line).get("seek57") or {}).get("station_view85")
                    if view:
                        if abs(view["yaw"])>np.deg2rad(5):
                            m.turned=True
                        m.record(view["yaw"],np.asarray(view["cells"]))
        except json.JSONDecodeError:
            continue
        if len(m.views)>=2:
            yield path.parent.parent.name,task["station"],[v for _,v in m.views]


def compare(fixed,views,snapshot,dist):
    options=[]
    _,info=register_views(fixed,views,diagnostic_poses=options)
    info["hypotheses"]=[]
    tree=cKDTree(fixed)
    for score,tf in options:
        pos=np.r_[tf[:2]*CELL,tf[2]]
        try:
            clearance=float(dist[snapshot.index(pos)])
        except ValueError:
            clearance=0.
        info["hypotheses"].append(dict(score=round(score,4),pose=pos.tolist(),
            clearance_m=round(clearance,3),floor_supported=clearance>=sem.CLEARANCE,
            ratios=[round(float(support(tree,tf,v)[0].mean()),3) for v in views]))
    return info


def run():
    base=sem.LAB/"current.npz"
    rows=unpack(base)
    rev=digest(rows)
    snapshot=sem._Snapshot(sem.LAB,rev)
    dist=snapshot.distances()
    updated=candidate(rows)
    HOME.mkdir(mode=0o700,parents=True,exist_ok=True)
    folder=Path(tempfile.mkdtemp(dir=HOME,prefix="audit_"))
    atomic(folder/"candidate.npz",updated)
    stats=dict(revision=rev,candidate_revision=digest(updated),candidate_only=True,
               current=quality(rows),candidate=quality(updated),runs=[])
    message=[]
    for label,data in (("current",rows),("candidate",updated)):
        canvas=np.zeros((*dist.shape,3),np.uint8)
        canvas[:]=[40,33,27]
        canvas[snapshot.floor>0]=[104,79,48]
        canvas[dist>=sem.CLEARANCE]=[120,132,43]
        canvas[tuple((features(data)-snapshot.lo).T)]=[82,183,254]
        cv2.imwrite(str(folder/(label+".png")),cv2.resize(canvas[::-1,::-1],None,
                    fx=3,fy=3,interpolation=cv2.INTER_NEAREST))
    for name,station,views in histories(base,rev):
        before=compare(features(rows),views,snapshot,dist)
        after=compare(features(updated),views,snapshot,dist)
        stats["runs"].append(dict(run=name,station=station,current=before,candidate=after))
        note="未找到候选"
        if after["hypotheses"]:
            best=after["hypotheses"][0]
            note="得分最高处的地面净空 %.2f m"%best["clearance_m"]
        message.append(f"{name[-8:]} · {len(views)} 个方向 · {before['reason']} → {after['reason']} · {note}")
        if len(stats["runs"])==2:
            break
    (folder/"audit.json").write_text(json.dumps(stats,indent=2,allow_nan=False))
    names=["当前底图","保留双重证据的副本"]
    cards="".join(f'<div><h2>{title} · {stats[label]["structural"]} 个结构格</h2>'
                  f'<img src="{label}.png" alt="{title}"></div>'
                  for title,label in zip(names,("current","candidate")))
    from html import escape
    (folder/"index.html").write_text("""<!doctype html><meta charset="utf-8"><title>底图核对</title>
<style>body{font:16px/1.7 sans-serif;background:#14212d;color:#efefef;margin:4%}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:2em}
img{width:100%}a{color:#6fe4db}</style><h1>实验室底图与全局匹配</h1>
<p>橙色为匹配结构，绿色为有初步净空的地面，蓝色为其余已知地面。每格 5 cm，向上为 +X，向左为 +Y。</p>
<section>"""+cards+"</section>"+"".join("<p>"+escape(line)+"</p>" for line in message)+
        '<p>LOW_SCORE 表示匹配不足，AMBIGUOUS_POSE 表示有多个相似位置。净空仅供诊断。未修改公共底图或站位。</p><a href="audit.json">完整数据</a>')
    print("结构格",len(features(rows)),"→",len(features(updated)))
    for line in message:
        print(line)
    print("同版本多方向回放",len(message),"份。离线核对",folder/"index.html")
