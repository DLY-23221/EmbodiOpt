"""Replay legacy survey splits on an isolated copy, never bridge a real feedback gap."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from as2_agent.localization import map86 as m
from as2_agent.mapping.survey87 import source_files


def replay(source,trace,tmp):
    from as2_agent.mapping.submaps88 import Track
    trace=Path(trace)
    parts=sorted(source.glob("part_*/session.json"))
    states=trace.with_name("sport_state.jsonl")
    if not parts or not states.exists():
        return None
    for path in parts:
        meta=json.loads(path.read_text())
        if (meta.get("calibration")!=m.parameters() or meta.get("parent")!=source.name
                or (meta.get("discontinuity") or {}).get("reason")!="VELOCITY_CONFLICT"):
            return None
    base=Path(tmp)/source.name
    survey=m.Survey(base,None)
    survey.independent=True
    track=Track()
    offsets={}
    links=[]
    with states.open() as stream:
        history=[json.loads(line) for line in stream]
    k=0
    with trace.open() as stream:
        for line in stream:
            row=json.loads(line)
            old=row.get("survey86") or {}
            path=row.get("path",{})
            t=path.get("state_t") or row.get("survey_rx")
            if not old or t is None:
                return None
            start=k
            while k<len(history) and history[k]["t"]<=t:
                k+=1
            phase=survey.feed(row,SimpleNamespace(diag=path,twist=[0,0,0]),None,history[start:k])
            if phase=="ODOM_BREAK":
                return None
            if phase in ("WAIT_STATE","WAIT_SCAN"):
                if old.get("phase")!=phase:
                    return None
                continue
            pose=survey.current
            if pose is None or not path.get("registered") or not row.get("map17"):
                return None
            if old.get("phase")=="NEW_SUBMAP":
                if not (survey.link or {}).get("full_span"):
                    return None
                links.append(dict(seq=row["seq"],link=survey.link))
            else:
                part=old.get("part")
                if part!=len(links) or old.get("frame")!="SURVEY":
                    return None
                offset=offsets.setdefault(part,pose.copy())
                if not np.allclose(m.compose(offset,old["pose"]),pose,rtol=0,atol=1e-7):
                    return None
            old.update(pose=pose.tolist(),part=0)
            track.add(row)
    if len(links)!=len(parts) or len(offsets)!=len(parts)+1:
        return None
    (base/"motion89").mkdir()
    count=0
    for part,tf in sorted(offsets.items()):
        folder=source/(f"part_{part:03d}" if part else ".")
        if any(folder.glob("sample_*.npz")):
            for f in source_files(folder):
                with np.load(f,allow_pickle=False) as data:
                    values=dict(data)
                for j in range(5):
                    name=f"pose{j}"
                    values[name]=m.compose(tf,values[name])
                np.savez(base/f"sample_{count:04d}.npz",**values)
                count+=1
        for f in (folder/"motion89").glob("*.npz"):
            with np.load(f,allow_pickle=False) as data:
                values=dict(data)
            values["pose"]=m.compose(tf,values["pose"])
            target=base/"motion89"/f.name
            if target.exists():
                return None
            np.savez(target,**values)
    return base,track,dict(source=source.name,recovered=links,keyframes=count,
        observations=len(track.path),original_parts={str(i):p.tolist() for i,p in offsets.items()})
