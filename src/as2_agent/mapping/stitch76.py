"""Reconstruct local segments and test independent historical registrations offline."""
import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"core"),str(ROOT)]
from as2_agent.mapping.atlas76 import fragments, register
from place47 import atomic, merge, render, unpack, valid
from as2_agent.diagnostics.recover74 import combine, reconstruct
from wire43 import save


def sources(root, folder, audit):
    files = {p.name:p for p in fragments(folder)}
    for run in sorted((root/"runs").glob("AS2_*")):
        if not any(f.startswith(run.name+"_") for f in files):
            continue
        report = run/"report"
        if not (report/"trace.jsonl").is_file() or not (report/"summary.json").is_file():
            continue
        try:
            site = json.loads((report/"summary.json").read_text())["site47"]
            names = [s["version"] for s in site["sessions"]]
            if len(names)<2 or not all(f in files for f in names) or len(set(names))!=len(names):
                continue
            groups,events = reconstruct(run,folder)
        except (OSError, KeyError, TypeError, ValueError, EOFError, zipfile.BadZipFile) as e:
            audit["runs"][run.name] = dict(error=type(e).__name__)
            continue
        audit["runs"][run.name] = events
        start = 0
        for parts in groups:
            selected = names[start:start+len(parts)]
            start += len(parts)
            for name in selected:
                del files[name]
            yield selected,combine(parts)
    for name,path in files.items():
        try:
            yield [name],unpack(path)
        except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
            audit["skipped"].append(name)


def stitch(root, site, out):
    if not valid(site) or (root/"maps").resolve() in out.resolve().parents:
        raise ValueError("Choose a valid site and a new output directory outside maps/")
    folder = root/"maps"/"as2_shared"/site
    base = unpack(folder/"current.npz")
    out.mkdir(parents=True,exist_ok=False)
    result = base.copy()
    digest = lambda rows: hashlib.sha256(rows.tobytes()).hexdigest()
    seen = {digest(base)}
    audit = dict(site=site,review_only=True,base_cells=len(base),base_digest=digest(base),
                 runs={},maps=[],skipped=[])
    for names,rows in sources(root,folder,audit):
        item = dict(sources=names,cells=len(rows))
        audit["maps"].append(item)
        if len(names)>1:
            name = Path(names[0]).stem+"_joined"
            atomic(out/(name+".npz"),rows)
            render(out/(name+".png"),rows)
            item["local"]=name
        sig = digest(rows)
        if sig in seen:
            item.update(reason="DUPLICATE")
            continue
        seen.add(sig)
        try:
            tf,info = register(base,rows)
        except (cv2.error,ValueError,np.linalg.LinAlgError):
            item.update(reason="INVALID_GEOMETRY")
            continue
        item.update(info)
        if tf is not None:
            item["transform"]=tf.tolist()
            result = merge(result,rows,tf)
    atomic(out/"preview.npz",result)
    render(out/"preview.png",result)
    audit.update(cells=len(result),reasons=dict(Counter(r["reason"] for r in audit["maps"])))
    save(out/"audit.json",audit)
    return audit


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-name",default="lab")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    dest=args.out or ROOT/"reports"/("stitch_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    report=stitch(ROOT,args.map_name,dest)
    print("离线复核目录",dest)
    print("底图栅格",report["base_cells"],"预览栅格",report["cells"],report["reasons"])
    print("已续接", [m["local"] for m in report["maps"] if "local" in m])
