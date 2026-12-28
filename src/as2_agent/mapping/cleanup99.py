"""Manual false-positive review. Only exports independent offline navigation candidates."""
import base64
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from as2_agent.mapping import navigation99 as nav
from as2_agent.mapping import passage99 as passage
from wire43 import save


def identity(grid,lo,kinds,revision):
    h=hashlib.sha256()
    for a in (np.asarray(grid.shape,dtype='<i8'),np.asarray(lo,dtype='<i8'),grid,kinds):
        h.update(a.tobytes())
    return dict(schema='AS2_GRID_EDIT_1',revision=revision,sha256=h.hexdigest(),
                cell_m=nav.CELL,shape_xy=list(grid.shape),origin_index=lo.tolist())


def apply(grid,kinds,base,edits):
    if not isinstance(edits,dict) or any(edits.get(k)!=v for k,v in base.items()):
        raise ValueError('标注版本或细栅格不匹配，请使用同一张图导出的文件')
    if (edits.get('confirmed_clear') is not True or type(edits.get('include_structure')) is not bool
            or type(edits.get('include_drop')) is not bool):
        raise ValueError('请先核实所选区域的地面与障碍，再导出标注')
    cells=edits.get('cells')
    if (not isinstance(cells,list) or not 0<len(cells)<=grid.size or
            any(type(i) is not int or not 0<=i<grid.size for i in cells) or len(set(cells))!=len(cells)):
        raise ValueError('空标注、重复或越界栅格')
    tags=kinds.ravel()[cells]
    if (np.any(grid.ravel()[cells]!=100) or np.any((tags==0)|(tags>7))
            or (not edits['include_structure'] and np.any(tags&nav.WALL))
            or (not edits['include_drop'] and np.any(tags&nav.DROP))):
        raise ValueError('标注包含非占用格或超出本次确认范围的障碍')
    new=grid.copy()
    clean=kinds.copy()
    new.flat[cells]=0
    clean.flat[cells]=0
    return new,clean


def original(folder,lo,revision):
    from as2_agent.localization import map86
    with np.load(folder/'before.npz',allow_pickle=False) as f:
        if not np.array_equal(f['origin_index'],lo):
            raise ValueError('原图坐标不匹配')
        grid,kinds=f['grid_xy'],f['kind_xy']
    if (grid.shape!=kinds.shape or grid.ndim!=2 or
            map86.digest(nav.coarse(grid,lo,(kinds&nav.WALL)>0))!=revision):
        raise ValueError('修改前的原图与版本不符')
    return grid,kinds


def reviewed(folder,lo,revision):
    grid,kinds=original(folder,lo,revision)
    return apply(grid,kinds,identity(grid,lo,kinds,revision),json.loads((folder/'edits.json').read_text()))


def combine_reviews(grid,kinds,lo,base,previous,revision,change):
    """Validate a field edit against the current grid before composing with its parent."""
    current,tags=apply(grid,kinds,base,previous)
    apply(current,tags,identity(current,lo,tags,revision),change)
    merged=dict(previous,cells=sorted(previous['cells']+change['cells']),
                include_structure=previous['include_structure'] or change['include_structure'],
                include_drop=previous['include_drop'] or change['include_drop'])
    return merged


def editor(dest,grid,lo,kinds,revision,cuts,previous=None,*,field=None):
    # Zero is unknown, 8 is floor. Bits 1/2/4 distinguish low, high and negative returns.
    labels=np.where(grid==0,8,np.where(grid==100,kinds,0)).astype('u1')
    data=dict(base=identity(grid,lo,kinds,revision),sections=cuts,previous=previous,field=field,
              labels=base64.b64encode(labels.tobytes()).decode('ascii'))
    page=Path(__file__).with_suffix('.html').read_text()
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    script=Path(__file__).with_name('field_review99.js').read_text() if field else ''
    dest.write_text(page.replace('/* FIELD_REVIEW */',script).replace('__CLEAN_DATA__',payload))


def export(root,source,meta,grid,lo,kinds,cuts,edits,door,*,parent=None):
    from place47 import atomic
    from as2_agent.localization import map86
    from as2_agent.inspection import semantic85 as sem
    new,clean=apply(grid,kinds,identity(grid,lo,kinds,meta['revision']),edits)
    rows=nav.coarse(new,lo,(clean&nav.WALL)>0)
    dest=Path(tempfile.mkdtemp(dir=root,prefix='cleaned_'))
    atomic(dest/'current.npz',rows)
    snap=sem._Snapshot(dest)
    old=sem._Snapshot(source)
    snap.save(dict(old.data,revision=snap.revision))
    sem.render(dest,dest/'zones.html')
    np.savez_compressed(dest/'before.npz',grid_xy=grid,kind_xy=kinds,origin_index=lo)
    np.savez_compressed(dest/'grid.npz',grid_xy=new,origin_index=lo,cell_m=nav.CELL,
                        origin_center_m=(lo+.5)*nav.CELL,candidate_only=True)
    save(dest/'edits.json',edits)
    save(dest/'sections.json',dict(poses_sha256=meta['poses_sha256'],sections=cuts))
    tags=kinds.ravel()[edits['cells']]
    correction=dict(parent=str(parent or source),parent_revision=meta['revision'],changed=len(tags),
                    area_m2=round(len(tags)*nav.CELL**2,4),only_low=int(np.sum(tags==nav.LOW)),
                    structure=int(np.sum((tags&nav.WALL)>0)),drop=int(np.sum((tags&nav.DROP)>0)))
    info=dict(revision=snap.revision,candidate_only=True,live=False,manual99=correction,
              quality=map86.quality(rows),projection='local_ground',poses_sha256=meta['poses_sha256'],
              cell_m=nav.CELL,low_min_m=meta.get('low_min_m',.06),
              origin_index=lo.tolist(),shape_xy=list(grid.shape))
    save(dest/'mapping.json',info)
    report=dict(info,folder=str(dest),measured=False,localization=None,low_trial=None,sections=[])
    for cut in cuts:
        row=passage.check_section(new,lo,cut,door)
        row['ends']=passage.end_hits(new,lo,clean,cut)
        row['before']=passage.check_section(grid,lo,cut,door)['straight']
        report['sections'].append(row)
        print(cut['name'],'全程直行净宽 cm',round(100*row['before']['width_m'],2),'→',
              round(100*row['straight']['width_m'],2),'42 / 38 cm 候选',
              *[row[k]['family'] if row[k] else '—' for k in ('normal','narrow')])
    save(dest/'verification.json',report)
    passage.render(dest,report,new,lo)
    editor(dest/'edit.html',grid,lo,kinds,meta['revision'],cuts,edits)
    print('人工复核清除',len(tags),'个占用格，原始点云和实机地图保持原样。')
    return dest


def run(a,root):
    folder=a.folder.resolve()
    if a.seq is not None and not a.run:
        raise ValueError('--seq 需与 --run 同时使用')
    meta,g,lo,k,cuts=passage.inputs(folder)
    if a.run:
        from as2_agent.mapping.field_review99 import overlay
        field=overlay(folder,a.run.resolve(),a.seq,meta['revision'],g,lo,k)
        dest=Path(tempfile.mkdtemp(dir=root,prefix='field_'))
        editor(dest/'index.html',g,lo,k,meta['revision'],cuts,field=field)
        print('现场核对页',dest/'index.html')
        print('定位帧',field['seq'],'底图退路范围内占用格',len(field['rear']))
        return 0
    previous=None
    parent=None
    edits=json.loads(a.edits.read_text()) if a.edits else None
    if 'manual99' in meta:
        previous=json.loads((folder/'edits.json').read_text())
        parent=meta['manual99']['parent']
        revision=meta['manual99']['parent_revision']
        g,k=original(folder,lo,revision)
        if a.edits and isinstance(edits,dict) and edits.get('revision')==meta['revision']:
            edits=combine_reviews(g,k,lo,identity(g,lo,k,revision),previous,meta['revision'],edits)
            print('保留原标注',len(previous['cells']),'格，此次新增',len(edits['cells'])-len(previous['cells']),'格。')
        meta=dict(meta,revision=revision)
    if a.edits:
        dest=export(root,folder,meta,g,lo,k,cuts,edits,a.door,parent=parent)
        print('人工修订后的候选图',(dest/'index.html').as_uri())
        print('继续编辑',(dest/'edit.html').as_uri())
    else:
        dest=Path(tempfile.mkdtemp(dir=root,prefix='editor_'))
        editor(dest/'index.html',g,lo,k,meta['revision'],cuts,previous)
        print('本机地图编辑页',(dest/'index.html').as_uri())
    return 0
