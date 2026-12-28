"""Room illumination from a low-resolution brightness grid. No lamp detection."""
import cv2
import numpy as np


def brightness(image,reference=None,*,features=False):
    """Use the centre 8x5 cells of a 12x7 field, excluding the outer doorway."""
    grey=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    grid=cv2.resize(grey,(12,7),interpolation=cv2.INTER_AREA)[1:6,2:10]
    sample=dict(tiles=grid.tolist(),median=float(np.median(grid)))
    if features or (reference and "door_edges" in reference):
        small=cv2.resize(grey,(384,224),interpolation=cv2.INTER_AREA)
        lines=cv2.Canny(small,40,90)
        sample["edges"]=cv2.resize(lines,(12,7),interpolation=cv2.INTER_AREA)[1:6,2:10].tolist()
    if reference and reference.get("cells"):
        sample["scene_median"]=sample["median"]
        sample["median"]=float(np.median(grid[_region(reference)]))
    return sample


def _region(reference):
    area=np.ones((5,8),bool)
    if "cells" in reference:
        area[:]=False
        for y,x in reference["cells"]:
            if not (0<=y<5 and 0<=x<8):
                raise ValueError("会议室亮度取样区越界")
            area[y,x]=True
        if area.sum()<6:
            raise ValueError("会议室亮度取样区不足")
    return area


def _tiles(sample):
    grid=np.asarray(sample["tiles"],dtype=float)
    if grid.shape!=(5,8) or not np.all((0<=grid)&(grid<=255)):
        raise ValueError("会议室亮度数据无效")
    return grid


def ambient_reference(off,on,closed=None,closed_on=None):
    """Reject pairs that auto-exposure or daylight makes indistinguishable."""
    dark,lit=_tiles(off),_tiles(on)
    ref=dict(mode="ambient",off=dark.tolist(),on=lit.tolist())
    valid=(lit-dark>=24)&(lit<248)&(dark>7)
    if valid.mean()<.60:
        # A doorway can be much smaller than the field of view. Only trust
        # a connected, central area with a strong response to the switch.
        n,labels=cv2.connectedComponents((valid&(lit-dark>=48)).astype(np.uint8),connectivity=4)
        areas=[labels==i for i in range(1,n) if (labels[1:4,3:5]==i).any()]
        if len(areas)!=1 or areas[0].sum()<6 or min(areas[0].any(axis=k).sum() for k in (0,1))<2:
            raise ValueError("室内开关灯亮度差异不足，请保持同一视角并避开窗户")
        ref["cells"]=np.argwhere(areas[0]).tolist()
    if closed is not None:
        pane=_tiles(closed)
        use=_region(ref)&valid
        if any(np.median(abs(pane-base)[use])<24 for base in (dark,lit)):
            raise ValueError("关门反光与开门参照区分不足，请重新取景")
        ref["closed"]=pane.tolist()
    if closed_on is not None:
        if closed is None:
            raise ValueError("关门开灯标定需要同机位的关门关灯参照")
        bright=_tiles(closed_on)
        area=_region(ref)
        if np.mean(((bright-pane>=24)&(bright<248)&(pane>7))[area])<.60:
            raise ValueError("关门时开关灯亮度差异不足")
        # Compare structural detail at both exposures. No readable image is stored.
        edges=[_tiles(dict(tiles=s["edges"])) for s in (off,on,closed,closed_on)]
        separation=min(np.mean(abs(a-b)[area]) for a in edges[:2] for b in edges[2:])
        if separation<12:
            raise ValueError("门内外边缘结构区分不足，无法标定磨砂玻璃门")
        ref.update(closed_on=bright.tolist(),door_edges=[e.tolist() for e in edges])
    return ref


def lighting_view(sample,reference):
    """Select the appropriate calibrated exposure pattern, independent of door state."""
    if not sample or "edges" not in sample:
        return "UNKNOWN"
    grid=_tiles(dict(tiles=sample["edges"]))
    area=_region(reference)
    diffs=[abs(grid-_tiles(dict(tiles=e))) for e in reference["door_edges"]]
    if not area.all() and min(d[~area].mean() for d in diffs)>10:
        return "UNKNOWN"
    opened=min(d[area].mean() for d in diffs[:2])
    closed=min(d[area].mean() for d in diffs[2:])
    if min(opened,closed)>12 or abs(opened-closed)<6:
        return "UNKNOWN"
    return "REFLECTION" if closed<opened else "INTERIOR"


def reflected_view(sample,reference):
    """A matching closed-door pattern vetoes visibility, never grants entry."""
    if not reference or "closed" not in reference:
        return False
    if "door_edges" in reference:
        return lighting_view(sample,reference)=="REFLECTION"
    grid=_tiles(sample)
    pane=_tiles(dict(tiles=reference["closed"]))
    diff=abs(grid-pane)
    return bool(np.mean(diff[_region(reference)]<=16)>=.75 and np.median(diff)<=18)


def reference_sample(path):
    """One full image or the MEETING-C burst in a local originals directory."""
    files=sorted(p for p in path.glob("MEETING-C_*") if p.suffix in (".jpg",".png")) if path.is_dir() else [path]
    if len(files) not in (1,3):
        raise ValueError("请指定一张原图或含三帧 MEETING-C 原图的目录")
    samples=[]
    for f in files:
        image=cv2.imread(str(f))
        if image is None or image.shape!=(1080,1920,3):
            raise ValueError("亮度标定需要同一视角的 1920×1080 原图")
        samples.append(brightness(image,features=True))
    return {key:np.median([s[key] for s in samples],axis=0).tolist() for key in ("tiles","edges")}


def estimate(sample,reference=None,*,through_glass=False):
    grid=_tiles(sample)
    usable=(grid>7)&(grid<248)
    area=_region(reference) if reference else np.ones_like(usable)
    if usable[area].mean()<.75:
        return "UNKNOWN"
    if reference and "door_edges" in reference:
        if lighting_view(sample,reference)!=("REFLECTION" if through_glass else "INTERIOR"):
            return "UNKNOWN"
    elif through_glass or reflected_view(sample,reference):
        return "UNKNOWN"
    if reference is not None:
        names=("closed","closed_on") if through_glass else ("off","on")
        off,on=(_tiles(dict(tiles=reference[k])) for k in names)
        use=area&usable&(on-off>=24)&(off>7)&(on<248)
        if use[area].mean()<.60:
            return "UNKNOWN"
        if not area.all() and np.median(np.minimum(abs(grid-off),abs(grid-on))[~area])>32:
            return "UNKNOWN"  # background no longer resembles the calibration view
        # Each informative cell votes only near a known exposure.
        for baseline,state in ((on,"ON"),(off,"OFF")):
            if np.mean((abs(grid-baseline)<=.30*(on-off))[use])>=.75:
                return state
        return "UNKNOWN"
    # Uncalibrated brightness is an estimate, never evidence of switch position.
    if np.median(grid)>=140 and np.mean(grid>=110)>=.75:
        return "ON"
    if np.median(grid)<=65 and np.mean(grid<=90)>=.75:
        return "OFF"
    return "UNKNOWN"
