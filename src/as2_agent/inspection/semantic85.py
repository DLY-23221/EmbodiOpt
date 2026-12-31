"""Offline lab annotations and global subgoals in metres and radians.

The map is read once per operation. Pass the loaded revision to plan or teach
when carrying coordinates across operations. Live footprint checks remain local.
"""

import argparse
from copy import copy
from dataclasses import dataclass
import base64
import hashlib
import heapq
import json
import math
import os
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from as2_agent import ROOT
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "core"))
from as2_agent.navigation.grid50 import B
from place47 import CELL, unpack
from as2_agent.inspection.assets85 import EXT_POINTS, EXPECTED

LAB = ROOT / "maps" / "as2_shared" / "lab"
ZONES = {"CART": f"并排小车 {EXPECTED['CART']} 辆", "ROBOT": f"机器人 {EXPECTED['ROBOT']} 台",
         **{z: f"灭火器 {z[-1]} {EXPECTED[z]} 具" for z in EXT_POINTS}, "MEETING": "会议室人员与照明"}
STATIONS = tuple(f"{zone}-{view}" for zone in ZONES
                 for view in "CLR")
# Allow for the half diagonal of both the occupied and the traversed cell.
CLEARANCE = B + math.sqrt(2) * CELL
# Centre-to-cell preference on open floor, never a minimum doorway width.
PREFERRED = .70


def clearance_cost(distance):
    # Additional cost near corners where the nose and tail still need to
    # swing. The 42 cm sweep and verified door links determine feasibility.
    return (18. * np.maximum(0., PREFERRED-distance)**2
            + 90. * np.maximum(0., .48-distance)**2)


def _blank(revision):
    return dict(site="lab", revision=revision, schema=85, units="m,rad", updated_at=None,
                zones={key: dict(polygon=[],access="door",door=[]) if key=="MEETING"
                       else dict(polygon=[],access="open") for key in ZONES}, stations={})


def _numbers(values, count):
    if not isinstance(values, (tuple, list, np.ndarray)) or np.ndim(values) != 1 or len(values) != count:
        raise ValueError("坐标维度错误")
    if any(isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating))
           or not math.isfinite(v) for v in values):
        raise ValueError("坐标必须是有限数值")
    return list(map(float, values))


def _turn(a, b, c):
    return (b[0]-a[0]) * (c[1]-a[1]) - (b[1]-a[1]) * (c[0]-a[0])


def _cross(a, b, c, d):
    for i in (0, 1):
        if max(a[i], b[i]) < min(c[i], d[i]) or max(c[i], d[i]) < min(a[i], b[i]):
            return False
    return _turn(a, b, c)*_turn(a, b, d) <= 0 and _turn(c, d, a)*_turn(c, d, b) <= 0


def _polygon(points):
    if not isinstance(points, list) or (points and not 3 <= len(points) <= 256):
        raise ValueError("区域需要 3 至 256 个顶点或留空")
    vertices = [_numbers(p, 2) for p in points]
    if not vertices:
        return vertices
    edges = list(zip(vertices, vertices[1:] + vertices[:1]))
    if abs(sum(_turn((0, 0), a, b) for a, b in edges)) < 1e-9:
        raise ValueError("区域面积为零")
    for i, (a, b) in enumerate(edges):
        if a == b or any(_cross(a, b, c, d) for j, (c, d) in enumerate(edges)
                         if i + 1 < j and not (i == 0 and j == len(edges)-1)):
            raise ValueError("区域存在重合顶点或交叉边")
    return vertices


def _entrance(vertices, door):
    """Project both jambs onto a single surveyed edge. Never carve lidar occupancy."""
    if door==[]:
        return None,[]
    if not isinstance(door,list) or len(door)!=2:
        raise ValueError("会议室门口需两个门框端点")
    points=np.array([_numbers(p,2) for p in door])
    for i,(a,b) in enumerate(zip(vertices,vertices[1:]+vertices[:1])):
        vec=np.subtract(b,a)
        t=np.clip((points-a)@vec/(vec@vec),0.,1.)
        projected=a+np.outer(t,vec)
        if np.max(np.linalg.norm(points-projected,axis=1))<=CELL and math.dist(*projected)>CELL:
            return i,projected[np.argsort(t)].tolist()
    raise ValueError("请在会议室同一段墙上点出两个门框端点，偏差不超过一格")


def in_room(data,pose):
    polygon=data["zones"]["MEETING"]["polygon"]
    return bool(polygon and cv2.pointPolygonTest(np.asarray(polygon,np.float32),
                                                  tuple(map(float,pose[:2])),False)>=0)


class _Snapshot:
    def __init__(self, folder, expected_revision=None):
        self.path = Path(folder) / "semantic.json"
        try:
            rows = unpack(self.path.with_name("current.npz"))
        except (OSError, KeyError, EOFError, zipfile.BadZipFile, ValueError) as exc:
            raise ValueError("无法读取实验室底图") from exc
        if not len(rows):
            raise ValueError("实验室底图为空")
        self.revision = hashlib.sha256(rows.tobytes()).hexdigest()
        if expected_revision is not None and expected_revision != self.revision:
            raise ValueError("底图版本已变化，请重新定位")
        xy = rows[:, :2]
        self.lo, self.hi = xy.min(0), xy.max(0)
        shape = self.hi - self.lo + 1
        if shape.max() > 1600:
            raise ValueError("底图范围过大")
        self.floor = np.zeros(tuple(shape), np.uint8)
        self.walls = np.zeros_like(self.floor)
        self.occupied = np.zeros_like(self.floor)
        for layer, mask in ((self.floor, rows[:, 2] >= 2), (self.walls, rows[:, 3] > 0),
                            (self.occupied, rows[:, 4] > 0)):
            layer[tuple((xy[mask] - self.lo).T)] = 1
        self.floor[(self.walls | self.occupied) != 0] = 0
        self.data = _blank(self.revision)
        self.upgraded = False
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            zones = saved.get("zones") if isinstance(saved,dict) else None
            if isinstance(zones,dict) and set(zones)==set(ZONES)-{"EXT-C"}:
                # Legacy annotations gain no invented geometry or observation poses.
                zones["EXT-C"] = self.data["zones"]["EXT-C"]
                self.upgraded = True
            self.data = self.validate(saved)

    def index(self, point):
        pos = np.asarray(point[:2]) / CELL
        if not ((pos >= self.lo - .5) & (pos < self.hi + .5)).all():
            raise ValueError("坐标超出底图")
        return tuple((np.floor(pos + .5).astype(int) - self.lo).tolist())

    def validate(self, data):
        if not isinstance(data, dict) or data.get("site") != "lab" or data.get("revision") != self.revision:
            raise ValueError("地点或底图版本不符，请复核标注")
        if data.get("schema", 85) != 85 or data.get("units", "m,rad") != "m,rad":
            raise ValueError("语义地图格式或单位错误")
        zones, stations = data.get("zones"), data.get("stations")
        if not isinstance(zones, dict) or set(zones) != set(ZONES) or not isinstance(stations, dict):
            raise ValueError("区域或观察点列表不完整")
        for name, zone in zones.items():
            if not isinstance(zone, dict) or "polygon" not in zone:
                raise ValueError(f"{name} 缺少区域边界")
            zone["polygon"] = _polygon(zone["polygon"])
            zone["access"]="door" if name=="MEETING" else "open"
            if name=="MEETING":
                _,zone["door"]=_entrance(zone["polygon"],zone.get("door",[]))
            elif zone.get("door"):
                raise ValueError("开放区域不设置入口")
            for point in zone["polygon"]:
                self.index(point)
        for key, pose in stations.items():
            if key not in STATIONS:
                raise ValueError("观察点名称无效")
            stations[key] = _numbers(pose, 3)
            if key not in ("MEETING-L","MEETING-R") and in_room(data,pose):
                raise ValueError(f"{key} 应设在会议室外")
            if not self.floor[self.index(stations[key])]:
                raise ValueError(f"{key} 不在已知地面上")
        return data

    def save(self, data):
        self.validate(data)
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        raw = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False, mode="w", encoding="utf-8") as fp:
            tmp = Path(fp.name)
            try:
                fp.write(raw)
                fp.flush()
                os.fsync(fp.fileno())
                tmp.replace(self.path)
            finally:
                tmp.unlink(missing_ok=True)
        return data

    def navigation_floor(self,crossing=True):
        room=self.data["zones"]["MEETING"]
        vertices=room["polygon"]
        if not vertices:
            return self.floor
        floor=self.floor.copy()
        def pixel(xy):
            return tuple(map(int,np.rint(np.asarray(xy)/CELL-self.lo)[::-1]))
        index,door=_entrance(vertices,room["door"] if crossing else [])
        for i,(a,b) in enumerate(zip(vertices,vertices[1:]+vertices[:1])):
            for p,q in ([(a,door[0]),(door[1],b)] if i==index else [(a,b)]):
                cv2.line(floor,pixel(p),pixel(q),0,1)
        return floor

    def distances(self,crossing=True):
        # Padding makes the exterior unknown even when the entire map is floor.
        return cv2.distanceTransform(np.pad(self.navigation_floor(crossing), 1),
                                     cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] * CELL

    def equipment_room(self,goal):
        """Distance to other open equipment zones, for ranking only."""
        destination={station.rsplit("-",1)[0] for station,pose in self.data["stations"].items()
                     if math.dist(goal,pose[:2])<1.e-6}
        mask=np.ones_like(self.floor)
        for key,zone in self.data["zones"].items():
            if key in destination or zone["access"]!="open" or not zone["polygon"]:
                continue
            polygon=np.rint(np.asarray(zone["polygon"])/CELL-self.lo).astype(np.int32)
            cv2.fillPoly(mask,[polygon[:,::-1].copy()],0)
        if mask.all():
            return None
        # Keep a positive value inside the polygon. Zero is unknown in
        # the local cost overlay. No change to occupancy or swept links.
        return np.maximum(CELL,cv2.distanceTransform(mask,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*CELL)


def load(folder: Path) -> dict:
    folder = Path(folder)
    if not (folder / "current.npz").exists() and not (folder / "semantic.json").exists():
        return _blank(None)
    return _Snapshot(folder).data


def teach(folder, station: str, pose, *, expected_revision=None) -> dict:
    snap = _Snapshot(folder, expected_revision)
    if station not in STATIONS:
        raise ValueError("观察点名称无效")
    snap.data["stations"][station] = pose
    return snap.save(snap.data)


def _smooth_route(path, distance, preference, lo, *, first_sigma=11.):
    """Round A* stair steps in arc length. Keep exact endpoints and doorway links."""
    from scipy.ndimage import gaussian_filter1d, distance_transform_edt

    def cells(xy):
        return np.floor(xy/CELL+.5).astype(int)-lo

    def section(xy):
        if len(xy)<4:
            return xy
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        s=np.linspace(0.,arc[-1],math.ceil(arc[-1]/CELL)+1)
        samples=np.column_stack([np.interp(s,arc,z) for z in xy.T])
        room=np.interp(s,arc,preference[tuple(cells(xy).T)])
        # Keep the cost-based detour, including any failed approach. The
        # hard floor check below is independent of this smoothing tolerance.
        desired=np.minimum(PREFERRED-2*CELL,room-CELL)

        def invalid(ij):
            # When starting inside an equipment polygon the preferred
            # distance may be zero. The physical clearance still applies.
            idx=tuple(ij.T)
            return (distance[idx]<CLEARANCE)|(preference[idx]<desired)

        def blur(sigma):
            # Odd reflection preserves endpoint position and a sloping tangent.
            n=round(4*sigma)
            padded=np.pad(samples,((n,n),(0,0)),mode="reflect",reflect_type="odd")
            out=gaussian_filter1d(padded,sigma,axis=0)[n:-n]
            out[[0,-1]]=xy[[0,-1]]
            return out

        curve=blur(first_sigma)
        for sigma in (6.,4.,2.5,1.5,1.):
            ij=cells(curve)
            if np.any(ij<0) or np.any(ij>=distance.shape):
                return xy
            bad=invalid(ij)
            if not bad.any():
                break
            # Reduce the radius only near an obstruction. Smoothly blend
            # neighbouring tangents instead of stitching two polylines.
            u=np.minimum(1.,distance_transform_edt(~bad)/16.)
            curve+=(.5+.5*np.cos(np.pi*u))[:,None]*(blur(sigma)-curve)

        ij=cells(curve)
        if (np.any(ij<0) or np.any(ij>=distance.shape)
                or np.any(np.abs(np.diff(ij,axis=0))>1)
                or invalid(ij).any()):
            return xy
        # Each segment spans at most one cell per axis. Check both possible
        # diagonal neighbours as well, including unknown floor and room walls.
        x,y=ij.T
        if (np.any(distance[x[1:],y[:-1]]<CLEARANCE) or
                np.any(distance[x[:-1],y[1:]]<CLEARANCE)):
            return xy
        return curve

    xy=np.asarray(path,float)
    narrow=distance[tuple(cells(xy).T)]<CLEARANCE
    if not narrow.any():
        return section(xy).tolist()
    # Keep the swept entry and exit heading for half a body length on
    # either side of a bridge. Smooth the independent open runs only.
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    bridges=arc[narrow]
    frozen=np.searchsorted(bridges,arc-.45)!=np.searchsorted(bridges,arc+.45,side="right")
    cuts=np.flatnonzero(np.diff(frozen))+1
    return np.vstack([part if hold[0] else section(part)
                      for part,hold in zip(np.split(xy,cuts),np.split(frozen,cuts))]).tolist()


class WallMap:
    """Structural layer from the same verified revision as the station planner."""
    def __init__(self, walls, lo, *, fine=None, origin=None, floor=None, door=None, occupied=None):
        self.walls = walls.astype(bool)
        self.lo = lo
        self.floor=None if floor is None else floor.astype(bool)&~self.walls
        self.flat=None if self.floor is None else cv2.erode(
            self.floor.astype(np.uint8),np.ones((3,3),np.uint8),
            borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        ring=np.array([[0,0,1,0,0],[0,1,1,1,0],[1,1,1,1,1],
                       [0,1,1,1,0],[0,0,1,0,0]],np.uint8)
        self.near=cv2.dilate(self.walls.astype(np.uint8),ring).astype(bool)
        self.jambs=None if door is None else np.asarray(door,float).reshape(2,2)
        self.detail=None
        if fine is not None:
            self._index(fine,origin,occupied)

    def binding_pose(self,point,odom,diag):
        """Project a fresh scan using the visit's binding without advancing it twice."""
        meta=diag.get("map47") or {}
        stamp=diag.get("scan_ns")
        if (self.floor is None or point is None or point.origin is None
                or meta.get("epoch")!=point.epoch or meta.get("reset") or not diag.get("registered")
                or not stamp or not 0<stamp-point.stamp<=165_000_000):
            return None
        centre=point.start[:2]+point.rotation@(odom[:2]-point.origin[:2])
        return np.r_[centre,point.start[2]+odom[2]-point.origin[2]]

    def edge_cells(self,point,odom,diag,*,door_bound=False):
        """Nominate small extensions onto surveyed floor for 3-D ray review only."""
        from as2_agent.navigation.grid50 import rot
        pose=self.binding_pose(point,odom,diag)
        if pose is None:
            return set()
        centre=pose[:2]
        axes=rot(pose[2])
        result=set()
        for group in diag["evidence19"]["clusters"]:
            if (group["decision"]!="CONFIRMED" or group.get("kind42") not in ("BRANCH","BULK")
                    or group["sign"]!=1 or group.get("protect") or group.get("soft")
                    or len(group["cells"])<7):
                continue
            cells=np.asarray(group["cells"],int)
            cells=cells[(cells[:,0]>0)&(cells[:,0]<=24)&(abs(cells[:,1])<=18)]
            if len(cells)<7:
                continue
            xy=cells*CELL@axes.T+centre
            ij=np.floor(xy/CELL+.5).astype(int)-self.lo
            inside=((ij>=0)&(ij<self.walls.shape)).all(1)
            ij,cells=ij[inside],cells[inside]
            fixed=self.walls[tuple(ij.T)]
            if fixed.sum()<max(6,.6*len(cells)):
                # A leaf attached to a registered jamb can extend mainly
                # over surveyed floor. Only follow this cluster from fixed
                # cells at that jamb. The standard 3-D ray test still owns
                # every removal, including protection for mixed provenance.
                if not door_bound or self.jambs is None:
                    continue
                near=np.linalg.norm(xy[inside,None,:]-self.jambs,axis=2)<=.15
                fixed &= near.any(axis=1)
                if fixed.sum()<3:
                    continue
            free=self.floor[tuple(ij.T)]
            if not free.any():
                continue
            # Require local support on this same return group. Nearby
            # furniture, a separate cluster and the unsurveyed side are not tips.
            offsets=ij[free,None,:]-ij[fixed]
            distance2=(offsets**2).sum(2).min(1)
            review=distance2<=4
            # A contiguous tail can extend beyond the first two cells of
            # a jamb. Follow only this group's returns over surveyed floor,
            # at most six 5 cm steps. This nominates history for RayMemory;
            # it never clears a cell or alters the current collision scan.
            extended=(distance2>4)&(distance2<=36)
            if extended.any():
                pixels=cells+[0,18]
                linked=np.zeros((25,37),np.uint8)
                linked[tuple(pixels[fixed].T)]=1
                support=linked.copy()
                support[tuple(pixels[free].T)]=1
                for _ in range(6):
                    linked=cv2.dilate(linked,None,borderType=cv2.BORDER_CONSTANT,borderValue=0)&support
                review |= extended & (linked[tuple(pixels[free].T)]!=0)
            result.update(map(tuple,cells[free][review].tolist()))
        return result

    def _index(self,grid,origin,occupied):
        """Invert navigation99.coarse once. A touched 2 cm cell keeps its full extent."""
        from as2_agent.mapping.navigation99 import CELL as native
        # The station atlas projects both structural and other occupied
        # squares. Resolve their geometry without giving non-wall cells any
        # authority to reconcile or remove a live lidar return.
        if occupied is not None and occupied.shape!=self.walls.shape:
            raise ValueError("占用层与墙面层尺寸不一致")
        ij=np.argwhere(self.walls if occupied is None else self.walls|occupied.astype(bool))
        xy=ij+self.lo
        start=(xy*50-25)//20
        end=(xy*50+24)//20
        sub=start[:,None,:]+np.indices((4,4)).reshape(2,-1).T
        valid=(sub<=end[:,None,:]).all(axis=2)
        local=sub-origin
        inside=((local>=0)&(local<grid.shape)).all(axis=2)
        value=np.full(valid.shape,-1,np.int16)
        value[inside]=grid[tuple(local[inside].T)]
        # No complete source, no match, or no measured free part: keep
        # the original coarse square. Unknown portions never become free.
        use=((value==100)&valid).any(1) & ((value==0)&valid).any(1) & (inside|~valid).all(1)
        ids=np.full(self.walls.shape,-1,np.int32)
        ids[tuple(ij[use].T)]=np.arange(use.sum())
        self.detail=ids,(sub[use]+.5)*native,valid[use]&(value[use]!=0),native

    def native_layer(self,relative,pose,*,detail_m=1.25):
        """Resolve nearby atlas cells with complete sources. Keep all other squares."""
        ids,centres,mask,size=self.detail
        near=np.flatnonzero((abs(relative)<=detail_m).all(1))
        xy=(relative[near]+pose[:2])/CELL
        ij=np.rint(xy).astype(int)-self.lo
        good=(((ij>=0)&(ij<ids.shape)).all(1)&(abs(xy-np.rint(xy))<1e-6).all(1))
        index=ids[tuple(ij[good].T)]
        keep=index>=0
        if not keep.any():
            return None
        idx=index[keep]
        full=np.ones(len(relative),bool)
        full[near[good][keep]]=False
        return relative[full],centres[idx][mask[idx]]-pose[:2],size

    def original_layer(self,live,pose):
        """Retain pre-rasterization squares at mapped walls and the nose.

        A cell can hold many returns from different headings. Memory.attach
        exposes them only when it tracked every source since the first hit.
        Never trim a square to the mapped wall, even if its centre matches.
        """
        from as2_agent.navigation.grid50 import D,L,rot
        from path6 import MID
        sources=getattr(live,"scan_sources63",{})
        nose=getattr(live,"nose_sources85",{})
        if (self.floor is None or not (sources or nose) or not hasattr(live,"current70")
                or not hasattr(live,"occupied63") or not hasattr(live,"warning63")):
            return None
        room=getattr(live,"room_mask85",None)
        keys=[k for k,(boxes,_,age) in sources.items() if boxes and age>0 and live.occ[k]
              and not live.current70[k] and (room is None or not room[k])]
        # A 5 cm square can clip the nose after rounding and rotating a
        # second time. Use every original square AND the current scan.
        # Only the atlas-bound station view gets this representation.
        wall_count=len(keys)
        keys.extend(k for k,(boxes,_,age) in nose.items() if boxes and age>=0 and live.occ[k]
                    and (room is None or not room[k]))
        if not keys:
            return None
        from as2_agent.navigation.grid50 import M
        cells=np.asarray(keys)
        body=live.relative((cells-M)*D+live.offset)
        xy=body@rot(pose[2]).T+pose[:2]
        ij=np.floor(xy/CELL+.5).astype(int)-self.lo
        safe=((ij>=0)&(ij<self.walls.shape)).all(1)
        selected=np.zeros(len(keys),bool)
        at=tuple(ij[safe].T)
        near=self.near[at]
        if self.jambs is not None:
            # A door leaf can be well away from the fixed wall. Preserve
            # the source boxes here too, without snapping them to the jamb.
            near |= (np.linalg.norm(xy[safe,None,:]-self.jambs,axis=2)<=.35).any(axis=1)
        if nose:
            front=body[safe]
            at_nose=(abs(front[:,0]-L)<=D/np.sqrt(2)) & (abs(front[:,1])<.14)
            near=np.where(np.flatnonzero(safe)>=wall_count,at_nose,near)
        selected[safe]=near & self.floor[at]
        if not selected.any():
            return None
        boxes=np.asarray([b for i in np.flatnonzero(selected)
                          for b in (sources if i<wall_count else nose)[keys[i]][0]],float)
        if boxes.ndim!=2 or boxes.shape[1]!=3 or not np.isfinite(boxes).all():
            return None
        origin=live.pose62
        local=(boxes[:,:2]-origin[:2])@rot(origin[2])
        # Bound each original rotated square in body axes. Memory merges
        # centres within 3 mm and orientations within 0.01 rad.
        yaw=boxes[:,2]-origin[2]
        size=D*float((abs(np.cos(yaw))+abs(np.sin(yaw))).max())+2*.0034
        keep=live.occ.copy()
        keep[tuple(cells[selected].T)]=False
        rolling=(np.argwhere(keep)-M)*D+live.offset
        # Even a new return not yet in rolling memory takes precedence.
        fresh=(np.argwhere(live.occupied63|live.warning63)-MID)*D
        return rolling,local,size,fresh

    def reconcile(self, live, pose, diag):
        """Only call when the matching atlas will be superimposed this cycle."""
        from as2_agent.navigation.grid50 import D, M, rot
        audit = diag["walls85"] = dict(duplicates=0)
        if self.detail is not None or self.floor is not None:
            live=copy(live)
            live.structure85=self
            live.structure_audit85=audit
        alignment = diag.get("alignment85", {}).get("status")
        if alignment not in (None,"APPLIED","UNCHANGED"):
            audit["reason"] = "ALIGNMENT_PENDING"
            return live
        if not hasattr(live, "wall_history85") or not live.wall_history85.any():
            audit["reason"] = "NO_HISTORY"
            return live
        # Independently require current wall returns on this same structure.
        # A trusted start pose alone cannot clear a displaced local outline.
        angle = rot(pose[2]-live.yaw)
        def matched(mask):
            cells = np.argwhere(mask & live.occ)
            xy = ((cells-M)*D+live.offset) @ angle.T + pose[:2]
            ij = np.floor(xy/CELL+.5).astype(int)-self.lo
            inside = ((ij>=0) & (ij<self.walls.shape)).all(axis=1)
            return cells[inside][self.walls[tuple(ij[inside].T)]]

        current = live.wall_live85 & live.current70
        hits = matched(current)
        audit.update(live=int(current.sum()), aligned=len(hits))
        if len(hits) < max(6, .80*audit["live"]):
            audit["reason"] = "NO_WALL_SUPPORT"
            return live
        same = np.zeros_like(live.occ, np.uint8)
        same[tuple(hits.T)] = 1
        nearby = cv2.dilate(same, np.ones((5,5),np.uint8)).astype(bool)
        duplicates = matched(live.wall_history85 & nearby & ~live.current70)
        audit.update(reason="ALIGNED", duplicates=len(duplicates))
        if not len(duplicates):
            return live
        # Preserve the original rolling map, observed floor and raw live scan.
        # Every removed duplicate has the same occupied cell in the atlas.
        view = copy(live)
        view.occ = live.occ.copy()
        view.occ[tuple(duplicates.T)] = False
        view.refresh70()
        return view


def project_fixed(live,pose,fixed,*,detail_m=1.25):
    """Overlay occupied atlas cells in the rolling grid, without adding floor evidence."""
    from as2_agent.navigation.grid50 import rot,inside
    overlay=copy(live)
    if fixed is not None:
        angle=pose[2]-live.yaw
        relative=fixed-np.asarray(pose[:2],float)
        walls=live.cells(relative@rot(angle))
        visible=inside(walls)
        walls=walls[visible]
        overlay.occ=live.occ.copy()
        overlay.occ[tuple(walls.T)]=True
        overlay.refresh70()
        # The raster is for search/costs. Width and final collision queries
        # preserve both the original atlas squares and every live obstacle.
        overlay.atlas85=(live.hits,relative[visible],angle)
        model=getattr(live,"structure85",None)
        if model is not None:
            if model.detail is not None:
                overlay.native85=model.native_layer(overlay.atlas85[1],pose,detail_m=detail_m)
            overlay.sources85=model.original_layer(live,pose)
            audit=live.structure_audit85
            audit["fine_boxes"]=len(overlay.native85[1]) if overlay.native85 else 0
            audit["original_boxes"]=len(overlay.sources85[1]) if overlay.sources85 else 0
    return overlay


class StationRoute(list):
    """A* guidance plus its floor clearance grid, retained for one visit only."""
    def __init__(self, path, distance, lo, *, occupied=None, preference=None, departure=None,
                 alternatives=(), links=None, equipment=None, fine_grid=None):
        super().__init__(path)
        self.distance=distance
        self.fine_grid=fine_grid
        self.preference=distance if preference is None else preference
        self.lo=lo
        self.xy=np.asarray(path,float)
        cells=np.floor(self.xy/CELL+.5).astype(int)-lo
        self.route_clearance=distance[tuple(cells.T)]
        self.arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.xy,axis=0),axis=1))]
        self.fixed=None if occupied is None else (np.argwhere(occupied)+lo)*CELL
        self.departure=departure
        self.alternatives=alternatives
        self.receding=departure.receding(self.fixed) if departure is not None else None
        self.grid=None
        self.equipment=equipment
        if links is not None and departure is None:
            # Build topology once in the planning worker, never on a sensor callback.
            from as2_agent.inspection.rolling85 import GoalGrid
            self.grid=GoalGrid(distance,lo,links,equipment)
            self.grid.prime(self.xy[-1,:2])

    def rolling_path(self,pose,goal,scene,rejected,side,avoided=()):
        from as2_agent.inspection.rolling85 import GoalGrid
        if self.grid is None:
            self.grid=GoalGrid(self.distance,self.lo,{},self.equipment)
        return self.grid.solve(pose,goal,scene,rejected,side,avoided)

    def local_scene(self,live,pose):
        """Project the same atlas into a disposable local planning layer."""
        if self.fixed is None:
            return live
        from as2_agent.navigation.grid50 import D,M,rot
        # The rolling grid axes can differ from both body and map axes.
        rotation=rot(pose[2]-live.yaw)
        xy=np.asarray(pose[:2],float)
        # Forward-project fixed cells so rotation cannot skip a thin wall.
        fixed=self.fixed
        if self.departure is not None:
            # This overlay is valid only for the selected straight translation.
            # The live layer below retains even hits co-located with these cells.
            if not self.departure.aligned(pose):
                raise ValueError("起步位置或方向已经变化")
            fixed=fixed[~self.receding]
        overlay=project_fixed(live,pose,fixed)
        if self.departure is not None:
            overlay.departure85=self.departure.mode
        # Unknown on the atlas discourages a detour but never supplies floor
        # evidence. Keep all live occupancy, hints and terrain checks.
        matrix=rotation*(D/CELL)
        origin=(xy+rotation@live.offset)/CELL-self.lo-matrix@np.array([M,M])
        # OpenCV uses (column,row), whereas the planner stores [x,y].
        transform=np.column_stack((matrix[::-1,::-1],origin[::-1]))
        distance=cv2.warpAffine(self.preference,transform,live.occ.shape[::-1],
                                flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
        overlay.cost=np.maximum(overlay.cost,live.cost)
        known=distance>0
        overlay.cost[known]=np.maximum(overlay.cost[known],1.+clearance_cost(distance[known]))
        overlay.cost[distance==0]+=2.2
        return overlay

    def clear_chord(self,start,end,minimum=CLEARANCE,*,preferred=False,live_room=None):
        """Visit every crossed cell, including both neighbours of a diagonal."""
        a,b=np.asarray([start,end])/CELL-self.lo
        n=max(1,math.ceil(2*max(abs(b-a))))
        ij=np.floor(np.linspace(a,b,n+1)+.5).astype(int)
        if np.any(ij<0) or np.any(ij>=self.distance.shape):
            return False
        x,y=ij.T
        grid=self.preference if preferred else self.distance
        def crossed(field):
            return field[x,y],np.minimum(field[x[1:],y[:-1]],field[x[:-1],y[1:]])
        room,diagonal=crossed(grid)
        if live_room is not None:
            live,corners=crossed(live_room)
            room=np.minimum(room,live)
            diagonal=np.minimum(diagonal,corners)
        if not preferred or live_room is not None:
            # An optional arrival bend has no fixed endpoint that would
            # justify relaxing clearance near either end of a chord.
            return room.min()>=minimum and diagonal.min()>=minimum
        # Recover clearance gradually from a tight start (or dock). A tight
        # endpoint must not lower the standard across the entire shortcut.
        run=np.arange(n+1)*(CELL*math.dist(a,b)/n)
        required=np.minimum(minimum,np.minimum(room[0]+run,room[-1]+run[::-1]))
        required=np.maximum(CLEARANCE,required-CELL)
        return (np.all(room>=required) and
                np.all(diagonal>=np.minimum(required[:-1],required[1:])))

    def direct_to_goal(self,start):
        # A legal straight chord can still hug a pillar the chosen route avoids.
        # Keep the preference even when the last metres enter a tight dock.
        return self.clear_chord(start,self[-1],PREFERRED,preferred=True)

    def aligned_end(self,index,end,pose,*,fallback=None):
        """Preserve the original leg's clearance when the cursor leads the body."""
        start=np.asarray(pose[:2],float)
        cell=np.floor(start/CELL+.5).astype(int)-self.lo
        if np.any(cell<0) or np.any(cell>=self.distance.shape):
            return end if fallback is None else fallback
        minimum=min(PREFERRED,float(self.distance[tuple(cell)]),
                    float(self.route_clearance[index:end+1].min()))
        if minimum<CLEARANCE:
            # Narrow bridges and live recovery use the original swept leg.
            return end if fallback is None else fallback
        usable=np.flatnonzero(np.linalg.norm(self.xy[index:end+1]-start,axis=1)>.10)
        for offset in usable[::-1]:
            i=index+int(offset)
            if self.clear_chord(start,self.xy[i],minimum,preferred=True):
                return i if fallback is None else max(fallback,i)
        if fallback is not None:
            return fallback
        return index+int(usable[0]) if len(usable) else end

    def ahead(self,index,pose,max_m):
        # Bound by distance *along* A*. Do not jump to a parallel aisle or
        # replace a detour with a chord through unknown floor or the room.
        end=int(np.searchsorted(self.arc,self.arc[index]+max_m,side="right"))
        segment=self.xy[index:end]-self.xy[index]
        start=np.asarray(pose[:2],float)
        current=np.floor(start/CELL+.5).astype(int)-self.lo
        if np.any(current<0) or np.any(current>=self.distance.shape):
            return index
        # A local detour can leave the body closer to a wall than the route.
        # Allow it to recover that clearance, never below the map minimum.
        best=index
        for j in range(len(segment)-1,1,-1):
            length=np.linalg.norm(segment[j])
            if length<1e-6 or length<.88*(self.arc[index+j]-self.arc[index]):
                continue
            # Measure from the actual body, even for a nominally straight leg.
            target=self.xy[index+j]
            if self.clear_chord(start,target,PREFERRED,preferred=True):
                best=index+j
                break
        # A dip below the preferred clearance can move a rolling target
        # back to the nose. Keep a cruise-length lookahead on a nearly
        # straight section only when the chord preserves that leg's room.
        if best>index and np.linalg.norm(self.xy[best]-start)>=.90:
            return best
        stop=min(end-1,int(np.searchsorted(self.arc,self.arc[index]+.90)))
        if stop<=best:
            return best
        prefix=segment[:stop-index+1]
        length=np.linalg.norm(prefix[-1])
        if length<1e-6 or length<.88*(self.arc[stop]-self.arc[index]):
            return best
        axis=prefix[-1]/length
        if np.max(np.abs(prefix[:,0]*axis[1]-prefix[:,1]*axis[0]))>.06:
            return best
        return self.aligned_end(index,stop,pose,fallback=best)


class NoRoute(ValueError):
    """Valid endpoints but no connected path; data/permission errors stay distinct."""


class StartBlocked(NoRoute):
    """Located, but no verified connection to the ordinary planning grid."""


# Offline experiments only. The live caller passes no shadow profile.
SHADOW_PROFILES = {"MORE_SPACE": (2., 11.), "WIDER_BENDS": (1., 16.), "SPACE_AND_BENDS": (2., 16.)}
SHADOW_BOUNDS = {"clearance_pct": (50,200), "sigma_cells": (6,18)}


@dataclass(frozen=True)
class ShadowTuning:
    """Only the soft cost and initial smoothing kernel. All collision checks stay fixed."""
    clearance_pct: int
    sigma_cells: int

    def __post_init__(self):
        for key,(low,high) in SHADOW_BOUNDS.items():
            value=getattr(self,key)
            if type(value) is not int or not low<=value<=high:
                raise ValueError("离线选路参数超出允许范围")

    def weights(self):
        return self.clearance_pct/100.,self.sigma_cells


def plan(folder, start_pose, goal_pose, *, expected_revision=None, rolling=False,
         avoid=(), start_grid=None, excluded=(), shadow_profile=None) -> list[list[float]]:
    """Eight-connected A* on the known floor. Return exact endpoints, no snapping."""
    snap = _Snapshot(folder, expected_revision)
    start = _numbers(start_pose, 3)[:2]
    goal = _numbers(goal_pose, 3)[:2]
    source, target = snap.index(start), snap.index(goal)
    crossing=in_room(snap.data,start)!=in_room(snap.data,goal)
    if crossing and not snap.data["zones"]["MEETING"]["door"]:
        raise ValueError("会议室门口尚未标定，无法进出")
    distance = snap.distances(crossing)
    safe = distance >= CLEARANCE
    if not safe[target]:
        raise ValueError("终点缺少地面证据或净空不足")
    if source == target:
        return [start] if start == goal else [start, goal]
    roots = None
    if rolling:
        from as2_agent.inspection.departure85 import connections
        roots = connections(snap,start_pose,safe,crossing,start_grid,excluded)
    if roots is None:
        roots = {source: None} if safe[source] else {}
    if not roots:
        raise StartBlocked("起点已定位，未找到可脱离障碍的起步方向")
    from as2_agent.localization.bridges89 import bridges
    links=bridges(snap.navigation_floor(crossing),snap.walls|snap.occupied,distance,CLEARANCE)
    # Temporary failed approaches affect ranking and lookahead only. They
    # cannot create walls, change the known floor or disable narrow bridges.
    equipment=snap.equipment_room(goal)
    preference=distance if equipment is None else np.minimum(distance,equipment)
    if len(avoid):
        marks=np.ones(distance.shape,np.uint8)
        for xy in avoid:
            marks[snap.index(_numbers(xy,2))]=0
        failed=cv2.distanceTransform(marks,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*CELL
        preference=np.minimum(preference,np.maximum(failed,CLEARANCE))
    if type(shadow_profile) is ShadowTuning:
        factor,sigma=shadow_profile.weights()
    else:
        factor,sigma=(1.,11.) if shadow_profile is None else SHADOW_PROFILES[shadow_profile]
    weights=1.+factor*clearance_cost(preference)
    cost, parent, queue = {}, {}, []
    # Run one multi-source search. The measured first leg is part of its
    # cost and cannot be rounded off by route smoothing or lookahead.
    for cell,leg in roots.items():
        length=0. if leg is None else math.dist(start,leg.points()[-1])/CELL
        cost[cell]=length
        heapq.heappush(queue,(length+math.dist(cell,target),length,cell))
    steps = [(i, j, math.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    while queue:
        _, g, point = heapq.heappop(queue)
        if g > cost[point]:
            continue
        if point == target:
            route = [goal]
            while point in parent:
                prev=parent[point]
                for cell in links.get(point,{}).get(prev,[point,prev])[1:]:
                    if cell!=prev or prev in parent:
                        route.append(((snap.lo + cell) * CELL).tolist())
                point=prev
            leg=roots[point]
            if leg is None:
                path=_smooth_route([start, *reversed(route)],distance,preference,snap.lo,first_sigma=sigma)
            else:
                prefix=[p.tolist() for p in leg.points()]
                suffix=_smooth_route([prefix[-1], *reversed(route)],distance,preference,snap.lo,first_sigma=sigma)
                path=prefix[:-1]+suffix
            return (StationRoute(path,distance,snap.lo,occupied=snap.walls|snap.occupied,links=links,
                                 preference=preference,departure=leg,equipment=equipment,fine_grid=start_grid,
                                 alternatives=tuple(other.mode for other in roots.values() if other is not leg))
                    if rolling else path)
        x, y = point
        for node,line in links.get(point,{}).items():
            candidate=g+math.dist(point,node)*float(np.mean([weights[q] for q in line]))
            if candidate<cost.get(node,math.inf):
                cost[node]=candidate
                parent[node]=point
                heapq.heappush(queue,(candidate+math.dist(node,target),candidate,node))
        for dx, dy, length in steps:
            node = x + dx, y + dy
            # Padded clearance ensures no expanded point can be at an array edge.
            if not safe[node] or (dx and dy and not (safe[x + dx, y] and safe[x, y + dy])):
                continue
            candidate = g + length * float(weights[node])
            if candidate < cost.get(node, math.inf):
                cost[node] = candidate
                parent[node] = point
                heapq.heappush(queue, (candidate + math.dist(node, target), candidate, node))
    raise NoRoute("已知地面上没有足够净空的路线")


def render(folder, out: Path, *, draft=None):
    """Match place47's flipped axes and six-cell margin, with a clearance overlay."""
    snap = _Snapshot(folder)
    image = np.full((*snap.floor.shape, 3), (36, 28, 19), np.uint8)
    image[snap.floor > 0] = (103, 84, 49)
    image[snap.distances() >= CLEARANCE] = (148, 155, 52)
    image[snap.walls > 0] = (187, 187, 187)
    image[snap.occupied > 0] = (47, 156, 246)
    image = cv2.copyMakeBorder(image[::-1, ::-1], 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(36, 28, 19))
    png = base64.b64encode(cv2.imencode(".png", image)[1]).decode()
    payload = dict(layer=snap.validate(draft) if draft is not None else snap.data, hi=snap.hi.tolist(), cell=CELL, names=ZONES, stations=STATIONS)
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    out = Path(out)
    if out.resolve().suffix.lower() not in (".html", ".htm"):
        raise ValueError("请指定 HTML 输出文件")
    out.parent.mkdir(parents=True, exist_ok=True)
    page=_HTML
    if draft is not None:
        page = Path(__file__).with_name("draft97.html").read_text(encoding="utf-8")
    elif (Path(folder)/"survey.json").exists() or (Path(folder)/"atlas.json").exists():
        page=page.replace("<select id=\"zone\">",
            '<p><strong>候选图 · 离线草稿</strong>　请先核验本图定位。导出的标注仅适用于当前地图版本，不会自动发布到巡检地图。</p>'
            '<select id="zone">')
    out.write_text(page.replace("@PNG@", png).replace("@DATA@", raw), encoding="utf-8")


_HTML = """<!doctype html>
<html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>实验室巡检地图</title>
<style>
body{font:16px system-ui;background:#101922;color:#e9f4ff;max-width:940px;margin:auto;padding:20px}
p{color:#bbcedd}button,select{border:0;border-radius:6px;padding:9px;margin:3px;font:inherit}
button{background:#baeee5;cursor:pointer}canvas{display:block;max-width:100%;max-height:70vh;margin:14px auto;cursor:crosshair}
output{color:#ffd678}small{color:#70dbcc}
</style>
<h2>实验室巡检地图　<small id="rev"></small></h2>
<select id="zone"></select><select id="mode"></select>
<button id="undo">撤销</button><button id="clear">清空当前项</button><button id="save">导出 JSON</button>
<p id="hint"></p><output id="status"></output>
<canvas id="map"></canvas>
<p>↑ +X　← +Y　每格 5 cm　青绿可规划　蓝色净空不足　灰色结构　橙色占用　深色未知</p>
<p>导出后用 import 校验并保存。更新后请重新生成本页。</p>
<script>
const {layer,hi,cell,names,stations}=@DATA@
const el=id=>document.getElementById(id), map=el('map'), ctx=map.getContext('2d')
const zone=el('zone'),mode=el('mode'),bg=new Image(),history85=[]
const colors=['#ffdb6e','#92deff','#ff9387','#efabff','#ffb669','#bafb91']
let pending=null
el('rev').textContent='lab · '+layer.revision.slice(0,12)
for(const [key,name] of Object.entries(names))zone.add(new Option(key+' · '+name,key))
function selectZone(){
 mode.length=0
 mode.add(new Option('区域边界',''))
 if(zone.value==='MEETING')mode.add(new Option('门框两端','door'))
 for(const id of stations)if(id.startsWith(zone.value+'-'))mode.add(new Option(id,id))
 reset()
}
function reset(){
 pending=null
 el('hint').textContent=mode.value?'先点站位，再点朝向目标。C 正视，L 左侧，R 右侧。':'按顺序点击区域顶点，至少三点，自动闭合。'
 if(mode.value==='door')el('hint').textContent='在同一段墙上点两个门框端点。门口标注只限定路线，实际通行仍需核实。'
 else if(zone.value==='MEETING')el('hint').textContent+='　会议室封闭，沿墙画完整边界。C 在门外，L 和 R 可设在室内。'
 else el('hint').textContent+='　开放区域，边界只用于盘点。'
 draw()
}
const scale=5
function pixel([x,y]){return [(hi[1]+6.5-y/cell)*scale,(hi[0]+6.5-x/cell)*scale]}
function draw(){
 ctx.imageSmoothingEnabled=false
 ctx.drawImage(bg,0,0,map.width,map.height)
 ctx.font='bold 16px sans-serif'
 Object.keys(names).forEach((key,i)=>{
  const pts=layer.zones[key].polygon.map(pixel),color=colors[i]
  ctx.strokeStyle=ctx.fillStyle=color
  ctx.lineWidth=key===zone.value?3:1.5
  if(pts.length){
   ctx.beginPath()
   for(const [x,y] of pts){ctx.lineTo(x,y);ctx.fillRect(x-3,y-3,6,6)}
   ctx.closePath();ctx.stroke();ctx.fillStyle=color+'30';ctx.fill()
   ctx.fillStyle=color;ctx.fillText(key,...pts[0])
  }
  for(const [id,p] of Object.entries(layer.stations)){
   if(!id.startsWith(key+'-'))continue
   const [x,y]=pixel(p)
   ctx.save();ctx.translate(x,y);ctx.rotate(-p[2])
   ctx.beginPath();ctx.moveTo(-6,6);ctx.lineTo(0,-17);ctx.lineTo(6,6);ctx.closePath();ctx.fill();ctx.restore()
   ctx.fillText(id,x+8,y+6)
  }
 })
 const door=layer.zones.MEETING.door
 if(door.length===2){
  ctx.beginPath();ctx.moveTo(...pixel(door[0]));ctx.lineTo(...pixel(door[1]))
  ctx.strokeStyle='#fff';ctx.lineWidth=7;ctx.stroke()
  ctx.fillStyle='#fff';ctx.fillText('门',...pixel(door[0]))
 }
 if(pending){const [x,y]=pixel(pending);ctx.fillStyle='white';ctx.fillRect(x-4,y-4,8,8)}
 const p=layer.stations[mode.value]
 el('status').textContent=pending?'请选择朝向目标':mode.value?(p?p.map(n=>n.toFixed(3)).join('　')+'　m / rad':'待示教'):layer.zones[zone.value].polygon.length+' 个顶点'
 if(mode.value==='door')el('status').textContent=pending?'请点第二个门框端点':door.length?'已标注门口':'尚未标注门口'
}
function remember(){history85.push(JSON.stringify(layer));if(history85.length>100)history85.shift()}
map.onclick=e=>{
 const r=map.getBoundingClientRect()
 const x=hi[0]+6-Math.floor((e.clientY-r.top)*bg.height/r.height)
 const y=hi[1]+6-Math.floor((e.clientX-r.left)*bg.width/r.width)
 if(x>hi[0]||y>hi[1]||x<=hi[0]-bg.height+12||y<=hi[1]-bg.width+12)return
 const p=[x,y].map(n=>Number((n*cell).toFixed(6)))
 if(!mode.value){remember();layer.zones[zone.value].polygon.push(p);if(zone.value==='MEETING')layer.zones.MEETING.door=[]}
 else if(!pending)pending=p
 else{
  const dx=p[0]-pending[0],dy=p[1]-pending[1]
  if(!dx&&!dy)return
  remember()
  if(mode.value==='door')layer.zones.MEETING.door=[pending,p]
  else layer.stations[mode.value]=[...pending,Math.atan2(dy,dx)]
  pending=null
 }
 draw()
}
el('undo').onclick=()=>{if(!pending&&history85.length)Object.assign(layer,JSON.parse(history85.pop()));reset()}
el('clear').onclick=()=>{
 remember()
 if(mode.value==='door')layer.zones.MEETING.door=[]
 else if(mode.value)delete layer.stations[mode.value]
 else{layer.zones[zone.value].polygon=[];if(zone.value==='MEETING')layer.zones.MEETING.door=[]}
 reset()
}
el('save').onclick=()=>{
 if(pending||Object.values(layer.zones).some(z=>z.polygon.length&&z.polygon.length<3))return alert('请完成标注或清空未完成项')
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify(layer,null,2)],{type:'application/json'}))
 a.download='lab-annotations.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
zone.onchange=selectZone;mode.onchange=reset
bg.onload=()=>{map.width=bg.width*scale;map.height=bg.height*scale;selectZone()}
bg.src='data:image/png;base64,@PNG@'
</script></html>"""


def main(argv=None):
    parser = argparse.ArgumentParser(description="实验室语义地图离线工具")
    parser.add_argument("--folder", type=Path, default=LAB)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("init", help="缺少标注时创建空白语义层")
    sub.add_parser("show", help="查看标注")
    sub.add_parser("render", help="生成离线编辑页").add_argument("out", type=Path)
    sub.add_parser("import", help="校验并保存编辑结果").add_argument("src", type=Path)
    add = sub.add_parser("teach", help="记录已确认的实验室位姿，单位为米和弧度")
    add.add_argument("station", choices=STATIONS)
    for key in ("x", "y", "yaw"):
        add.add_argument(key, type=float)
    args = parser.parse_args(argv)
    try:
        if args.action == "render":
            render(args.folder, args.out)
            print(args.out)
            return 0
        if args.action == "teach":
            data = teach(args.folder, args.station, [args.x, args.y, args.yaw])
        else:
            snap = _Snapshot(args.folder)
            data = snap.data
            if args.action == "init" and (not snap.path.exists() or snap.upgraded):
                snap.save(data)
            elif args.action == "import":
                updated = snap.validate(json.loads(args.src.read_text(encoding="utf-8")))
                if updated.get("candidate_only") or "atlas" in updated:
                    raise ValueError("候选图仅供复核，请用 --lab draft --edits 校验")
                if not updated["stations"] and not any(z["polygon"] for z in updated["zones"].values()):
                    raise ValueError("空白标注不能导入，请用 init 初始化")
                if updated.get("updated_at") != data.get("updated_at"):
                    raise ValueError("标注已更新，请重新生成编辑页")
                data = snap.save(updated)
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, OverflowError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
