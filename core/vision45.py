"""R1 detection contract plus numeric overlap diagnostics, no change to tracking."""

from __future__ import annotations

import numpy as np
from follow.vision import Person, Vision
from identity43 import overlap
from camera62 import CLASSES


def observe(boxes, conf, features, masks):
    if len(boxes) < 2:
        return None
    info = dict(
        count=len(boxes),
        raw=[dict(box=list(map(int, b)), confidence=round(float(k), 4)) for b, k in zip(boxes, conf)],
        duplicate_like=False,
    )
    if len(boxes) != 2:
        return info
    a, b = boxes
    box_iou = overlap(a, b)

    def area(r):
        return max(0, r[2] - r[0]) * max(0, r[3] - r[1])

    inter = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    coverage = inter / max(1, min(area(a), area(b)))
    x, y, u, v = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
    m, n = (q[y:v, x:u] > 0 for q in masks)
    joint = int(np.count_nonzero(m & n))
    s0, s1 = int(np.count_nonzero(m)), int(np.count_nonzero(n))
    mi = joint / max(1, s0 + s1 - joint)
    mc = joint / max(1, min(s0, s1))
    cos = float(features[0] @ features[1])
    # Evidence tag only. Never merge two tracks or change the lock here.
    info.update(
        box_iou=round(box_iou, 4),
        box_smaller_covered=round(coverage, 4),
        mask_iou=round(mi, 4),
        mask_smaller_covered=round(mc, 4),
        pair_cos=round(cos, 5),
        duplicate_like=bool(
            coverage >= 0.90 and box_iou >= 0.55 and mi >= 0.65 and mc >= 0.90 and cos >= 0.80
        ),
    )
    return info


def box_iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def compact_masks85(data, boxes):
    """Transfer native mask rectangles together. Verify all foreground survived."""
    import torch

    total=data.numel()*data.element_size()
    if (data.dtype!=torch.uint8 or data.ndim!=3 or not len(data)
            or np.shape(boxes)!=(len(data),4) or not np.isfinite(boxes).all()):
        return data.cpu().numpy(),total
    n,h,w=data.shape
    bounds=np.clip(boxes,0,[w,h,w,h])
    bounds[:,:2]=np.floor(bounds[:,:2])
    bounds[:,2:]=np.ceil(bounds[:,2:])
    rects=bounds.astype(int).tolist()
    if any(l>=r or t>=b for l,t,r,b in rects):
        return data.cpu().numpy(),total
    size=sum((r-l)*(b-t) for l,t,r,b in rects)
    if size*2>=total:
        return data.cpu().numpy(),total
    # Each slice comes from a distinct mask. A nonzero count mismatch
    # indicates a different cropping convention: fall back to the full data.
    nonzero=data.count_nonzero()
    packed=data.new_empty(size)
    pos=0
    for i,(l,t,r,b) in enumerate(rects):
        end=pos+(b-t)*(r-l)
        packed[pos:end].view(b-t,r-l).copy_(data[i,t:b,l:r])
        pos=end
    pixels=packed.cpu().numpy()
    if np.count_nonzero(pixels)!=nonzero.item():
        return data.cpu().numpy(),size+total
    masks=np.zeros((n,h,w),np.uint8)
    pos=0
    for i,(l,t,r,b) in enumerate(rects):
        end=pos+(b-t)*(r-l)
        masks[i,t:b,l:r]=pixels[pos:end].reshape(b-t,r-l)
        pos=end
    return masks,size


def route_reuse(previous, frame, boxes, every):
    """Borrow only an isolated one-to-one crop embedding on consecutive visit scans."""
    if previous is None or every<=1:
        return {}
    (task,seq,stamp),old,_,ages=previous
    if (frame[:2]!=(task,seq+1) or not 35_000_000<=frame[2]-stamp<=200_000_000):
        return {}
    matches={}
    for i,box in enumerate(boxes):
        candidates=[j for j,b in enumerate(old) if box_iou(box,b)>=.50]
        if len(candidates)!=1:
            continue
        j=candidates[0]
        if ages[j]+1>=min(every,3) or box_iou(box,old[j])<.75:
            continue
        if any(k!=i and box_iou(old[j],b)>=.50 for k,b in enumerate(boxes)):
            continue
        matches[i]=j
    return matches


class Vision45(Vision):
    overlap_review = None
    scene_features = None
    scene_masks39 = ()
    segments = None

    def detect63(self, bgr, imgsz):
        """Only the detector can run ahead. Copy results back before the next prediction."""
        import time

        t_yolo = time.perf_counter()
        result = self.model.predict(
            bgr,
            verbose=False,
            device=self.device,
            imgsz=self.cfg["imgsz"] if imgsz is None else imgsz,
            classes=getattr(self, "detector_classes", CLASSES),
            conf=self.cfg["min_conf"],
            retina_masks=True,
        )[0]
        elapsed = round(1000 * (time.perf_counter() - t_yolo), 3)
        raw = result.boxes.cpu().numpy()
        h, w = bgr.shape[:2]
        transfer=()
        if result.masks is None:
            masks=[]
        elif getattr(self,"compact_masks85",False) and result.masks.data.is_cuda:
            data=result.masks.data
            start=time.perf_counter()
            masks,volume=compact_masks85(data,raw.xyxy)
            transfer=(dict(full_bytes=masks.nbytes,sent_bytes=volume,
                           ms=round(1000*(time.perf_counter()-start),3)),)
        else:
            masks=result.masks.data.cpu().numpy()
        if len(masks) != len(raw) or (len(masks) and tuple(masks.shape[1:]) != (h, w)):
            raise ValueError("YOLO masks must have the same size and ordering as input detections")
        return bgr, imgsz, raw, masks, result.names, elapsed, *transfer

    def __call__(self, bgr, on_segments=None, imgsz=None, *, force_reid=False, detected63=None,
                 station_query=False, route_frame=None):
        import time
        if detected63 is None:
            detected63 = self.detect63(bgr, imgsz)
        source, size, raw, masks, names, self.last_yolo_ms, *transfer = detected63
        if source is not bgr or size != imgsz:
            raise ValueError("MIXED_IMAGE63")
        self.last_transfer85=transfer[0] if transfer else None
        # Consume boxes from the selected frame only, never a speculative GPU result.
        mission = getattr(self, "mission_label", None)
        route_cache=getattr(self,"_route_cache",None)
        self._route_cache=None
        self.last_route_reused=0
        if mission:
            indices = [i for i,cls in enumerate(raw.cls)
                       if (int(cls)!=0 if mission=="object" else names[int(cls)]==mission)]
            self.mission_masks = [masks[i] for i in indices]
            self.mission_boxes = [
                dict(box=list(map(int,raw.xyxy[i])),confidence=round(float(raw.conf[i]),4),
                     category=names[int(raw.cls[i])]) for i in indices
            ]
            if mission != "person":
                # A non-person target never enters the tracking/identity pipeline,
                # even if a detector backend returns an extra class.
                self.n_detected = 0
                self.mission_people = []
                self.mission_person_info = []
                self.segments = self.scene_masks39 = ()
                self.tracking_error66 = self.overlap_review = self.scene_features = self.single_raw64 = None
                self.last_reid_ms = self.last_mot_ms = 0.
                if on_segments is not None:
                    on_segments(())
                return []
        h, w = bgr.shape[:2]
        # One forward pass. Keep masks from this exact frame. Re-index only people
        # before feature extraction so an object can never become a Qwen candidate.
        self.segments = [
            (str(names[int(cls)]), masks[i])
            for i, (cls, score) in enumerate(zip(raw.cls, raw.conf))
            if score >= 0.40 and (not mission or int(cls) in CLASSES)
        ]
        if on_segments is not None:
            on_segments(tuple(self.segments))
        only_person = raw.cls == 0
        dets = raw[only_person] if len(raw) else raw
        self.n_detected = len(dets)
        # Reuse chair masks from the same segmentation pass. A seated person
        # may overlap a chair, so this is evidence of ambiguity, never a veto.
        chairs = [(raw.xyxy[i],masks[i]) for i in np.flatnonzero((raw.cls==56)&(raw.conf>=.40))
                  ] if mission and self.n_detected else []
        masks = [masks[i] for i in np.flatnonzero(only_person)]
        if mission:
            self.mission_people = [(None,mask) for mask in masks]
        boxes, features = [], np.empty((len(dets), 257), dtype=np.float32)
        # ReID decimation: reuse the previous feature for a box that is still a
        # strong IoU match, so the OpenVINO encoder does not run every frame.
        reid_every = max(1, int(self.cfg.get("reid_every", 1)))
        frame_no = getattr(self, "_reid_frame", 0)
        prev_boxes = getattr(self, "_prev_boxes", None)
        prev_feat = getattr(self, "_prev_feat", None)
        do_encode = (
            force_reid or frame_no % reid_every == 0
            or not len(dets)
            or prev_boxes is None
            or len(prev_boxes) != len(dets)
        )
        t_reid = time.perf_counter()
        for i, box in enumerate(dets.xyxy):
            x1, y1, x2, y2 = np.rint(box).astype(int).clip([0, 0, 1, 1], [w - 1, h - 1, w, h]).tolist()
            if x2 <= x1 or y2 <= y1:
                raise ValueError("Empty person box")
            boxes.append((x1, y1, x2, y2))
        if mission:
            self.mission_person_info = [dict(box=list(b),confidence=float(score))
                                        for b,score in zip(boxes,dets.conf)]
            for info,mask in zip(self.mission_person_info,masks):
                l,t,r,b=info["box"]
                for (x,y,u,v),chair in chairs:
                    if x>=r or y>=b or u<=l or v<=t:
                        continue
                    region=mask[t:b,l:r]
                    fraction=np.count_nonzero(np.logical_and(region,chair[t:b,l:r]))/max(1,np.count_nonzero(region))
                    if fraction>=.10:
                        info["chair_overlap"]=max(info.get("chair_overlap",0.),round(fraction,3))
            if station_query:
                # Stationary startup only. The registration worker needs the
                # actual person exclusions, not identities or optical flow.
                self.tracking_error66=self.overlap_review=self.scene_features=self.single_raw64=None
                self.last_reid_ms=self.last_mot_ms=0.
                self.scene_masks39=()
                return []
        # Never lend the same cached appearance to two current detections.
        reuse = {}
        if route_frame is not None:
            cached=route_reuse(None if force_reid else route_cache,route_frame,boxes,reid_every)
            self.last_route_reused=len(cached)
            if cached:
                prev_feat=route_cache[2]
        elif not do_encode:
            for i, box in enumerate(boxes):
                matches = [j for j, prev in enumerate(prev_boxes) if box_iou(box, prev) >= .5]
                for j in matches:
                    reuse[j] = i if j not in reuse and len(matches) == 1 else None
            cached = {i: j for j, i in reuse.items() if i is not None}
        else:
            cached = {}
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            features[i, 0] = i
            if i in cached:
                features[i, 1:] = prev_feat[cached[i]]
            else:
                features[i, 1:] = self.encoder(bgr[y1:y2, x1:x2])
        self.last_reid_ms = round(1000 * (time.perf_counter() - t_reid), 3)
        self._reid_frame = frame_no + 1
        if route_frame is not None:
            ages=[route_cache[3][cached[i]]+1 if i in cached else 0 for i in range(len(boxes))]
            self._route_cache=(route_frame,boxes,features[:,1:].copy(),ages)
        elif do_encode:
            self._prev_boxes = boxes.copy()
            self._prev_feat = features[:, 1:].copy()
        self.scene_masks39 = tuple(masks) if len(masks) > 1 else ()
        self.overlap_review = observe(boxes, dets.conf, features[:, 1:], masks)
        self.single_raw64 = (dict(box=list(boxes[0]), confidence=float(dets.conf[0]))
                             if len(boxes) == 1 else None)
        self.scene_features = features[:, 1:].copy() if self.overlap_review else None
        # Advance the tracker on empty frames too, so lost tracks actually age out.
        t_mot = time.perf_counter()
        tracks = self.tracks66(dets, bgr, features)
        self.last_mot_ms = round(1000 * (time.perf_counter() - t_mot), 3)
        persons = []
        for row in tracks:
            idx = int(row[-1])
            if mission:
                self.mission_people[idx] = (int(row[4]),masks[idx])
            if self.overlap_review is not None:
                self.overlap_review["raw"][idx]["track_id"] = int(row[4])
            # Use the current segmentation's measured box, never a predicted mask.
            persons.append(
                Person(
                    int(row[4]),
                    boxes[idx],
                    float(dets.conf[idx]),
                    features[idx, 1:].copy(),
                    masks[idx].astype(bool),
                )
            )
        return persons

    def tracks66(self, dets, bgr, features):
        self.tracking_error66 = None
        try:
            return self.mot.update(dets, bgr, features)
        except np.linalg.LinAlgError as exc:
            from host43 import exception_site
            # An update may have touched several tracks before failing. Do
            # not use any of them or reset the global ID allocator. New
            # IDs must go through the normal identity recovery procedure.
            self.tracking_error66 = exception_site(exc, None)
            self.mot.tracked_stracks.clear()
            self.mot.lost_stracks.clear()
            self.mot.gmc.reset_params()
            self._prev_boxes = self._prev_feat = self.single_raw64 = None
            self._route_cache = None
            return []
