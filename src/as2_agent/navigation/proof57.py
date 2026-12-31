"""Extra actuator packet contract. Standard library only in the SDK process."""

from limits6 import number, MAX_V, horizon46
from as2_agent.navigation.tune63 import follow_speed, STATION_DRIVE_W_RAD_S, OBJECT_DRIVE_W_RAD_S, APPROACH_CURVATURE
import math
from as2_agent.navigation.tune63 import SIDE_SPEED, SIDE_PROBE, LOST_SCAN_W, TARGET_CONF
from as2_agent.navigation.tune63 import BYPASS_LIMIT, BYPASS_PROBE, BYPASS_SPEED, NARROW_WIDTH, narrow_proof, station_speed
from as2_agent.navigation.tune63 import REVERSE_DISTANCE, REVERSE_PROBE, reverse_vx, reverse_reach


def tail_span58(need):
    """Body half-length plus requested sweep and interpolation allowance, in metres."""
    return 0.40 + need + 0.009


def tail_extent58(need):
    return math.ceil(tail_span58(need) / 0.05)


def tail_coverage58(trail):
    """Only isolated gaps surrounded by supported cells inside the checked strip."""
    holes = trail.get("isolated58", [])
    gap = trail.get("gap_m")
    if not isinstance(holes, list) or not number(gap) or not 0 <= gap <= 0.125:
        return False
    need = trail.get("required_m")
    if not number(need) or not 0.04 <= need <= REVERSE_PROBE:
        return False
    extent = tail_extent58(need)
    if trail.get("covered") != (extent - 7) * 11 - len(holes) or bool(holes) != (gap > 0.075):
        return False
    seen = set()
    for cell in holes:
        if not isinstance(cell, list) or len(cell) != 2 or any(type(v) is not int for v in cell):
            return False
        forward, side = cell
        if not (-extent < forward < -8 and abs(side) < 5):
            return False
        if any(abs(forward - axis) <= 1 and abs(side - offset) <= 1 for axis, offset in seen):
            return False
        seen.add((forward, side))
    return True


def peripheral_boxes63(raw, tid, count):
    """Only small untracked edge detections can accompany a locked retreat."""
    if (type(count) is not int or count < 2 or not isinstance(raw, list)
            or len(raw) != count or not all(isinstance(d, dict) for d in raw)):
        return False
    targets = [d for d in raw if d.get("track_id") == tid]
    if len(targets) != 1:
        return False
    for det in raw:
        box = det.get("box")
        if (not isinstance(box, list) or len(box) != 4 or not all(map(number, box))
                or not 0 <= box[0] < box[2] <= 1920 or not 0 <= box[1] < box[3] <= 1080
                or not number(det.get("confidence")) or not 0 < det["confidence"] <= 1):
            return False
    target = targets[0]
    if target["confidence"] < TARGET_CONF:
        return False
    x, y, right, bottom = target["box"]
    w, h = right-x, bottom-y
    for det in raw:
        if det is target:
            continue
        a, b, c, d = det["box"]
        if (det.get("track_id") is not None or det["confidence"] >= TARGET_CONF
                or d-b > .25*h or (d-b)*(c-a) > .15*w*h
                or (a < right - .10*w and c > x + .10*w)):
            return False
    return True


def weak_search_boxes(raw, count):
    """Small, low-confidence detections can never authorize forward travel."""
    if type(count) is not int or not 1 <= count <= 6 or not isinstance(raw, list) or len(raw) != count:
        return False
    for d in raw:
        b = d.get("box") if isinstance(d, dict) else None
        if (not isinstance(b, list) or len(b) != 4 or not all(map(number, b))
                or not number(d.get("confidence")) or not 0 < d["confidence"] < TARGET_CONF
                or not (0 <= b[0] < b[2] <= 1920 and 0 <= b[1] < b[3] <= 1080)
                or b[2]-b[0] > 160 or b[3]-b[1] > 160):
            return False
    return True


def tiny_other64(candidate, target):
    """Evidence for continuing a locked search retreat only."""
    if not isinstance(candidate, dict):
        return False
    b = candidate.get("box")
    return (type(candidate.get("id")) is int and candidate["id"] > 0 and candidate["id"] != target
            and candidate.get("gate") in ("SHORT_BOX", "ELIGIBLE")
            and number(candidate.get("confidence")) and 0 < candidate["confidence"] <= 1
            and number(candidate.get("recent_cos")) and -1.001 <= candidate["recent_cos"] <= .20
            and isinstance(b, list) and len(b) == 4 and all(map(number, b))
            and 0 <= b[0] < b[2] <= 1920 and 540 <= b[1] < b[3] <= 1080
            and b[2]-b[0] <= 100 and b[3]-b[1] < 90)


CENTER_CAUSES = {"SPARSE", "LOW_COVERAGE", "TARGET_EDGE", "RANGE_UNCERTAIN"}


def center_identity(identity, count):
    return type(count) is int and (
        (identity == "SINGLE" and count == 1) or (identity == "DISTINCT" and count >= 2))


def center_command(initial, bearing, turned):
    if (not all(number(v) for v in (initial, bearing, turned))
            or not 35 <= abs(initial) <= 65 or not 35 <= abs(bearing) <= 65
            or initial * bearing <= 0 or abs(turned) >= math.radians(abs(initial))):
        return None
    return [0., 0., math.copysign(.20, bearing)]


def probe_centres(cmd,reach):
    v,lateral,w = cmd
    for j in range(7):
        travel = j*reach/6
        if lateral:
            yield 0.,math.copysign(travel,lateral)
        elif v and w:
            angle = w*travel/abs(v)
            yield v/w*math.sin(angle),v/w*(1-math.cos(angle))
        else:
            yield math.copysign(travel,v) if v else 0.,0.


def pedestrian_conflict(people, cmd, reach=BYPASS_PROBE):
    """Check the next probe, including the rotating corners and predicted crossings."""
    centres = list(probe_centres(cmd,reach))
    for tid, x, y, vx, vy in people:
        # Sweep the circumscribed rectangle radius along each previewed arc.
        # Check stationary and moving occupants, including a person stopping early.
        for i in range(13):
            t = i*.1
            px, py = x+vx*t, y+vy*t
            for cx,cy in centres:
                if math.hypot(px-cx,py-cy) <= .84 + .05*math.hypot(vx,vy):
                    return tid
    return None


def measured_copy(sample,tracks):
    """Project a second observation of one torso using its measured velocity."""
    if (not isinstance(sample,list) or len(sample)!=5 or type(sample[0]) is not int
            or not all(map(number,sample[1:]))):
        return None
    tid,x,y,mask_iou,point_iou = sample
    if not (.80<=mask_iou<=1 and .80<=point_iou<=1 and x>.54 and math.hypot(x,y)<=8):
        return None
    matches = [t for t in tracks if math.hypot(x-t[1],y-t[2])<=.08]
    if len(matches)!=1 or matches[0][0]!=tid:
        return None
    return [tid,x,y,*matches[0][3:]]


# Active-mission pedestrian evidence only. Object selection uses its own scores.
PERSON_REVIEW_MIN = .30
PERSON_TRACK_MIN = .70


def weak_person_score(score):
    return number(score) and 0 <= score < PERSON_REVIEW_MIN


def weak_conflict(samples,cmd,reach=BYPASS_PROBE):
    """A weak label alone has no veto. Test any measured position on the actual arc."""
    measured = ([s[0],s[2],s[3],0.,0.] for s in samples if len(s)==4)
    return pedestrian_conflict(measured,cmd,reach)


def tiny_box(box):
    return (isinstance(box,list) and len(box)==4 and all(map(number,box))
            and 3<box[0]<box[2]<1917 and 3<box[1]<box[3]<1077
            and box[2]-box[0]<=90 and box[3]-box[1]<90)


def side_observation_reason(sample,stamp,*,station=False):
    """Check current evidence independently of the planned direction."""
    if not isinstance(sample,dict):
        return "BAD_SAMPLE"
    side,lo,hi,conf = (sample.get(k) for k in ("side","lo","hi","confidence"))
    scans = sample.get("scans")
    tiny="small_box" in sample
    raw=sample.get("route85",False)
    if type(raw) is not bool or (raw and (not station or tiny or "radii" in sample)):
        return "BAD_SAMPLE"
    if "near_bound85" in sample:
        if not raw or not number(sample["near_bound85"]):
            return "BAD_SAMPLE"
        if sample["near_bound85"]<=1.:
            return "SIDE_NEAR"
    if tiny and (not station or not tiny_box(sample["small_box"])):
        return "BAD_SAMPLE"
    if not number(conf) or not PERSON_REVIEW_MIN<=conf<=1.:
        return "SIDE_HISTORY"
    central=station and (conf<PERSON_TRACK_MIN or tiny)
    if raw:
        central="torso_min85" in sample
    if (type(side) is not int or side not in (-1,1)
            or not number(lo) or not number(hi)
            or not (-90 if central else 10)<=lo<hi<=90
            or not isinstance(scans,list) or len(scans)!=3):
        return "SIDE_HISTORY"
    for s in scans:
        if (not isinstance(s,list) or len(s)!=3 or type(s[0]) is not int
                or not number(s[1]) or s[1]<=0 or type(s[2]) is not int or s[2]<3):
            return "SIDE_COVERAGE"
    if scans[-1][0]!=stamp:
        return "SIDE_STALE"
    if "torso_min85" in sample:
        ranges=sample["torso_min85"]
        if (not station or not isinstance(ranges,list) or len(ranges)!=2
                or not all(number(x) and 0<x<8. for x in ranges)):
            return "NO_TORSO_RANGE"
        if min(ranges)<2.:
            return "TORSO_NEAR"
        if min(s[1] for s in scans)<2.:
            return "SIDE_NEAR"
    if tiny and (conf<PERSON_TRACK_MIN or min(s[1] for s in scans)<2.):
        return "SIDE_NEAR"
    if conf>=PERSON_TRACK_MIN and not raw:
        # A high-confidence sparse side track still needs its own measured
        # angular history, aligned to all three depth profiles.
        track = sample.get("bearings")
        if (type(sample.get("track")) is not int or sample["track"]<=0
                or not isinstance(track,list) or len(track)!=3
                or any(not isinstance(a,list) or len(a)!=2 or a[0]!=s[0]
                       or not number(a[1]) or not lo<=side*a[1]<=hi
                       for a,s in zip(track,scans))):
            return "SIDE_HISTORY"
        if max(a[1] for a in track)-min(a[1] for a in track)>2.:
            return "SIDE_INWARD"
    for a,b in zip(scans,scans[1:]):
        dt = (b[0]-a[0])*1e-9
        if not .035<=dt<=.20:
            return "SIDE_STALE"
        if not raw and a[1]-b[1]>.04+.25*dt:
            return "SIDE_CLOSING"
    if min(s[1] for s in scans)<=1.0:
        return "SIDE_NEAR"
    return None


def side_review_reason(sample,stamp,cmd,reach=BYPASS_PROBE,*,station=False):
    """Recheck the sector against this command, without assuming an ID or velocity."""
    reason = side_observation_reason(sample,stamp,station=station)
    if reason:
        return reason
    side,lo,hi = sample["side"],sample["lo"],sample["hi"]
    radius = min(s[1] for s in sample["scans"])
    if sample.get("route85"):
        # Whole, unmasked side sector. There is no person velocity here.
        # Reserve the worst observed approach over the same 1.2 s horizon
        # as pedestrian_conflict, then test this command's actual arc.
        scans=sample["scans"]
        closing=max([0.]+[(a[1]-b[1])/((b[0]-a[0])*1e-9)
                          for a,b in zip(scans,scans[1:])])
        radius=min(radius,sample.get("near_bound85",radius))-1.2*closing
        if radius<=1.:
            return "SIDE_CLOSING"
    radii=sample.get("radii")
    if "radii" in sample and (not station or lo<10 or not isinstance(radii,list)
            or not radii or 3*len(radii)!=hi-lo or not all(map(number,radii))
            or min(radii)!=radius):
        return "BAD_PROFILE"
    # Lower bound on distance to every possible point in the observed sector.
    # Probe the same arc as pedestrian_conflict, including both endpoints.
    if not (cmd[0] or cmd[1]) and not (station and cmd[2] and reach==0):
        return "BAD_COMMAND"
    for cx,cy in probe_centres(cmd,reach):
        x,y = cx-.276663160,side*cy
        if _sector_near(x,y,lo,hi,radius):
            # Keep every ray and its actual direction. Spread each minimum
            # by another half bin, never across the whole field of view.
            if radii is None or any(_sector_near(x,y,max(lo,lo+3*j-1.5),min(hi,lo+3*j+4.5),d)
                                    for j,d in enumerate(radii)):
                return "SIDE_NEAR"
    return None


def _sector_near(x,y,lo,hi,radius):
    a,b=math.radians(lo),math.radians(hi)
    theta=max(a,min(b,math.atan2(y,x)))
    projection=max(x*math.cos(t)+y*math.sin(t) for t in (theta,a,b))
    return radius**2+x*x+y*y-2*radius*projection <= (.84+.18+.03)**2


def mission_clear(q, cmd, max_forward=MAX_V):
    """Bind clearance to this scan and to the active mission's sensor source."""
    evidence = q.get("mission80")
    if (not isinstance(evidence,dict) or evidence.get("seq") != q.get("seq")
            or evidence.get("stamp") != q.get("stamp") or evidence.get("task") != q.get("task")
            or type(q.get("detectors")) is not int):
        return False
    lidar = q.get("obstacle_source") == "LIDAR"
    if lidar:
        scan = evidence.get("lidar85")
        if (not isinstance(scan,dict) or scan.get("stamp") != q.get("stamp")
                or type(scan.get("stamp")) is not int or scan["stamp"] <= 0
                or scan.get("policy") != "CONFIRMED_ONLY"
                or type(scan.get("confirmed_cells")) is not int or scan["confirmed_cells"] < 0
                or q["detectors"] < 0
                or any(k in evidence for k in ("people","copies","sectors","weak"))):
            return False
        if evidence.get("mode")=="scan":
            return (q.get("kind")=="SCAN" and q.get("reach")==0 and "point85" not in evidence
                    and cmd[:2]==[0.,0.] and abs(cmd[2]) in (.14,.18,.20,.22,LOST_SCAN_W))
    elif ("lidar85" in evidence or not isinstance(evidence.get("people"),list)
            or not isinstance(evidence.get("copies",[]),list)
            or not isinstance(evidence.get("sectors",[]),list)
            or not isinstance(evidence.get("weak",[]),list)
            or len(evidence["people"])+len(evidence.get("copies",[]))
                +len(evidence.get("sectors",[]))+len(evidence.get("weak",[])) != q["detectors"]):
        return False
    weak = evidence.get("weak",[])
    indices = set()
    for sample in weak:
        if (not isinstance(sample,list) or len(sample) not in (2,4)
                or type(sample[0]) is not int or not 0<=sample[0]<q["detectors"]
                or sample[0] in indices or not weak_person_score(sample[1])
                or not all(map(number,sample[2:]))):
            return False
        indices.add(sample[0])
    tracks = evidence.get("people",[])
    seen = set()
    for row in tracks:
        if (not isinstance(row,list) or len(row)!=5 or type(row[0]) is not int or row[0]<=0
                or row[0] in seen or not all(map(number,row[1:])) or row[1]<=.54
                or math.hypot(*row[1:3])>8 or math.hypot(*row[3:])>4):
            return False
        seen.add(row[0])
    copies = []
    for sample in evidence.get("copies",[]):
        obs = measured_copy(sample,tracks)
        if obs is None:
            return False
        copies.append(obs)
    reach = BYPASS_PROBE
    point=evidence.get("point85")
    if "point85" in evidence:
        position=q.get("position")
        if (evidence.get("mode") not in ("approach","backup","sidestep","station") or evidence.get("standoff")!=0.
                or not isinstance(point,list) or len(point)!=2 or not all(map(number,point))
                or not isinstance(position,list) or len(position)!=2 or not all(map(number,position))
                or not number(evidence.get("range_m"))
                or not .10<evidence["range_m"]<=2.951
                or abs(math.dist(position,point)-evidence["range_m"])>1e-6):
            return False
    if evidence.get("mode") in ("approach","backup","sidestep"):
        gap = evidence.get("range_m")
        goal = evidence.get("standoff")
        mode = evidence["mode"]
        reach = q.get("reach")
        if (not number(gap) or not number(goal) or (point is None and goal not in (1.10,1.40))
                or not goal+.055 < gap <= 8
                or not number(reach) or q.get("kind")!=mode.upper()):
            return False
        if mode=="approach":
            if point is not None and not number(q.get("width")):
                return False
            cap=(station_speed(gap,q["width"],max_forward) if point is not None else follow_speed(goal,gap,MAX_V))
            turn_cap = STATION_DRIVE_W_RAD_S if point is not None else OBJECT_DRIVE_W_RAD_S
            if (not 0<cmd[0]<=cap+1e-7 or cmd[1]!=0.
                    or abs(cmd[2])>min(turn_cap,APPROACH_CURVATURE*cmd[0])+1e-7
                    or reach!=horizon46(cmd[0],goal,gap)):
                return False
        elif mode=="backup":
            if not (cmd[0]<0 and cmd[1:]==[0.,0.] and 0<reach<=REVERSE_PROBE):
                return False
        elif not (cmd[0]==cmd[2]==0 and abs(cmd[1])==SIDE_SPEED and reach==SIDE_PROBE):
            return False
    elif evidence.get("mode")=="station" and q.get("kind")=="SCAN":
        if cmd[:2]!=[0.,0.] or q.get("reach")!=0:
            return False
        if point is not None:
            if not number(q.get("heading")) or not number(q.get("width")) or q["width"]<.55:
                return False
            angle=math.atan2(point[1]-position[1],point[0]-position[0])
            error=math.remainder(angle-q["heading"],math.tau)
            if abs(error)<=.80 or cmd[2]!=math.copysign(.30,error):
                return False
        elif abs(cmd[2]) not in (.18,.20):
            return False
        reach=0.
    elif evidence.get("mode") not in ("station","view") or cmd != [BYPASS_SPEED,0.,0.]:
        return False
    station=evidence.get("mode")=="station" or point is not None
    if lidar:
        return True
    return (all(side_review_reason(s,q["stamp"],cmd,reach,station=station) is None for s in evidence.get("sectors",[]))
            and weak_conflict(weak,cmd,reach) is None
            and pedestrian_conflict(tracks+copies,cmd,reach) is None)


def checked57(p, auto_search, max_forward=MAX_V):
    q = p.get("proof57")
    mode = p.get("action57")
    cmd = p.get("cmd")
    if not (
        isinstance(q, dict)
        and mode in ("SCAN", "CENTER", "ALIGN", "VIEWPOINT", "BACKUP", "SIDESTEP", "BYPASS","APPROACH")
        and p.get("valid") is True
        and p.get("why") == mode + "57"
        and p.get("route") == "CHECKED57"
        and all(
            type(p.get(k)) is int and p[k] > 0 and q.get(k) == p[k]
            for k in ("task", "stamp", "seq")
        )
        and q.get("kind") == mode
        and q.get("clear") is True
        and "track" in p
        and q.get("track") == p["track"]
        and all(number(p.get(k)) for k in ("goal", "gap_ms", "reach", "t"))
        and 0 <= p["gap_ms"] <= 50
        and 0.86 <= p["goal"] <= 3.0
        and p.get("close24") is (p["goal"] < 1.5)
        and p.get("sweep17") == "CLEAR"
        and type(cmd) is list
        and len(cmd) == 3
        and all(number(v) for v in cmd)
        and (mode == "SIDESTEP" or cmd[1] == 0)
        and p.get("checked") == q.get("cmd") == cmd
        and q.get("reach") == p["reach"]
        and number(q.get("width"))
        and NARROW_WIDTH <= q["width"] <= 1
        and number(q.get("heading"))
        and isinstance(q.get("position"), list)
        and len(q["position"]) == 2
        and all(map(number, q["position"]))
        and not any(
            k in p for k in ("trial37", "pivot46", "yaw44", "search43", "corridor38")
        )
    ):
        return False
    if q["width"] < .42 or any(k in q for k in ("envelope68","opening68","curvature68","route_width_m")):
        station = (mode == "APPROACH" and q.get("obstacle_source") == "LIDAR"
                   and isinstance(q.get("mission80"),dict) and "point85" in q["mission80"]
                   and number(q.get("route_width_m")) and q["width"] <= q["route_width_m"] <= 1.)
        if (mode != "BYPASS" and not station) or not narrow_proof(q,cmd,tracking=station):
            return False
    lost_reverse = mode == "BACKUP" and q.get("lost_retreat63") is True
    center_reverse = q.get("center_retreat") is True
    if "center_retreat" in q and not (
            center_reverse and mode == "BACKUP" and auto_search and not lost_reverse
            and "continuation63" not in q and isinstance(q.get("trail58"),dict)
            and q.get("state") == "TRACK" and center_identity(q.get("identity"),q.get("detectors"))
            and q.get("cause") in ("TARGET_EDGE","LOW_COVERAGE","SPARSE")
            and center_command(q.get("initial_deg"),q.get("bearing_deg"),q.get("turned_rad"))):
        return False
    if (("review_retreat_m63" in q or "review_boxes63" in q)
            and not (lost_reverse and q.get("state") == "REVIEW")):
        return False
    if "lost_target63" in q and (not lost_reverse or (q["lost_target63"] is not None
            and (type(q["lost_target63"]) is not int or q["lost_target63"] <= 0))):
        return False
    carry = q.get("continuation63")
    mission = q.get("mission80")
    if q.get("obstacle_source")=="LIDAR" and not isinstance(mission,dict):
        return False
    if mode=="APPROACH" or (mode in ("BACKUP","SIDESTEP") and mission is not None):
        if not (auto_search and q.get("state")==q.get("identity")=="LOST"
                and p["track"] is None and carry is None and not lost_reverse and not center_reverse
                and isinstance(mission,dict) and mission.get("mode")==mode.lower()
                and mission_clear(q,cmd,max_forward) and p.get("distance")==mission.get("range_m")):
            return False
        if mode=="APPROACH":
            return q.get("trail58") is None and q.get("leg_seq") is None
        if mode=="BACKUP" and not isinstance(q.get("trail58"),dict):
            return False
    elif carry is not None:
        if (mode != "BACKUP" or lost_reverse or not isinstance(carry, dict)
                or not isinstance(q.get("trail58"), dict)
                or q["trail58"].get("locked63") is not True
                or type(carry.get("target")) is not int or carry["target"] <= 0
                or "owner" not in carry or carry["owner"] not in (None, carry["target"])
                or (carry["owner"] is None and not auto_search)
                or p["track"] not in (None, carry["target"])
                or q.get("detectors") not in (0, 1)):
            return False
        if "other64" in carry and not (
                q.get("state") == "LOST" and q["detectors"] == 1
                and carry["owner"] is None and p["track"] is None
                and tiny_other64(carry["other64"], carry["target"])):
            return False
        if q.get("state") == "TRACK":
            if p["track"] != carry["target"] or q.get("identity") not in ("SINGLE", "DISTINCT"):
                return False
        elif q.get("state") not in ("LOST", "CONFIRM", "REBOUND") or q.get("identity") != q["state"]:
            return False
    elif lost_reverse:
        empty = q.get("state") == "LOST" and q.get("detectors") == 0
        weak = (q.get("state") == "LOST" and type(q.get("lost_target63")) is int
                and weak_search_boxes(q.get("weak_boxes63"), q.get("detectors")))
        single = q.get("detectors") == 1 and "review_boxes63" not in q
        review = (q.get("state") == "REVIEW"
                  and type(q.get("lost_target63")) is int and number(q.get("review_retreat_m63"))
                  and q["review_retreat_m63"] > p["goal"] + .10
                  and (single or (isinstance(q.get("trail58"), dict)
                       and q["trail58"].get("locked63") is True
                       and peripheral_boxes63(q.get("review_boxes63"), q["lost_target63"],
                                              q.get("detectors")))))
        if not (auto_search and q.get("identity") == q.get("state")
                and (empty or weak or review) and isinstance(q.get("trail58"), dict)):
            return False
        # A tracking leg keeps its original owner while the same person is
        # under review. A new search leg must always start without a track.
        if p["track"] is not None and not (review and type(p["track"]) is int
                and p["track"] == q["lost_target63"] and q["trail58"].get("locked63") is True):
            return False
    elif mode in ("SCAN", "VIEWPOINT", "BYPASS"):
        if not (
            auto_search
            and p["track"] is None
            and q.get("state")
            in (
                "WAIT",
                "LOST",
                "REVIEW",
                "PARTIAL",
                "NO_MATCH",
                "RESELECT",
                "UNCERTAIN",
            )
        ):
            return False
    elif not (
        type(p["track"]) is int
        and p["track"] > 0
        and q.get("identity") in ("SINGLE", "DISTINCT")
        and q.get("state") == "TRACK"
    ):
        return False
    if mode == "BYPASS":
        if "mission80" in q:
            allowed = (isinstance(mission,dict) and mission.get("mode") in ("station","view")
                       and mission_clear(q,cmd))
        else:
            allowed = q.get("detectors") == 0 and cmd == [BYPASS_SPEED,0.,0.]
        return (q["state"] == "LOST" and allowed and p["reach"] == BYPASS_PROBE
                and type(q.get("leg_seq")) is int and 0 < q["leg_seq"] < p["seq"]
                and number(q.get("remaining")) and 0 < q["remaining"] <= BYPASS_LIMIT
                and q.get("trail58") is None)
    if mode == "CENTER":
        return bool(auto_search and p["reach"] == 0
                    and center_identity(q.get("identity"), q.get("detectors"))
                    and q.get("cause") in CENTER_CAUSES
                    and cmd == center_command(q.get("initial_deg"), q.get("bearing_deg"),
                                              q.get("turned_rad")))
    if mode == "SCAN":
        speeds = (0.14, 0.18, 0.20, 0.22, LOST_SCAN_W) if q["state"] == "LOST" else (0.18, 0.20, 0.22)
        if "mission80" in q and not mission_clear(q,cmd):
            return False
        return cmd[0] == p["reach"] == 0 and abs(cmd[2]) in speeds
    if mode == "ALIGN":
        a = p.get("align57")
        return bool(
            isinstance(a, dict)
            and type(a.get("ref")) is int
            and 0 < a["ref"] < p["seq"]
            and number(a.get("age"))
            and 0 < a["age"] <= 0.24
            and number(a.get("front"))
            and a["front"] > p["goal"] + 0.1
            and cmd[0] == p["reach"] == 0
            and abs(cmd[2]) == 0.07
        )
    strip = q.get("strip")
    trail = q.get("trail58")
    if mode == "SIDESTEP":
        return bool(
            trail is None and isinstance(strip, dict)
            and strip.get("sign") in (-1, 1)
            and cmd == [0.0, strip["sign"] * SIDE_SPEED, 0.0]
            and strip.get("clear") is True and strip.get("raw_ok58") is True
            and strip.get("stamp58") == p["stamp"] and strip.get("covered") == 51
            and type(strip.get("epoch")) is int and strip["epoch"] > 0
            and type(strip.get("points")) is int and strip["points"] > 0
            and number(strip.get("max_gap")) and 0 <= strip["max_gap"] <= 0.075
            and type(q.get("leg_seq")) is int and 0 < q["leg_seq"] < p["seq"]
            and number(p.get("distance")) and p["distance"] > (mission["standoff"] if mission else p["goal"]) + 0.10
            and p["reach"] == SIDE_PROBE
        )
    if trail is not None:
        if (
            mode != "BACKUP"
            or not isinstance(trail, dict)
            or not isinstance(strip, dict)
            or trail.get("source") != "ONLINE_MAP"
            or trail.get("reason") != "SUPPORTED"
            or any(trail.get(k) != p[k] for k in ("task", "seq", "stamp"))
            or type(trail.get("epoch")) is not int
            or trail["epoch"] < 1
            or not tail_coverage58(trail)
            or trail.get("coverage_seq63") != q.get("leg_seq")
            or trail.get("locked63") is not (q.get("leg_seq") != p["seq"])
            or trail.get("raw_ok") is not True
            or strip.get("raw_ok58") is not True
            or strip.get("stamp58") != p["stamp"]
            or type(strip.get("points")) is not int
            or strip["points"] < 0
            or type(strip.get("clear")) is not bool
            or not number(q.get("remaining"))
            or not max(0.04, min(0.22, q["remaining"] + 0.02)) - 1e-7
            <= trail["required_m"]
            <= REVERSE_PROBE
        ):
            return False
    elif not (
        isinstance(strip, dict)
        and strip.get("clear") is True
        and type(strip.get("points")) is int
        and strip["points"] > 0
        and number(strip.get("max_gap"))
        and 0 <= strip["max_gap"] <= 0.075
    ):
        return False
    if mode == "VIEWPOINT":
        return (
            q.get("detectors") == 0 and cmd == [0.05, 0.0, 0.0] and p["reach"] == 0.24
        )
    return (
        type(q.get("leg_seq")) is int
        and 0 < q["leg_seq"] <= p["seq"]
        and number(q.get("remaining"))
        and 0 < q["remaining"] <= REVERSE_DISTANCE
        and (abs(p["reach"] - reverse_reach(q["remaining"], trail["required_m"])) <= 1e-7
             if trail is not None else p["reach"] == .22 and q["leg_seq"] < p["seq"])
        and cmd == [reverse_vx(q["remaining"], p["reach"]), 0.0, 0.0]
        and (lost_reverse or center_reverse or carry is not None or (number(p.get("distance"))
                              and p["distance"] > (mission["standoff"] if mission else p["goal"]) + 0.055))
    )


def cruise_progress(proof, last, states):
    """Extra longitudinal travel only on an already checked open station leg."""
    from motion47 import forward_interval
    from as2_agent.navigation.tune63 import STATION_CRUISE

    mission = proof.get("mission80") or {}
    if (not states or proof.get("kind") != "APPROACH" or "point85" not in mission
            or proof.get("obstacle_source") != "LIDAR" or mission.get("mode") != "approach"
            or proof["width"] < .80 or proof["reach"] < 1.):
        return None
    speed = min(last[0], proof["cmd"][0], STATION_CRUISE)
    if (speed <= MAX_V or last[1] or max(abs(last[2]), abs(proof["cmd"][2])) > .07):
        return None
    f = states[-1]
    origin = [*proof["position"], proof["heading"]]
    end = [*f["position"][:2], f["heading"]]
    return forward_interval(states, proof.get("state_t"), origin, f["t"], end, speed)


def current_pose_matches(feedback, proof):
    xy = feedback.get("position", [])[:2]
    return (
        len(xy) == 2 and all(number(v) for v in xy)
        and number(feedback.get("heading"))
        and math.dist(xy, proof["position"]) <= 0.08
        and abs(math.remainder(feedback["heading"] - proof["heading"], math.tau)) <= 0.13
    )
