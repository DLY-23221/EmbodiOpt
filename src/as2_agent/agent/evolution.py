"""Shadow evaluation of station approaches. No live skill loading or motor access."""
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from as2_agent.agent.memory import Memory, _fact, _pose
from as2_agent.agent.review import review
from as2_agent.inspection import patrol99, semantic85
from as2_agent.mapping import navigation99, passage99


def dataset(memory, atlas, zone, runs):
    """Recover actual first fixes only for visits in the matching local memory partition."""
    roots = runs if isinstance(runs,tuple) else (runs,)
    data = json.loads((atlas / "semantic.json").read_text(encoding="utf-8"))
    station = "HOME" if zone == "HOME" else zone + "-C"
    samples, skipped = [], Counter()
    for record in memory.records(atlas, zone):
        token, fact, _, _ = record
        try:
            if not re.fullmatch("[a-f0-9]{32}", token):
                raise ValueError
            paths = [p for root in roots for p in root.glob(f"AS2_R6*_mission_{token}/report/summary.json")]
            if not paths:
                skipped["NO_SUMMARY"] += 1
                continue
            if len(paths) != 1:
                raise ValueError
            summary = json.loads(paths[0].read_text(encoding="utf-8"))
            m = summary["mission78"]
            if (m["revision"] != data["revision"] or m["station"] != station or _fact(summary) != fact):
                raise ValueError
            if not m.get("route") or m.get("first_fix_s") is None:
                skipped["NO_FIX"] += 1
                continue
            first, *pose = m["route"][0]
            if (not _pose(pose) or type(first) not in (float, int) or type(m["first_fix_s"]) not in (float, int)
                    or not 0 <= first or not abs(first - m["first_fix_s"]) <= .001):
                raise ValueError
            samples.append(dict(token=token, start=pose, record=record, folder=paths[0].parent,
                                advice=m.get("advice85") or []))
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
            skipped["INVALID_SUMMARY"] += 1
    return samples, dict(skipped)


def split(rows):
    """Keep connected components of similar starting poses on the same side of a fixed split."""
    pending = sorted(rows, key=lambda r: r["token"], reverse=True)
    groups = []
    while pending:
        group = [pending.pop()]
        for item in group:
            a = item["start"]
            for index in range(len(pending)-1, -1, -1):
                b = pending[index]["start"]
                if (math.dist(a[:2], b[:2]) <= .30
                        and abs(math.remainder(a[2]-b[2], math.tau)) <= math.radians(15)):
                    group.append(pending.pop(index))
        groups.append(group)
    # Independent of outcomes, route quality and model choice.
    holdout = max(1, len(groups)//3) if len(groups) >= 2 else 0
    cut = len(groups) - holdout
    return ([row for g in groups[:cut] for row in g], [row for g in groups[cut:] for row in g])


def _distances(grid):
    return distance_transform_edt(np.pad(grid == 0, 1))[1:-1, 1:-1] * navigation99.CELL


def measure(grid, lo, path, start_yaw, end_yaw, distance=None):
    """Static simulation. Pivot at each polyline vertex before following the next chord."""
    xy = np.asarray(path, float)
    if xy.ndim != 2 or not len(xy) or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("预演路线格式错误")
    lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    xy = xy[np.r_[True, lengths > 0.]]
    step = np.diff(xy, axis=0)
    yaw = np.arctan2(step[:, 1], step[:, 0])
    # Rotate before translating. A simultaneous interpolated rotation can understate the sweep.
    legs = np.repeat(xy, 2, axis=0)[1:-1]
    poses = np.vstack((np.r_[xy[0], start_yaw], np.c_[legs, np.repeat(yaw, 2)], np.r_[xy[-1], end_yaw]))
    result = dict(length_m=round(float(lengths.sum()), 3),
                  turn_deg=round(math.degrees(np.abs(np.diff(np.unwrap(poses[:, 2]))).sum()), 1),
                  sweep42=passage99.clear(grid, lo, poses, .42))
    if not result["sweep42"]:
        return dict(result, reason="STATIC_SWEEP_UNVERIFIED")
    # Sample centre-to-cell distances independently from the planner's soft ranking cost.
    if distance is None:
        distance = _distances(grid)
    arc = np.r_[0., np.cumsum(lengths[lengths > 0.])]
    samples = np.linspace(0., arc[-1], 1 + math.ceil(arc[-1] / navigation99.CELL))
    points = np.column_stack([np.interp(samples, arc, axis) for axis in xy.T])
    cells = np.floor(points / navigation99.CELL).astype(int) - lo
    result["min_center_m"] = round(float(distance[tuple(cells.T)].min()), 3)
    return result


def compare(baseline, candidate):
    if not candidate["sweep42"]:
        return "REGRESSION" if baseline["sweep42"] else "UNVERIFIED"
    if not baseline["sweep42"]:
        return "IMPROVED"
    if candidate["min_center_m"] < baseline["min_center_m"]:
        return "REGRESSION"
    changes = [baseline["length_m"] - candidate["length_m"],
               baseline["turn_deg"] - candidate["turn_deg"],
               candidate["min_center_m"] - baseline["min_center_m"]]
    if min(changes) < 0:
        return "TRADEOFF" if max(changes) > 0 else "REGRESSION"
    return "IMPROVED" if max(changes) > 0 else "UNCHANGED"


def verdict(results):
    for issue in ("REGRESSION", "UNVERIFIED", "TRADEOFF"):
        if issue in results:
            return issue
    return "FOR_REVIEW" if "IMPROVED" in results else "NO_GAIN"


class Replay:
    def __init__(self, atlas, zone):
        self.atlas, self.zone = atlas, zone
        self.snap, self.grid, self.lo, *_ = patrol99.verified(atlas)
        self.coarse_lo, self.coarse_hi = self.snap.lo, self.snap.hi
        self.distance = _distances(self.grid)
        self.entry = None
        if zone == "HOME":
            marker = patrol99.read_home(atlas, self.snap.data)
            if not marker:
                raise ValueError("当前底图未设置返回点")
            goal = marker["pose"]
        else:
            station = patrol99.stops(self.snap.data, [zone])[0]
            goal = self.snap.data["stations"][station]
            if zone == "MEETING":
                room = patrol99.meeting_visit(atlas, (None, None, self.grid, self.lo, self.snap.data))
                self.entry = room.entry_plan if room else None
                if self.entry is not None:
                    goal = self.entry[0].tolist()
        self.goal = goal

    def route(self, start, profile, avoid=()):
        try:
            result = patrol99.plan(self.atlas, self.snap, [] if self.zone == "HOME" else [self.zone],
                                   start, home=self.zone == "HOME", start_grid=(self.grid, self.lo),
                                   entry_plan=self.entry, shadow_profile=profile, shadow_avoid=avoid)
        except ValueError:
            return dict(sweep42=False, reason="PLAN_UNAVAILABLE")
        path = result["paths"][0]["xy"]
        score = measure(self.grid, self.lo, path, start[2], self.goal[2], self.distance)
        return dict(score, xy=path)


def _trial(replay, row, profiles):
    start = row["start"]
    baseline = replay.route(start, None)
    candidates = {}
    # Adaptive selection is itself a fixed algorithm, executable on a new start
    # without any outcome labels. Do not fit its objective on the held-out cases.
    options = semantic85.SHADOW_PROFILES if "ADAPTIVE" in profiles else profiles
    paths = {name: replay.route(start, name) for name in options}
    for name in profiles:
        if name == "ADAPTIVE":
            improved = [k for k, p in paths.items() if compare(baseline, p) == "IMPROVED"]
            selected = min(improved, key=lambda k: (paths[k]["turn_deg"], paths[k]["length_m"],
                                                    -paths[k]["min_center_m"]), default="KEEP")
            path = dict(paths.get(selected, baseline), selected=selected)
        else:
            path = paths[name]
        candidates[name] = dict(path, comparison=compare(baseline, path))
    return dict(run=row["token"], start=start, baseline=baseline, candidates=candidates)


def _binding(atlas, zone):
    files = ["semantic.json", "inspection99.json", "current.npz", "grid.npz", "mapping.json"]
    if zone == "HOME":
        files.append("home99.json")
    return {name: patrol99.digest(atlas/name) for name in files}


def motion_trial(replay, token, sample, tuning):
    """Replan twice at one recorded pose, against precisely the same observed squares."""
    from scipy.spatial import cKDTree
    from as2_agent.agent.motion_replay import world_points, route_clear
    start,layers = sample["start"],sample["layers"]
    points = world_points(layers,start)
    cells = np.floor(points/semantic85.CELL+.5)
    inside = ((cells>=replay.coarse_lo)&(cells<=replay.coarse_hi)).all(axis=1)
    avoid = points[inside].tolist()
    tree = cKDTree(points)

    def evaluate(profile):
        plan = replay.route(start,profile,avoid)
        if "xy" not in plan:
            return plan
        path = plan["xy"]
        xy = np.asarray(path)
        spacing = np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        arc = np.linspace(0,spacing[-1],1+math.ceil(spacing[-1]/navigation99.CELL))
        probes = np.column_stack([np.interp(arc,spacing,v) for v in xy.T])
        plan["local_clear"] = route_clear(path,start,replay.goal[2],layers)
        plan["map_clear"] = plan["sweep42"]
        if not plan["local_clear"]:
            plan.update(sweep42=False,reason="LOCAL_SWEEP_UNVERIFIED")
        if plan["sweep42"]:
            plan["min_center_m"] = min(plan["min_center_m"],round(float(tree.query(probes)[0].min()),3))
        return plan

    baseline = evaluate(None)
    candidate = evaluate(tuning)
    candidate["comparison"] = compare(baseline,candidate)
    return dict(run=token,seq=sample["seq"],seconds=sample["t_s"],start=start,baseline=baseline,
                obstacles=points.round(4).tolist(),candidates={"CUSTOM":candidate})


def motion_verdict(train, test, complete):
    if not train:
        return "INSUFFICIENT_DATA"
    result = verdict(train)
    if result != "FOR_REVIEW":
        return result
    if not test:
        return "INSUFFICIENT_DATA"
    return verdict(test) if complete else "UNVERIFIED"


def regression_feedback(tuning, rows):
    """Summarize paired training outcomes. Never include trace identifiers or coordinates."""
    counts, cases = Counter(), []
    for row in rows:
        base, choices = row["baseline"], row["candidates"]
        new = choices["CUSTOM"]
        counts[new["comparison"]] += 1
        if new["comparison"] not in ("REGRESSION","IMPROVED"):
            continue
        item = {"change":new["comparison"]}
        if not new["sweep42"]:
            item["change"]="LOST_SWEEP"
        elif not base["sweep42"]:
            item["change"]="GAINED_SWEEP"
        else:
            item["delta"]=[round((new[k]-base[k])*scale) for k,scale in
                           (("length_m",1000),("turn_deg",10),("min_center_m",1000))]
        for key in ("RESET_COST","RESET_SMOOTH"):
            if key in choices:
                item[key]=choices[key]["comparison"]
        cases.append(item)
    cases.sort(key=lambda c:c["change"] in ("IMPROVED","GAINED_SWEEP"))
    return dict(previous=vars(tuning),counts=dict(counts),cases=cases[:12])


def run_rounds(scenes, tuning, simulate, retry):
    """One bounded correction, with no access to held-out scenes or their scores."""
    rounds, reflection = [], None
    while tuning is not None:
        rows = [simulate(token,scene,tuning) for token,scene in scenes]
        scores = [r["candidates"]["CUSTOM"]["comparison"] for r in rows]
        gate = verdict(scores)
        rounds.append(dict(parameters=vars(tuning),gate=gate,cases=rows,results=dict(Counter(scores))))
        if gate!="REGRESSION":
            break
        # Only ablate on identical regressed scenes, never on validation cases.
        if tuning.clearance_pct!=100 and tuning.sigma_cells!=11:
            for (token,scene),row,score in zip(scenes,rows,scores):
                if score!="REGRESSION":
                    continue
                for key,pct,sigma in (("RESET_COST",100,tuning.sigma_cells),
                                      ("RESET_SMOOTH",tuning.clearance_pct,11)):
                    other=simulate(token,scene,semantic85.ShadowTuning(pct,sigma))
                    if row["baseline"]!=other["baseline"]:
                        raise ValueError("消融对照的基准路线不一致，结果作废")
                    row["candidates"][key]=other["candidates"]["CUSTOM"]
        feedback=regression_feedback(tuning,rows)
        rounds[-1]["feedback"]=feedback
        if retry is None or len(rounds)>=2:
            break
        reflection=retry(feedback)
        if reflection["source"]=="local" or reflection.get("profile")!="CUSTOM":
            break
        correction=semantic85.ShadowTuning(reflection["clearance_pct"],reflection["sigma_cells"])
        if correction==tuning or correction.weights()==(1.,11):
            reflection["ignored"]="NO_CHANGE"
            break
        tuning=correction
    return rounds,reflection


def evolve(memory, atlas, zone, runs, output, *, cloud=False, provider="qwen", dynamic=False, reflect=False):
    if reflect and not (cloud and dynamic):
        raise ValueError("二次反思需要同时指定 --dynamic 和 --cloud")
    if atlas is None:
        raise ValueError("需指定已复核的巡检图")
    metadata = [atlas / "semantic.json"]
    if zone == "HOME":
        metadata.append(atlas / "home99.json")
    initial = {p.name: patrol99.digest(p) for p in metadata}
    rows, skipped = dataset(memory, atlas, zone, runs)
    train, test = split(rows)
    summary = dict(skill="station_approach", zone=zone, applied=False, scope="STATIC_MAP",
                   training=len(train), reserved=len(test), validation=0, skipped=skipped)
    if dynamic:
        summary["scope"]="RECORDED_SCENES"
    if not test:
        return dict(summary, status="INSUFFICIENT_DATA")
    binding = _binding(atlas, zone)
    if any(binding.get(k) != v for k,v in initial.items()):
        raise ValueError("巡检图在读取历史样本时改变，结果作废")
    replay = Replay(atlas, zone)
    profiles = [*semantic85.SHADOW_PROFILES, "ADAPTIVE"]
    trials = [_trial(replay, row, profiles) for row in train]
    counts = {k: dict(Counter(t["candidates"][k]["comparison"] for t in trials)) for k in profiles}
    # A cloud choice may never turn a known regression into an eligible candidate.
    eligible = {k: v for k, v in counts.items() if v.get("IMPROVED") and not v.get("REGRESSION")
                and not v.get("UNVERIFIED") and not v.get("TRADEOFF")}
    stats = Memory.summarize(zone, [r["record"] for r in train])
    if _binding(atlas, zone) != binding:
        raise ValueError("巡检图在训练期间改变，结果作废")
    if dynamic:
        return _dynamic(replay,train,test,stats,counts,summary,binding,output,cloud,provider,reflect)
    proposal = review(stats, cloud=cloud and bool(eligible), provider=provider, trials=eligible)
    if proposal["source"] == "local":
        profile = max(eligible, key=lambda k: eligible[k]["IMPROVED"], default="KEEP")
    else:
        profile = proposal["profile"]
    validation = []
    status = "KEEP"
    if profile != "KEEP":
        validation = [_trial(replay, row, [profile]) for row in test]
        status = verdict([t["candidates"][profile]["comparison"] for t in validation])
    if _binding(atlas, zone) != binding:
        raise ValueError("巡检图在复核期间改变，结果作废")
    summary.update(status=status, profile=profile, source=proposal["source"], training_results=counts,
                   validation=len(validation),
                   validation_results=[t["candidates"][profile]["comparison"] for t in validation],
                   revision=replay.snap.revision)
    if cloud:
        summary["cloud"] = proposal.get("cloud", {"reason": proposal["status"] if eligible else "NO_CANDIDATE"})
    report = dict(summary, binding=binding, proposal=proposal, profiles=semantic85.SHADOW_PROFILES, goal=replay.goal,
                  training_cases=trials, validation_cases=validation)
    return _save(summary, report, output, replay)


def _dynamic(replay, train, test, stats, counts, summary, binding, output, cloud, provider, reflect):
    from as2_agent.agent.motion_replay import read_trace, summarize
    audits = []
    station = "HOME" if replay.zone=="HOME" else replay.zone+"-C"

    def load(rows, group):
        scenes = []
        for row in rows:
            try:
                audit,samples = read_trace(row["folder"],station,replay.goal,(replay.grid,replay.lo))
            except OSError:
                samples = []
                audit = dict(quality={"MISSING_TRACE":1},blocked={},episodes={},stages={},stops=None,events=[])
            expected = row["record"][1]["frames"]
            audit.update(run=row["token"],group=group,snapshots=len(samples),
                         matched_counts=expected==dict(audit["blocked"]))
            audits.append(audit)
            scenes.extend((row["token"],sample) for sample in samples)
        return scenes

    train_scenes = load(train,"training")
    metrics = summarize(audits)
    motion = {**metrics["levels"],**metrics["stages"],**metrics["sources"],
              "SYNCHRONIZED":metrics["quality"].get("SYNCED",0),"SNAPSHOTS":len(train_scenes)}
    if _binding(replay.atlas,replay.zone)!=binding:
        raise ValueError("巡检图在回放期间改变，结果作废")
    proposal = review(stats,cloud=cloud and bool(train_scenes),provider=provider,trials=counts,motion=motion)
    if not train_scenes or proposal.get("profile")=="KEEP":
        tuning = None
    elif proposal["source"]=="local":
        tuning = semantic85.ShadowTuning(125,13)
    else:
        tuning = semantic85.ShadowTuning(proposal["clearance_pct"],proposal["sigma_cells"])
    def simulate(token,sample,candidate):
        return motion_trial(replay,token,sample,candidate)

    def retry(feedback):
        if _binding(replay.atlas,replay.zone)!=binding:
            raise ValueError("巡检图在消融实验中改变，取消二次请求")
        return review(stats,cloud=True,provider=provider,trials=counts,motion=motion,feedback=feedback)

    rounds,reflection=run_rounds(train_scenes,tuning,simulate,
                                retry if reflect and proposal["source"]==provider else None)
    training=rounds[-1]["cases"] if rounds else []
    if rounds:
        tuning=semantic85.ShadowTuning(**rounds[-1]["parameters"])
    # Independent incident counts are reported even for a rejected candidate.
    # No held-out trace is opened before the final training gate.
    test_scenes=load(test,"validation")
    complete=all(a["matched_counts"] and a["snapshots"] and not a["quality"].get("INVALID_FRAME")
                 for a in audits)
    validation=[]
    if complete and rounds and rounds[-1]["gate"]=="FOR_REVIEW":
        validation=[simulate(token,sample,tuning) for token,sample in test_scenes]
    before=[t["candidates"]["CUSTOM"]["comparison"] for t in training]
    after=[t["candidates"]["CUSTOM"]["comparison"] for t in validation]
    if _binding(replay.atlas,replay.zone)!=binding:
        raise ValueError("巡检图在复核期间改变，结果作废")
    status = motion_verdict(before,after,complete)
    if tuning is None and train_scenes:
        status = "KEEP"
    summary.update(status=status,profile="CUSTOM" if tuning else "KEEP",source=proposal["source"],
                   parameters=vars(tuning) if tuning else None,revision=replay.snap.revision,
                   training_snapshots=len(training),training_results=dict(Counter(before)),
                   validation_snapshots=len(validation),validation_results=dict(Counter(after)),
                   validation=len({t["run"] for t in validation}),complete=complete,motion=summarize(audits))
    summary["rounds"]=[{k:v for k,v in attempt.items() if k!="cases"} for attempt in rounds]
    summary["validation_gate"]="EVALUATED" if validation else "NOT_RUN"
    if reflection:
        summary["second_review"]=dict(status=reflection["status"],cloud=reflection.get("cloud"),
                                      revised=len(rounds)==2)
    if cloud:
        summary["cloud"] = proposal.get("cloud",{"reason":proposal["status"] if train_scenes else "NO_SCENE"})
    report = dict(summary, binding=binding, proposal=proposal, goal=replay.goal, audits=audits,
                  static_training=counts,training_cases=training,validation_cases=validation,
                  reflection=reflection,prior_training=[r["cases"] for r in rounds[:-1]])
    return _save(summary,report,output,replay)


def _save(summary, report, output, replay):
    zone=summary["zone"]
    output.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=zone+"_", dir=output))
    path = folder/"report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    from as2_agent.agent.evolution_report import render
    html = folder / "index.html"
    render(html, report, replay.grid, replay.lo)
    return dict(summary, report=str(path), html=str(html))
