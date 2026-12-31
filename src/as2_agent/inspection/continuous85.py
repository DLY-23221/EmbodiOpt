"""One capture and drive watchdog per authorized patrol, one Station per leg.

The parent validates each arrival and supplies a fresh grant for the next leg.
The child waits at zero while keeping the window, state reader and latest RGB /
LiDAR pair alive. Only the parent runs inventory inference.
"""
from collections import Counter
from contextlib import ExitStack
from copy import copy
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import uuid

from as2_agent.inspection.assets85 import ATLAS_STATIONS, visit_scope

GRANTS = ("AS2_STATION_VISIT", "AS2_STATION_GOAL", "AS2_CART_VISIT",
          "AS2_HOME_VISIT", "AS2_HOME_SNAPSHOT", "AS2_LAB_SCRATCH")


def publish(path, data):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    part.replace(path)


def next_order(plan, index, station, flexible):
    """Only permute still unvisited stations. HOME stays a final grant."""
    plan = tuple(plan)
    if index < len(plan) and plan[index] == station:
        return plan
    if (not flexible or index == 0 or station not in ATLAS_STATIONS
            or station not in plan[index:] or station in plan[:index]):
        raise ValueError("连续巡检站点与授权顺序不一致。")
    at = plan.index(station,index)
    return plan[:index]+(station,)+plan[index:at]+plan[at+1:]


def defer_once(plan, index):
    plan = tuple(plan)
    end = len(plan) - int(plan[-1]=="HOME")
    if index+1 >= end or len(set(plan)) != len(plan):
        raise ValueError("本轮无可调换的剩余站点。")
    return plan[:end]+(plan[index],)+plan[end:]


class Patrol(ExitStack):
    """Lazy owner. Creating an itinerary never opens a device."""
    def __init__(self, stations, *, flexible=False):
        super().__init__()
        self.stations = tuple(stations)
        self.flexible = flexible
        self.index = 0
        self.process = None
        self.progress = None
        self.scratch_dirs = self.enter_context(ExitStack())

    def scratch(self):
        return self.scratch_dirs.enter_context(tempfile.TemporaryDirectory(prefix="as2-lab-",dir="/dev/shm"))

    def abort(self):
        if self.process is not None and self.process.poll() is None:
            (self.root/"abort").touch()

    def stop(self):
        if self.process.poll() is None:
            self.abort()
            # Keep the private scratch alive through the child's normal stop.
            self.process.wait()

    def visit(self, cmd, cwd, env, station, token, folder):
        if not visit_scope(env,token,station):
            raise ValueError("连续巡检站点与授权顺序不一致。")
        self.stations = next_order(self.stations,self.index,station,self.flexible)
        if self.index == 0:
            self.root = Path(env["AS2_LAB_SCRATCH"])
            self.folder = folder
            self.token = token
            publish(self.root/"itinerary.json", dict(stations=self.stations,owner=os.getpid(),token=token,
                                                     flexible=self.flexible))
            env["AS2_ITINERARY85"] = token
            self.process = subprocess.Popen(cmd,cwd=cwd,env=env)
            self.callback(self.stop)
        else:
            publish(self.root/f"next{self.index}.json",
                    dict(token=token,station=station,grant={k:env[k] for k in GRANTS if k in env}))
        path = self.root/f"arrived{self.index}.json"
        self.index += 1
        while not path.exists() and self.process.poll() is None:
            if self.progress:
                self.progress()
            time.sleep(.04)
        if path.exists():
            summary = json.loads(path.read_text())
            if summary["mission78"].get("outcome")=="DEFERRED":
                if not self.flexible or summary["mission78"]["station"]!=station:
                    raise ValueError("不允许暂缓本站。")
                self.stations=defer_once(self.stations,self.index-1)
            # Separate identifiers for memory and offline evaluation. The last
            # leg owns the physical session's recording and full run directory.
            leg = uuid.uuid4().hex
            report = self.folder.with_name("AS2_R6_63_mission_"+leg)/"report"
            report.mkdir(parents=True,mode=0o700)
            summary["capture_run85"] = self.token
            publish(report/"summary.json",summary)
            return 0,summary,leg,report.parent
        return self.process.wait(),None,self.token,self.folder


def stationary(screen,task,seq,now,outcome):
    # wait_reason45 describes the old session. Only the guard can acknowledge
    # the terminal zero command for this exact task, frame and outcome.
    return (outcome in ("OBSERVED","EXTERIOR_ONLY","DEFERRED")
            and screen.get("stopped_for85")==outcome
            and screen.get("auto_task")==task and screen.get("seq")==seq
            and 0 <= now-screen.get("t",-1) < .30 and screen.get("active") is False
            and screen.get("moving57") is False and screen.get("quiet85") is True
            and not screen.get("settling_for64") and not screen.get("fault35")
            and screen.get("cmd")==[0,0,0])


def configure(a):
    if not os.environ.get("AS2_ITINERARY85"):
        return
    if (not a.live or a.station_mode!="visit" or a.lab_data.get("stage")!=8
            or os.environ["AS2_ITINERARY85"]!=a.mission_id
            or visit_scope(os.environ,a.mission_id,a.command) not in ("cart_auto","station_auto")):
        raise ValueError("连续巡检需要有效的本轮站点授权。")
    plan = json.loads((a.lab_scratch/"itinerary.json").read_text())
    stations = plan["stations"]
    if (plan["token"]!=a.mission_id or plan["owner"]!=os.getppid() or plan["owner"]<=1
            or not isinstance(stations,list) or len(stations)<2 or stations[0]!=a.command
            or not all(isinstance(name,str) for name in stations)
            or len(set(stations))!=len(stations) or not set(stations[:-1])<=ATLAS_STATIONS
            or stations[-1] not in ATLAS_STATIONS|{"HOME"}):
        raise ValueError("连续巡检清单无效。")
    a.itinerary85 = plan
    a.leg_seconds85 = a.seconds
    a.seconds *= len(stations)


class Handoff:
    def __init__(self,a,cfg):
        self.a,self.cfg = a,cfg
        self.root = a.lab_scratch
        self.stations = a.itinerary85["stations"]
        self.flexible = a.itinerary85.get("flexible") is True
        self.owner = a.itinerary85["owner"]
        self.index = self.last_seq = 0
        self.start = self.hold = self.loading = None
        self.timeout = None
        self.plans = Counter()
        self.published = False

    def arrived(self,mission):
        if mission.outcome=="DEFERRED":
            if not self.flexible or mission.label!=self.stations[self.index]:
                return False
            try:
                self.stations=defer_once(self.stations,self.index)
            except ValueError:
                return False
            self.hold=time.monotonic()
            return True
        if self.index+1>=len(self.stations) or mission.outcome not in ("OBSERVED","EXTERIOR_ONLY"):
            return False
        self.hold = time.monotonic()
        return True

    def load(self,path):
        from as2_agent.inspection.lab85 import prepare_child,make_station
        entry = json.loads(path.read_text())
        station,token,grant = entry["station"],entry["token"],entry["grant"]
        if (not re.fullmatch("[a-f0-9]{32}",token) or not set(grant)<=set(GRANTS)
                or not visit_scope(grant,token,station)):
            raise ValueError("下一站授权无效。")
        order=next_order(self.stations,self.index+1,station,self.flexible)
        a = copy(self.a)
        a.mission_id,a.command = token,station
        env = {k:os.environ[k] for k in ("AS2_PATROL_ATLAS","AS2_LAB_SNAPSHOT")}
        prepare_child(a,env={**env,**grant})
        mission=make_station(self.cfg,a)
        self.stations=order
        return mission

    def close(self):
        if self.loading and not self.loading.cancel():
            if not self.loading.exception():
                self.loading.result().close()

    def poll(self,tap,start):
        if self.start is None:
            self.start=start
        now=time.monotonic()
        if os.getppid()!=self.owner or (self.root/"abort").exists():
            tap.action("stop",source="PATROL_ABORT")
            return True
        if self.hold is not None:
            screen=tap.panel.screen
            if screen.get("fault35") or (screen and screen.get("auto_task")!=tap.task):
                tap.panel.cancel()
                tap.mission.outcome="DRIVE_FAULT" if screen.get("fault35") else "CANCELLED"
                tap.done=True
                return True
        if ((self.hold is None and now-self.start>=self.a.leg_seconds85)
                or (self.hold is not None and now-self.hold>20)):
            phase=("TRAVEL" if self.hold is None else "STOP_CONFIRMATION" if not self.published
                   else "NEXT_GRANT" if self.loading is None else "NEXT_LOAD")
            self.timeout=dict(phase=phase,leg_s=round(now-self.start,3),
                              hold_s=None if self.hold is None else round(now-self.hold,3),
                              seq=tap.panel.seq,why=tap.panel.screen.get("why"),
                              previous_stop=tap.panel.screen.get("wait_reason45"))
            tap.panel.cancel()
            tap.mission.outcome="TIMEOUT"
            tap.done=True
            return True
        if self.hold is None:
            return False
        if stationary(screen,tap.task,tap.panel.seq,now,tap.mission.outcome):
            self.advance(tap)
        time.sleep(.006)
        return True

    def advance(self,tap):
        if not self.published:
            tap.mission.save_samples(None)
            tap.mission.close()
            counts=Counter(tap.counts["plans"])
            publish(self.root/f"arrived{self.index}.json",
                    dict(preview=False,mission78=tap.mission.result(),plans=counts-self.plans,
                         seq_range85=[self.last_seq+1,tap.panel.seq]))
            self.plans,self.last_seq=counts,tap.panel.seq
            self.published=True
            return
        path=self.root/f"next{self.index+1}.json"
        if self.loading is None:
            if path.is_file():
                self.loading=tap.pool.submit(self.load,path)
            return
        if not self.loading.done():
            return
        mission=self.loading.result()
        mission.point_visit.feedback=tap.perception.states.rows
        tap.bg.place.footprint_check=mission.cart_fix.clear_pose
        tap.planner.reset()
        tap.mission=tap.search=mission
        tap.command=mission.label
        self.loading=self.hold=None
        self.index+=1
        self.start=time.monotonic()
        self.published=False
        print("采集保持连接，开始下一段定位",mission.label,flush=True)
