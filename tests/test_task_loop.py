"""Offline task decisions. No robot, API, weights or live sensors."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from as2_agent.agent import harness, memory
from as2_agent.inspection import lab85 as lab
from as2_agent.inspection.report85 import Journal


class Replies:
    def __init__(self, *values):
        self.values = iter(values)
        self.inputs = []

    def reply(self, messages, **kw):
        self.inputs.append(messages[-1]['content'])
        return next(self.values)


class Contract(unittest.TestCase):
    def test_complete_without_evidence_cannot_finish(self):
        agent=SimpleNamespace(model=Replies('{"tool":"inspect_lab","zones":["MEETING"]}'),
                              allow_motion=True, motion_preview=False, lab_atlas=None)
        with patch.object(lab,"agent_inspect",return_value=dict(
                status="COMPLETE", report="index", items={"MEETING":{"people":"PRESENT"}})):
            record=lab.agent_task(agent,"检查会议室有没有人")
        self.assertEqual(record["status"],"stopped")
        self.assertEqual(harness.evaluate(record,"live")[0],"STOPPED")

    def test_model_order_is_not_rewritten_locally(self):
        agent = SimpleNamespace(model=Replies('{"tool":"inspect_lab","zones":["ROBOT","CART"],"ordered":true}'),
                                allow_motion=True, motion_preview=False, lab_atlas=None)
        def inspect(a, command, zones, **kw):
            return dict(status="COMPLETE", report="index", completed=zones, pending=0)
        with patch.object(lab, "agent_inspect", inspect):
            r = lab.agent_task(agent, "先检查机器人，再检查小车")
        self.assertEqual(r["steps"][0]["action"]["zones"],["ROBOT","CART"])
        self.assertTrue(r["steps"][0]["action"]["ordered"])

    def test_unverified_result_is_referred_even_when_sampling_completed(self):
        agent = SimpleNamespace(model=Replies('{"tool":"inspect_lab","zones":["MEETING"]}'),
                                allow_motion=True, motion_preview=False, lab_atlas=None)
        with patch.object(lab, "agent_inspect", return_value=dict(
                status="COMPLETE",report="index",completed=["MEETING"],pending=1,
                items={"MEETING":dict(status="UNKNOWN",people="UNKNOWN")})):
            r = lab.agent_task(agent, "检查会议室是否有人")
        self.assertEqual(harness.evaluate(r, "live")[0], "REVIEW")
        self.assertNotEqual(r['status'], 'done')

    def test_displacement_feedback_is_recalled_for_matching_candidate_only(self):
        for direction in ("SHIFT_LEFT","SHIFT_RIGHT","FORWARD","BACKUP"):
            events = [dict(status="REQUESTED",options={direction:{}},pose_m_rad=[0,0,0]),
                      dict(status="SELECTED",choice=direction),
                      dict(status="FEEDBACK",choice=direction,reason="REACHED",net_m=.12)]
            data = list(memory._feedback(events))
            self.assertEqual(memory.nearby(data,[0,0,0],[direction]),{direction:{"REACHED":1}})
            self.assertEqual(memory.nearby(data,[0,0,0],["LEFT"]),{})


class Decisions(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path = Path(t.name)
        self.calls = []

    def run_zones(self, answers, outcomes=None, *, ordered=False, home=True, zones=None):
        from as2_agent.agent.task_loop import TaskLoop
        self.model = Replies(*answers)
        zones = zones or ['CART','ROBOT','EXT-A']
        j = Journal(self.path/'report',zones,'test')
        loop = TaskLoop(self.model,'检查所列设备',zones,home,ordered=ordered)
        loop.bind(j.folder, None, dict(stations={}), None)
        def acquire(z):
            self.calls.append(z)
            state = (outcomes or {}).get(len(self.calls),'OBSERVED')
            frames = [dict(station=z+'-C')] if state=='OBSERVED' else []
            return frames,dict(outcome=state)
        def judge(zone,frames):
            return dict(status='OK',count={'CART':2,'ROBOT':3,'EXT-A':1}[zone])
        def go_home():
            self.calls.append('HOME')
            return dict(outcome='RETURNED')
        return lab._run_round(j,acquire,judge,go_home=go_home if home else None,loop=loop)

    def test_feedback_can_change_next_unordered_visit(self):
        r=self.run_zones(['{"choice":"EXT-A"}'])
        self.assertEqual(self.calls,['CART','EXT-A','ROBOT','HOME'])
        self.assertEqual(r['status'],'COMPLETE')
        ctx=json.loads(self.model.inputs[0])
        self.assertEqual(ctx['observations']['CART']['count'],2)
        self.assertNotIn('HOME',ctx['options'])
        self.assertEqual(ctx['remaining'],['ROBOT','EXT-A'])

    def test_no_invented_station_or_home_from_bad_reply(self):
        self.run_zones(['{"choice":"HOME"}'],home=False)
        self.assertEqual(self.calls,['CART','ROBOT','EXT-A'])

    def test_fixed_order_and_cancel_override_model(self):
        r=self.run_zones(['{"choice":"EXT-A"}'],{2:'CANCELLED'},ordered=True)
        self.assertEqual(self.calls,['CART','ROBOT'])
        self.assertEqual(r['status'],'CANCELLED')

    def test_one_authorized_deferral_then_retry_before_home(self):
        r=self.run_zones([], {1:'DEFERRED'},zones=['CART','ROBOT'])
        self.assertEqual(self.calls,['CART','ROBOT','CART','HOME'])
        self.assertEqual(r['pending'],0)

    def test_repeated_deferral_does_not_loop_or_return(self):
        r=self.run_zones([], {1:'DEFERRED',2:'DEFERRED'},zones=['CART','ROBOT'])
        self.assertEqual(self.calls,['CART','ROBOT'])
        self.assertEqual(r['status'],'PARTIAL')

    def test_localization_failure_cannot_authorize_motion(self):
        r=self.run_zones(['{"choice":"ROBOT"}'], {1:'LOCALIZATION_LOST'})
        self.assertEqual(self.calls,['CART'])
        self.assertEqual(r['status'],'PARTIAL')
        self.assertEqual(json.loads(self.model.inputs[0])['event'],'HALTED')


class Protocol(unittest.TestCase):
    def test_permutation_checks_authorization_independently_at_handoff(self):
        from as2_agent.inspection.continuous85 import next_order
        plan = ('CART-C','ROBOT-C','EXT-A-C','HOME')
        self.assertEqual(next_order(plan,1,'EXT-A-C',True), ('CART-C','EXT-A-C','ROBOT-C','HOME'))
        for candidate in ('CART-C','HOME','EXT-B-C','bad'):
            with self.assertRaises(ValueError):
                next_order(plan,1,candidate,True)
        with self.assertRaises(ValueError):
            next_order(plan,1,'EXT-A-C',False)

    def test_deferred_stop_is_authorized_just_once_before_home(self):
        from as2_agent.inspection.continuous85 import Handoff
        h=Handoff(SimpleNamespace(lab_scratch=None,itinerary85=dict(
            stations=['CART-C','ROBOT-C','HOME'],owner=2,flexible=True)),{})
        self.assertTrue(h.arrived(SimpleNamespace(outcome='DEFERRED',label='CART-C')))
        self.assertEqual(list(h.stations),['CART-C','ROBOT-C','CART-C','HOME'])
        h.index=1
        self.assertFalse(h.arrived(SimpleNamespace(outcome='DEFERRED',label='ROBOT-C')))


class Stall(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.folder=Path(t.name)
        from as2_agent.inspection.recovery_advice85 import StallReview
        self.reviewer=StallReview(self.folder, 'CART-C', can_defer=True)

    def tick(self, now, reason='TURN_BLOCKED', *, safe=True, epoch=1, moving=False):
        return self.reviewer.update(now,reason,[.1 if moving else 0,0,0],epoch,[0,0,0],
                                    dict(advice_gate85='NOT_RANKABLE'),outside=safe)

    def reply(self,choice):
        from as2_agent.inspection.recovery_advice85 import answer_stall
        from as2_agent.agent.task_loop import TaskLoop
        m=Replies(json.dumps(dict(choice=choice)))
        loop=TaskLoop(m,'检查小车和机器人',['CART','ROBOT'],False)
        answer_stall(self.folder,loop)
        return json.loads(m.inputs[0])

    def test_exit_goal_no_invented_targets_or_late_decisions(self):
        def offer(now):
            return self.reviewer.update(now,"EXIT_GOAL",[0,0,0],1,[0,0,0],{},outside=False,
                exit_plan=lambda:dict(current="EXIT_CENTER",candidates={"EXIT_CENTER":{},"EXIT_LEFT":{}}))
        self.assertIsNone(offer(0))
        request=self.reply("EXIT_RIGHT")
        self.assertEqual(request["options"],["EXIT_CENTER","EXIT_LEFT"])
        self.assertIsNone(offer(.25))
        self.assertEqual(self.reviewer.events[-1]["state"],"INVALID")
        self.assertIsNone(offer(1))
        self.reply("EXIT_LEFT")
        self.assertIsNone(offer(12))
        self.assertEqual(self.reviewer.events[-1]["state"],"EXPIRED")
        self.assertFalse(self.reviewer.used)
        self.assertEqual(self.reviewer.attempts,0)

    def test_turn_block_even_without_safe_moves_gets_task_level_choice(self):
        self.tick(0)
        self.assertIsNone(self.tick(7))
        ctx=self.reply("REPLAN")
        self.assertNotIn("BACKUP",ctx["options"])
        self.assertIn("ROBOT",ctx["remaining"])
        self.assertEqual(self.tick(8),"REPLAN")
        self.assertIsNone(self.tick(9))

    def test_protected_corridor_cannot_defer_or_relocalize_on_advice(self):
        self.tick(0,safe=False)
        self.tick(7,safe=False)
        ctx=self.reply("DEFER")
        self.assertFalse({"DEFER","RELOCALIZE","REPLAN"} & set(ctx["options"]))
        self.assertIsNone(self.tick(8,safe=False))

    def test_protected_prompt_lists_only_offered_actions_and_keeps_invalid_reply(self):
        from as2_agent.inspection.recovery_advice85 import answer_stall
        from as2_agent.agent.task_loop import TaskLoop
        from unittest.mock import Mock
        self.tick(0,safe=False)
        self.tick(7,safe=False)
        raw='{"choice":"REPLAN"}'
        model=Mock()
        model.reply.return_value=raw
        loop=TaskLoop(model,"返回固定点",[],True)
        loop.path=self.folder/"decisions.jsonl"
        answer_stall(self.folder,loop)
        prompt=model.reply.call_args.args[0][0]["content"]
        self.assertNotIn("REPLAN",prompt)
        self.assertNotIn("RELOCALIZE",prompt)
        self.assertNotIn("优先重新规划",prompt)
        self.assertIn('{"choice":"WAIT"}',prompt)
        self.assertIn('{"choice":"STOP"}',prompt)
        self.assertIsNone(self.tick(8,safe=False))
        self.assertEqual(self.reviewer.events[-1]["state"],"INVALID")
        self.assertEqual(json.loads(loop.path.read_text())["raw_reply"],raw)
        self.assertNotIn("raw_reply",loop.events[-1])
        self.assertEqual(loop.events[-1]["error"],"NOT_OFFERED")
        self.assertNotIn("raw_reply",str(loop.context("HOME")))

    def test_repeated_stall_replies_cannot_mix_with_earlier_options(self):
        self.tick(0)
        self.tick(7)
        self.reply("REPLAN")
        self.assertIsNone(self.tick(8,safe=False))
        self.assertNotIn("ACCEPTED",[r["state"] for r in self.reviewer.events])

    def test_obsolete_answer_cannot_change_new_leg(self):
        self.tick(0)
        self.tick(7)
        self.reply("DEFER")
        self.assertIsNone(self.tick(8,epoch=2))
        self.assertIsNone(self.tick(9,epoch=2))

    def test_moving_or_new_evidence_cancels_request(self):
        self.tick(0)
        self.tick(7)
        self.reply("STOP")
        self.assertIsNone(self.tick(8,moving=True))
        self.assertIsNone(self.tick(9))

    def test_no_route_and_no_candidate_can_trigger_relocalization(self):
        self.tick(0,'ROUTE_NO_ROUTE')
        self.tick(7,'ROUTE_NO_ROUTE')
        self.reply("RELOCALIZE")
        self.assertEqual(self.tick(8,'ROUTE_NO_ROUTE'),"RELOCALIZE")

    def test_no_progress_replan_is_not_offered_twice_and_progress_renews_budget(self):
        self.tick(0)
        self.tick(7)
        self.reply("REPLAN")
        self.assertEqual(self.tick(8),"REPLAN")
        self.tick(9)
        self.tick(16)
        second=self.reply("RELOCALIZE")
        self.assertNotIn("REPLAN",second["options"])
        self.assertEqual(self.tick(17),"RELOCALIZE")
        for now in (19,26):
            self.reviewer.update(now,"TURN_BLOCKED",[0,0,0],1,[.6,0,0],{},outside=True)
        self.assertIn("REPLAN",self.reply("REPLAN")["options"])

    def test_silent_worker_has_bounded_retries(self):
        for i in range(300):
            self.assertIsNone(self.tick(i))
        self.assertLessEqual(sum(row['state']=='REQUESTED' for row in self.reviewer.events),2)
        self.assertIn("EXPIRED",[row["state"] for row in self.reviewer.events])


class Evidence(unittest.TestCase):
    def test_recheck_is_limited_to_saved_frames_and_preserves_unknown(self):
        from as2_agent.agent.task_loop import TaskLoop
        m=Replies('{"choice":"REVIEW_FRAMES"}','{"choice":"PRESENT"}')
        loop=TaskLoop(m,"检查会议室是否有人",["MEETING"],False)
        frames=[dict(station='MEETING-R',image=np.zeros((72,128,3),np.uint8))]*3
        row=dict(status="UNKNOWN",people="UNKNOWN",door="OPEN")
        loop.review("MEETING",row,frames)
        self.assertEqual(row['people'],'UNKNOWN')
        self.assertEqual(loop.events[-1]['choice'],'PRESENT')
        self.assertIsInstance(m.inputs[-1],list)


class Acceptance(unittest.TestCase):
    def test_no_early_completion_with_missing_station_or_return(self):
        for completed,returned in [(['CART'],'RETURNED'), (['CART','ROBOT'],None)]:
            record=dict(status='done', steps=[dict(
                action=dict(tool='inspect_lab',zones=['CART','ROBOT']),
                result=dict(status='COMPLETE',completed=completed,home_required=True,return_home=returned))])
            self.assertEqual(harness.evaluate(record,'live')[0],"PARTIAL")

    def test_order_timeout_cannot_swap_sites_later(self):
        from threading import Event
        import as2_agent.agent.task_loop as task
        release = Event()
        class Slow:
            def reply(self,*a,**kw):
                release.wait(.3)
                return '{"choice":"ROBOT"}'
        loop=task.TaskLoop(Slow(),'test',['MEETING','CART','ROBOT'],False)
        try:
            with patch.object(task,"ORDER_TIMEOUT",.02):
                self.assertEqual(loop.next_zone("MEETING",["CART","ROBOT"]),"CART")
        finally:
            release.set()
        self.assertEqual(loop.events[-1]["choice"],"CART")
        self.assertEqual(loop.events[-1]["source"],"TIMEOUT")

    def test_model_sees_actual_results_and_cannot_override_pending_review(self):
        from as2_agent.agent.task_loop import TaskLoop
        model=Replies('{"choice":"REPORT"}')
        loop=TaskLoop(model,"检查会议室是否有人",["MEETING"],False)
        row=dict(status='UNKNOWN',people='UNKNOWN',door='OPEN')
        loop.result("MEETING",row)
        loop.finish(dict(status="COMPLETE",completed=["MEETING"],zones={"MEETING":row}))
        self.assertEqual(json.loads(model.inputs[-1])["observations"]["MEETING"]["people"],"UNKNOWN")
        self.assertFalse(loop.events[-1]['verified'])

    def test_automatic_recovery_evidence_kept_separate_from_model_choices(self):
        row=memory._fact(dict(preview=False,mission78=dict(kind="station",station="CART-C",
            operation="visit",outcome="OBSERVED",recovery85=[dict(status="RESTORED")],
            task_decisions85=[dict(state="ACCEPTED",choice="REPLAN"),dict(state="EXPIRED")]),
            plans=dict(SIDESTEP=12,BACKUP=8)))
        self.assertEqual(row["recovery_actions"],{"SIDESTEP":12,"BACKUP":8})
        self.assertEqual(row["restored"],1)
        self.assertEqual(row["task_choices"],{"REPLAN":1})
        self.assertEqual(row["detours"],[])

    def test_explicit_ext_order_and_final_return_only(self):
        action=dict(tool="inspect_lab",zones=["EXT-B","EXT-A"],ordered=True,then="return_home")
        self.assertEqual(lab._check_plan(action),(["EXT-B","EXT-A"],True,False,True,"both"))

    def test_ordinal_forms_arrive_intact_and_do_not_reorder_a_model_plan(self):
        for unit in ("个","个位置","个点","处","具"):
            command=f"先检查第三{unit}灭火器，再检查第1{unit}灭火器"
            m=Replies('{"tool":"inspect_lab","zones":["EXT-C","EXT-A"],"ordered":true}')
            agent=SimpleNamespace(model=m,allow_motion=True,motion_preview=False,lab_atlas=None)
            with patch.object(lab,"agent_inspect",return_value=dict(status="PARTIAL",report="log")) as visit:
                lab.agent_task(agent,command)
            self.assertEqual(m.inputs,[command])
            visit.assert_called_once_with(agent,command,["EXT-C","EXT-A"])

    def test_final_return_does_not_force_a_fixed_visit_order(self):
        plan=dict(tool="inspect_lab",zones=["CART","ROBOT","MEETING"],then="return_home")
        self.assertFalse(lab._check_plan(plan)[3])


class Integrated(unittest.TestCase):
    def test_stopped_and_deferred_have_distinct_recall(self):
        for outcome in ("TASK_STOP","DEFERRED"):
            fact=memory._fact(dict(preview=False,mission78=dict(kind='station',station='CART-C',
                       operation='visit', outcome=outcome, task_decisions85=[])))
            self.assertEqual(fact['outcome'],outcome)

    def test_a_protected_passage_cannot_be_reassigned(self):
        from tests_lab85 import Visit
        from unittest.mock import Mock
        v=Visit()
        v.setUp()
        self.addCleanup(v.doCleanups)
        h,step=v.blocked_bend()
        for _ in range(25):
            step([.32,0])
        stall=Mock()
        stall.update.return_value=None
        v.m.advice=SimpleNamespace(stall=stall,pending=None,active=None)
        v.m.route80.local.passage.narrow=object()
        v.m.review_stall(dict(t_s=2.,seek57={},path=dict(twist=[0.,0.,0.])),
                         dict(valid=False),"TURN_BLOCKED")
        self.assertFalse(stall.update.call_args.kwargs["outside"])

    def test_station_before_memory_extension_still_matches_recorded_fact(self):
        legacy=memory._fact(dict(preview=False,plans=dict(BACKUP=7),
              mission78=dict(kind='station',station='CART-C',operation='visit',outcome='OBSERVED')))
        self.assertEqual(legacy,dict(outcome='OBSERVED',room=None,issues=[],frames={},detours=[]))

    def test_real_blocked_controller_delivers_replan_without_issuing_motion(self):
        from tests_lab85 import Visit, recovery_inputs
        from as2_agent.agent.task_loop import TaskLoop
        from as2_agent.inspection.recovery_advice85 import RecoveryAdvice,answer,answer_stall
        v=Visit()
        v.setUp()
        self.addCleanup(v.doCleanups)
        h,step=v.blocked_bend()
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/"stall.enabled").write_text("fixed")
            atlas,jpeg=recovery_inputs()
            v.m.advice=RecoveryAdvice(folder,"CART-C",atlas)
            observe=v.m.observe
            v.m.observe=lambda r,b,j,**kw:observe(r,b,jpeg,**kw)
            loop=TaskLoop(Replies('{"choice":"SHIFT_RIGHT"}','{"choice":"HOLD"}','{"choice":"REPLAN"}'),
                          "检查小车",['CART'],False)
            for _ in range(130):
                step([.32,0])
                self.assertFalse(any(h.guard.last))
                if (folder/"recovery_request.json").is_file():
                    answer(folder,loop.model,loop=loop)
                if (folder/"stall_request.json").is_file():
                    break
            self.assertEqual(set(loop.events[0]["directions"]),{"SHIFT_LEFT","SHIFT_RIGHT","FORWARD","BACKUP"})
            self.assertEqual(loop.events[0]["choice"],"SHIFT_RIGHT")
            self.assertEqual(loop.events[1]["feedback"][-1]["result"],"NOT_EXECUTED")
            answer_stall(folder,loop)
            self.assertIsNotNone(v.m.route)
            step([.32,0])
            self.assertFalse(any(h.guard.last))
            self.assertIsNone(v.m.route)
            self.assertEqual(v.m.result()['task_decisions85'][-1]['choice'],'REPLAN')

    def test_incomplete_trigger_results_are_not_counted_as_real_choices(self):
        from as2_agent.agent.task_loop import TaskLoop
        loop=TaskLoop(Replies('{"choice":"REPLAN"}'),"检查小车",['CART'],False)
        loop.feedback("CART",dict(task_decisions85=[dict(state="REQUESTED"),dict(state="EXPIRED")]))
        self.assertEqual(loop.context("CART")["recent"][-1]["state"],"EXPIRED")
        self.assertNotIn("choice",loop.context("CART")["recent"][-1])

    def test_deferred_or_requested_home_does_not_rewrite_grants(self):
        from as2_agent.inspection.continuous85 import next_order
        plan=('CART-C','ROBOT-C','EXT-B-C','CART-C','HOME')
        with self.assertRaises(ValueError):
            next_order(plan,1,"CART-C",True)
        self.assertEqual(next_order(plan,3,"CART-C",True),plan)
        with self.assertRaises(ValueError):
            next_order(plan,2,"HOME",True)


if __name__ == '__main__':
    unittest.main()
