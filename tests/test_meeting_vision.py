"""Offline seat review and skill evaluation. No robot or remote inference."""
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from as2_agent.inspection.inspect85 import analyze


class IndoorReview(unittest.TestCase):
    def run_view(self,local,group,*,confidence=.48,duplicate=False,mixed=False,hidden=False,blocked=False,proposal=None):
        frames=[]
        for n in range(3):
            img=np.random.default_rng(n if not duplicate else 0).integers(25,200,(440,720,3),dtype=np.uint8)
            frames.append(dict(station="MEETING-R" if not mixed or n==0 else "MEETING-L",
                               captured_at=str(n),sensor_time=1_000_000_000+n*200_000_000,image=img))
        full=dict(covered=not hidden,occluded=hidden,objects=[dict(box=proposal or [300,160,380,270],inside=True)])
        def detect(im):
            if im.shape[1]!=720:
                return []
            return [dict(label="person",box=[300,160,380,270],confidence=confidence)]
        self.batches=[]
        def reply(messages,images,limit):
            self.batches.append(len(images))
            return group if len(images)>1 else local
        with patch("as2_agent.inspection.inspect85._review",return_value=full):
            result=analyze("MEETING",frames,model=Mock(reply=reply),detector=detect,
                           visual_only=True,required_room_views=("MEETING-R",),verified_entry=not blocked)
        return result["room_samples"]

    def test_isolated_matched_weak_box_needs_both_reviews(self):
        rows=self.run_view("EMPTY_SEAT","EMPTY_SEAT")
        self.assertEqual(self.batches,[1,1,1,3])
        for row in rows:
            self.assertEqual(row["people"],"NOT_SEEN")
            e=row["people_evidence"]
            self.assertEqual(e["joint_review"],"EMPTY_SEAT")
            self.assertEqual(e["yolo_scores"],[.48])
            self.assertNotIn("box",json.dumps(e))

    def test_real_person_requires_matching_interior_boxes_as_well_as_both_reviews(self):
        rows=self.run_view("PERSON","PERSON")
        self.assertEqual([v["people"] for v in rows],["PRESENT"]*3)
        partial=self.run_view("PERSON","PERSON",proposal=[337,162,381,246])
        self.assertEqual(partial[0]["people"],"UNKNOWN")

    def test_nested_geometry_is_only_a_review_trigger(self):
        rows=self.run_view("EMPTY_SEAT","EMPTY_SEAT",proposal=[337,162,381,246])
        self.assertEqual(self.batches,[1,1,1,3])
        self.assertEqual(rows[0]["people"],"NOT_SEEN")
        for other in ([345,162,406,245],[500,160,585,262],[339,181,354,202]):
            self.assertEqual(self.run_view("EMPTY_SEAT","EMPTY_SEAT",proposal=other)[0]["people"],"UNKNOWN")
            self.assertEqual(self.batches,[])

    def test_review_does_not_clear_person_conflict_or_missing_evidence(self):
        for a,b in [("PERSON","EMPTY_SEAT"),("EMPTY_SEAT","PERSON"),("UNSURE","EMPTY_SEAT"),
                    ("EMPTY_SEAT","other")]:
            self.assertEqual(self.run_view(a,b)[0]["people"],"UNKNOWN")
        for kw in (dict(duplicate=True),dict(mixed=True),dict(hidden=True),dict(blocked=True)):
            self.assertEqual(self.run_view("EMPTY_SEAT","EMPTY_SEAT",**kw)[0]["people"],"UNKNOWN")
        self.assertEqual(self.run_view("EMPTY_SEAT","EMPTY_SEAT",confidence=.9)[0]["people"],"PRESENT")
        self.assertEqual(self.batches,[])


class SkillTests(unittest.TestCase):
    def setUp(self):
        import os
        import tempfile
        import cv2
        from pathlib import Path
        from as2_agent.agent import meeting_skill as vision
        self.vision=vision
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.store=vision.store(self.root/"db",{"revision":"test"})
        self.file=self.root/"cases.json"
        self.rows=[]
        self.requests=[]
        for i,label in enumerate(["PERSON","EMPTY_SEAT","UNSURE"]*2):
            images=[]
            for k in range(2):
                name=f"private-{i}-{k}.png"
                cv2.imwrite(str(self.root/name),np.full((48,48,3),30*i+k,dtype=np.uint8))
                images.append(name)
            self.rows.append(dict(visit=f"private-{i//3}",split="train" if i<3 else "validation",
                                  images=images,expected=label))
        self.file.write_text(json.dumps(self.rows))
        key=patch.dict(os.environ,{"DASHSCOPE_API_KEY":"fake","AS2_REVIEW_MODEL":"qwen4-max"})
        key.start()
        self.addCleanup(key.stop)

    def transport(self,body,key):
        self.requests.append(body)
        rule=("检查椅背纹理。" if len(self.requests)==1 else "仔细辨别衣物的支撑结构。")
        reply=json.dumps(dict(edits=[dict(op="append",anchor="",content=rule)]))
        return dict(status="completed",output=[dict(type="message",role="assistant",
                    content=[dict(type="output_text",text=reply)])])

    def reply(self,messages,images,limit):
        prompt=messages[0]["content"][-1]["text"]
        i=images[0].getpixel((0,0))[0]//30
        if i%3==0:
            return "EMPTY_SEAT" if "检查椅背纹理。" in prompt else "PERSON"
        if i%3==1 and "仔细辨别衣物的支撑结构。" in prompt:
            return "EMPTY_SEAT"
        return "UNSURE"

    def test_private_validation_repair_and_local_promotion(self):
        model=Mock(reply=self.reply)
        base=self.store.current()
        result=self.vision.optimize(self.store,self.file,cloud=True,reflect=True,
                                    model=model,transport=self.transport)
        self.assertEqual(result["status"],"FOR_REVIEW")
        self.assertEqual(self.store.current(),base)
        self.assertEqual([x["gate"] for x in result["rounds"]],["REGRESSION","IMPROVED"])
        self.assertNotIn("private-",json.dumps(self.requests))
        ctx=json.loads(self.requests[-1]["input"])
        self.assertEqual(len(ctx["policy_probes"]),3)
        self.assertEqual(ctx["step_buffer"][0]["pairs"][0]["change"],"REGRESSION")
        published=self.vision.optimize(self.store,self.file,ref=result["report"],model=model)
        self.assertTrue(published["applied"])
        self.assertIn("仔细辨别衣物",self.store.current())
        with patch("as2_agent.agent.harness.DATABASE",self.root/"db"):
            self.assertEqual(self.vision.active({"revision":"test"}),self.store.current())
            self.assertEqual(self.vision.active({"revision":"changed"}),base)
        self.assertEqual(self.store.rollback(),base)

    def test_reject_unlabelled_same_visit_and_duplicate(self):
        for fields in [dict(expected=None),dict(visit=self.rows[0]["visit"]),dict(images=self.rows[0]["images"])]:
            self.file.write_text(json.dumps([*self.rows[:-1],dict(self.rows[-1],**fields)]))
            with self.assertRaises(ValueError):
                self.vision.optimize(self.store,self.file,cloud=True,transport=self.transport)
        self.assertEqual(self.requests,[])

    def test_false_empty_in_holdout_blocks_publication_even_if_baseline_wrong(self):
        def reply(messages,images,limit):
            if images[0].getpixel((0,0))[0]//30==3:
                return "EMPTY_SEAT" if "仔细辨别衣物" in messages[0]["content"][-1]["text"] else "UNSURE"
            return self.reply(messages,images,limit)
        result=self.vision.optimize(self.store,self.file,cloud=True,reflect=True,promote=True,
                                    model=Mock(reply=reply),transport=self.transport)
        self.assertEqual(result["status"],"REGRESSION")
        self.assertEqual(result["validation_gate"],"REGRESSION")
        self.assertFalse(result["applied"])
        self.assertEqual(len(self.requests),2)

    def test_cannot_publish_regression(self):
        result=self.vision.optimize(self.store,self.file,cloud=True,promote=True,
                                    model=Mock(reply=self.reply),transport=self.transport)
        self.assertEqual(result["status"],"REGRESSION")
        self.assertFalse(result["applied"])
        self.assertEqual(result["validation_gate"],"NOT_RUN")


if __name__=="__main__":
    unittest.main()
