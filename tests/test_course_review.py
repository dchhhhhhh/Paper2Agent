from copy import deepcopy
import json
from unittest import TestCase

from paperflow.course import review as j


class CourseReview(TestCase):
    def setUp(self):
        self.files={"model.py":"x\ny"}
        self.core=j.preparation("dkd","mixed",self.files)
        self.reply={"items":[dict(id=k,points=17,candidate="model.py:1",
                      reference="mdistiller/distillers/DKD.py:4",reason="有分支计算，但未展示输入输出一致性的证据。")
                      for k in j.criteria("dkd","mixed")]}

    def test_paper_blind_and_code_no_points(self):
        high=j.preparation("dkd","paper",self.files)
        text=j.prompt(high,self.files,None)
        self.assertNotIn("mdistiller/",text)
        self.assertNotIn("74.56",text)
        self.assertIn("claim",text)
        low=j.preparation("dkd","code",self.files)
        self.assertEqual(len(low["criteria"]),4)
        self.assertNotIn("claim",json.dumps(low))
        with self.assertRaises(ValueError):
            j.validate("dkd",high,self.reply)

    def test_rejects_invalid_evidence_and_item_scores(self):
        self.assertEqual(len(j.validate("dkd",self.core,self.reply)),5)
        for key,bad in (("id","other"),("points",21),("points",True),("points",-1),
                        ("candidate","model.py:3"),("reference","model.py:1"),("reason","")):
            record=deepcopy(self.reply)
            record["items"][0][key]=bad
            with self.assertRaises(ValueError):
                j.validate("dkd",self.core,record)
        with self.assertRaises(ValueError):
            j.validate("dkd",self.core,{"items":self.reply["items"][:-1]})

    def test_binding_changes_on_every_material_change(self):
        for change in ({"model":"other"},{"candidate":{}},{"instruction":"different"},
                       {"reference":{}},{"criteria":[]},{"version":"new"}):
            self.assertNotEqual(j.fingerprint(self.core),j.fingerprint(self.core|change))
        with self.assertRaises(ValueError):
            j.prompt(self.core,{"model.py":"changed"},None)
