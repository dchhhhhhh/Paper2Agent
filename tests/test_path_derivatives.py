import copy
from pathlib import Path
from unittest import TestCase

import torch
from paperflow.catalog import read, PROFILES, ROOT
from paperflow.generation import REPLAY
from paperflow.differential import exercise, measure, conclusion, classify, SEEDS
from paperflow.operators import gradient_variant, insert_edge, lower
from paperflow.validation import decide


class Derivatives(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.before)

    def original(self,key):
        return read(REPLAY/(key+".json"))["programs"]

    def test_plain_and_traced_have_original_forward(self):
        for key, p in PROFILES.items():
            normal=self.original(key)
            self.assertEqual(lower(p,normal).encode(),(ROOT/"evidence/p0_live"/key/"r1.py").read_bytes())
            r=exercise(p,normal)
            self.assertEqual(conclusion(r)["status"],"passed")
            self.assertTrue(all(not row["local"] for row in r))

    def test_cut_keeps_differentiable_outputs(self):
        for key, p in PROFILES.items():
            variant=gradient_variant(p,self.original(key))
            observations=exercise(p,variant)
            self.assertTrue(all(r["whole"]["unused"]==0 for r in observations))
            g=conclusion(observations)
            self.assertEqual(g["status"],"failed")
            self.assertEqual(g["parts"],["attention" if key=="itransformer" else "loss"])
            if key=="itransformer":
                controls=read(ROOT/"evidence/p0_live"/key/"normal.checks.json")
                self.assertEqual(decide(p,controls["checks"],controls["control"],observations)["decision"],"repair")

    def test_report_only_the_inner_operation(self):
        p=PROFILES["itransformer"]
        model=self.original(p.key)
        block=model["block"]
        model["block"]=insert_edge(block,len(block["steps"]),0,["stop"])
        output=conclusion(exercise(p,model))
        self.assertEqual(output["parts"],["block"])

    def test_inconclusive_on_noise_or_zero_response(self):
        self.assertEqual(classify(0.,0.,0.),"inconclusive")
        self.assertEqual(classify(0.,1.,.52),"inconclusive")
        self.assertEqual(classify(float('nan'),0.,1.),"inconclusive")
        p=PROFILES["itransformer"]
        obs=exercise(p,gradient_variant(p,self.original(p.key)))
        with self.assertRaises(ValueError):
            conclusion(obs[:1])
        changed=copy.deepcopy(obs)
        changed[0]["whole"]["status"]="passed"
        with self.assertRaises(ValueError):
            conclusion(changed)
        obs[0]["local"]=[]
        self.assertEqual(conclusion(obs)["status"],"inconclusive")
        examples=read(ROOT/"evidence/p0_live"/p.key/"normal.checks.json")
        self.assertEqual(decide(p,examples["checks"],examples["control"],obs)["decision"],"hold")

    def test_rng_restoration_and_gradient_disagreement(self):
        state=torch.get_rng_state().clone()
        x=torch.tensor([1.,2.],dtype=torch.float64,requires_grad=True)
        initial=x.detach().clone()
        for s in SEEDS:
            def fn():
                return (torch.rand_like(x)*(x.square()+x.detach())).sum()
            self.assertEqual(measure(fn,[x],s)["status"],"failed")
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertTrue(torch.equal(initial,x))
        self.assertIsNone(x.grad)

    def test_equivalent_paths_and_frozen_inputs(self):
        for key,p in PROFILES.items():
            g=self.original(key)
            if key=="itransformer":
                g["attention"]=insert_edge(g["attention"],0,1,["swap","swap"])
            else:
                g["loss"]=insert_edge(g["loss"],0,0,["stop_logits"])
            self.assertEqual(conclusion(exercise(p,g))["status"],"passed")
