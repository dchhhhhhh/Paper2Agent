"""Keep the pinned run reproducible without accepting newer task contracts."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_experiment as flow
from task_input import InputProblem
from traffic_baseline import analysis_prompt, generation_prompt, load_task


class TrafficBoundaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.card = self.root / "task.json"
        example = ROOT / "examples/itransformer_traffic/task.json"
        self.data = json.loads(example.read_text(encoding="utf-8-sig"))
        for field, contents in (("paper_path", b"%PDF-"), ("data_path", b"date,OT"),
                                ("dataloader_path", b"# loader")):
            self.data[field] = field
            (self.root / field).write_bytes(contents)

    def write_card(self):
        self.card.write_text(json.dumps(self.data), encoding="utf-8")

    def test_unversioned_card_keeps_strict_baseline_scope(self):
        self.write_card()
        task = load_task(self.card)
        self.assertEqual((task.lookback_len, task.label_len, task.pred_len), (96, 48, 96))
        self.data["experiment"]["method"] = "another model"
        self.write_card()
        with self.assertRaises(InputProblem) as caught:
            load_task(self.card)
        self.assertEqual(caught.exception.status, "invalid_task")
        self.assertEqual(caught.exception.issues[0]["field"], "experiment.method")

    def test_even_matching_parameters_cannot_bypass_version_boundary(self):
        for version in (None, 0, 2, "future"):
            with self.subTest(version=version):
                self.data["schema_version"] = version
                self.write_card()
                with self.assertRaises(InputProblem) as caught:
                    load_task(self.card)
                self.assertEqual(caught.exception.status, "unsupported_stage")
                self.assertEqual(caught.exception.task_id, self.data["task_id"])
                self.assertEqual(caught.exception.issues[0]["field"], "schema_version")

    def test_versioned_card_stops_before_model_or_training_dispatch(self):
        from compare_method_checks import compare
        from experiment_runner import fit
        from method_checks import check_model
        from quality_pilot import judge, release

        self.data["schema_version"] = 2
        self.write_card()
        args = SimpleNamespace(card=self.card, run=self.root / "run")
        stages = [(action, (args,)) for action in (flow.generate, flow.assess, flow.repair, flow.train)]
        stages.extend([(fit, (args, None)), (compare, (self.card,)),
                       (check_model, (self.root / "model.py", {}, self.card)),
                       (judge, (args.run, self.card, None)), (release, (args.run, self.card))])
        with patch.object(flow, "invoke_model") as call, patch.object(flow.subprocess, "run") as dispatch:
            for action, parameters in stages:
                with self.subTest(stage=action.__name__):
                    with self.assertRaises(InputProblem) as caught:
                        action(*parameters)
                    self.assertEqual(caught.exception.status, "unsupported_stage")
            call.assert_not_called()
            dispatch.assert_not_called()
        self.assertFalse(args.run.exists())

    def test_prompt_text_matches_archived_reviewed_run(self):
        run = ROOT / "runs/quality_reviewed_01"

        def recorded(stage):
            path = next((run / "calls").glob(f"{stage}-*/prompt.txt"))
            return path.read_text(encoding="utf8").split("\n\n", 1)[1]

        original = recorded("analysis")
        pages = original[original.index("[PDF page "):]
        self.assertEqual(analysis_prompt(self.data["experiment"], pages), original)
        spec = (run / "paper_spec.json").read_text(encoding="utf8")
        config = json.loads((run / "config.json").read_text(encoding="utf8"))
        self.assertEqual(generation_prompt(spec, config), recorded("generation"))
