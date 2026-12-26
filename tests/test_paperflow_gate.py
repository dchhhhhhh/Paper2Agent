"""Local controller and tensor graph tests without datasets or model calls."""
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from paperflow.catalog import PROFILES, read, sha
from paperflow.generation import REPLAY, generate, repair, generation_request
from paperflow.operators import compile_part, inject, lower
from paperflow.store import Job
from paperflow.validation import decide, permit
from paperflow.workflow import authorize, verify
from paperflow.handoff import archive
from paperflow.portable import verify as verify_kit


def comparator(p):
    return (["real_training_window", "output_contract", "variable_attention", "encoder_residual_order",
             "sensor_permutation", "batch_independence", "cross_sensor_effect", "history_scale_restore"]
            if p.key == "itransformer" else ["tckd", "nckd", "teacher_student"])


def measurements(p, fail=False):
    row = lambda x: {"check": x, "status": "passed", "detail": "measurement"}
    observed = {k: row(k) for _, _, items in p.topics for k in items.split()}
    control = {k: row(k) for k in comparator(p)}
    extra = {}
    if fail and p.key == "dkd":
        observed["grad_NCKD"]["status"] = "failed"
        control["nckd"]["status"] = "failed"
        del control["teacher_student"]
        for name in ("N_target_zero", "edge_N_target_zero"):
            del observed[name]
        extra = {"oracle": {"nckd": {"value_passed": True, "gradient_passed": False}}}
    elif fail:
        observed["attention1"]["status"] = "failed"
        control["variable_attention"]["status"] = "failed"
    return (list(observed.values()), {"checks": list(control.values()), "report": extra,
                                     "status": "failed" if fail else "passed"})


def report(job, fail):
    rev = job.state["revision"]
    rows, test = measurements(job.profile, fail)
    from paperflow.differential import SEEDS
    whole = dict(analytic=1., coarse=1., fine=1., status="passed", unused=0, leaves=1)
    path = [dict(seed=s, whole=whole, local=[]) for s in SEEDS]
    return dict(**decide(job.profile, rows, test, path), checks=rows, control=test, revision=rev, gradients=path,
                model_sha256=job.token(f"r{rev}.py"), spec_sha256=job.token("spec.json"),
                verifier_sha256=job.get("spec.json")["verifier_sha256"])


def synthetic_task(folder, key, fault=True):
    job = Job.create(folder, key, fault=fault)
    pins = read(REPLAY.parent/"releases.json")[key]
    info = {"files": {k: {"sha256": val} for k, val in pins.items()}}
    job.put("inputs.json", info)
    job.put("spec.json", {"mechanisms": [{"id": k, "page": 1} for k, _, _ in job.profile.topics],
                           "profile": key, "verifier_sha256": sha(job.profile.program), "unresolved": [],
                           "inputs_sha256": job.token("inputs.json")})
    job.flush()
    return job


class ProgramTests(unittest.TestCase):
    def test_original_graph_source_and_mutation(self):
        for key, profile in PROFILES.items():
            recipe = read(REPLAY/(key+".json"))
            original = lower(profile, recipe["programs"])
            self.assertEqual(hashlib.sha256(original.encode()).hexdigest(), recipe["model"])
            changed = lower(profile, inject(profile, recipe["programs"]))
            self.assertNotEqual(original, changed)
            self.assertEqual(original, lower(profile, recipe["programs"]))

    def test_no_model_python_or_unknown_identifiers(self):
        for op, args in [("eval", ["q"]), ("swap", ["q;import os"]), ("swap", ["v0"]),
                         ("stop", ["__class__"]), ("sdpa", ["q", "k"])]:
            with self.subTest(op=op, args=args), self.assertRaises(ValueError):
                compile_part("attention", {"steps": [{"op": op, "args": args}], "outputs": ["v0"]})

    def test_type_and_size_limits(self):
        bad = {"op": "other_logp", "args": ["student_logits"]}
        with self.assertRaises(ValueError):
            compile_part("loss", {"steps": [bad], "outputs": []})
        with self.assertRaises(ValueError):
            compile_part("loss", {"steps": [bad]*37, "outputs": []})
        with self.assertRaises(ValueError):
            compile_part("attention", {"steps": [{"op": "swap", "args": ["q"]}], "outputs": ["k"]})

    def test_no_source_or_private_diagnostics_in_repair(self):
        with TemporaryDirectory() as d:
            job = synthetic_task(d, "dkd")
            job.state["events"].append({"message": "SECRET_REPORT"})
            job.put("secret.py", b"SECRET_SOURCE")
            with patch("paperflow.generation.read_paper", return_value=["Public page"]), \
                    patch("paperflow.generation.sha", return_value=job.get("inputs.json")["files"]["paper"]["sha256"]):
                prompt, _ = generation_request(job, ["loss"], retry=True)
            self.assertIn("Public page", prompt)
            for thing in ("SECRET_", "def dkd_components", "grad_NCKD", "student.pt", str(d),
                          "test_score", "T_mass", "teacher_weights", "model_sha256"):
                self.assertNotIn(thing, prompt)


class PolicyTests(unittest.TestCase):
    def test_offline_kit_is_allowlisted_and_tamper_evident(self):
        for key in PROFILES:
            with TemporaryDirectory() as d, patch("paperflow.validation.assert_inputs"), \
                    patch("paperflow.handoff.markdown", return_value="Test report"):
                job = synthetic_task(d, key, fault=False)
                (job.path/"calls/private").mkdir(parents=True)
                (job.path/"calls/private/prompt.txt").write_text("PRIVATE DATA", encoding="utf8")
                generate(job)
                job.put("r0.checks.json", report(job, False))
                job.put("permit.json", permit(job))
                job.flush()
                out = Path(d)/"kit"
                with ZipFile(io.BytesIO(archive(job))) as kit:
                    # Portable replay publishes a fresh v2 graph even for an older permit.
                    # These dependencies are imported inside measure() and verify_record().
                    for part in ("differential", "reconnect"):
                        self.assertIn(f"paperflow/{part}.py", kit.namelist())
                    self.assertTrue(all(not name.startswith(("/", "\\")) and ".." not in Path(name).parts
                                        for name in kit.namelist()))
                    self.assertFalse(any(name.endswith((".pdf",".pt",".pth",".txt")) and
                                         name != "requirements.txt" for name in kit.namelist()))
                    self.assertNotIn(b"PRIVATE DATA", b"".join(kit.read(n) for n in kit.namelist()))
                    kit.extractall(out)
                self.assertEqual(verify_kit(out)["model_sha256"], job.token("r0.py"))
                (out/"model.py").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    verify_kit(out)

    def test_full_checks_and_evidence_agreement(self):
        for profile in PROFILES.values():
            rows, other = measurements(profile)
            self.assertEqual(decide(profile, rows, other)["decision"], "pass")
            self.assertEqual(decide(profile, rows[1:], other)["decision"], "hold")
            rows[0]["status"] = "inconclusive"
            self.assertEqual(decide(profile, rows, other)["decision"], "hold")
            rows, _ = measurements(profile, True)
            self.assertEqual(decide(profile, rows, other)["decision"], "hold")
            self.assertEqual(decide(profile, *measurements(profile, True))["decision"], "repair")

    def test_mismatch_between_gradient_and_scalar_is_not_agreement(self):
        profile = PROFILES["dkd"]
        rows, other = measurements(profile, True)
        self.assertEqual(decide(profile, rows, other)["confirmed"], ["other"])
        other["report"]["oracle"]["nckd"] = {"value_passed": False, "gradient_passed": True}
        self.assertEqual(decide(profile, rows, other)["decision"], "hold")

    def test_missing_unrelated_check_blocks_automatic_edit(self):
        p = PROFILES["dkd"]
        rows, control = measurements(p, True)
        partial = [row for row in rows if row["check"] != "temperature"]
        self.assertEqual(decide(p, partial, control)["decision"], "hold")
        with self.assertRaises(ValueError):
            decide(p, rows+[rows[0]], control)
        with self.assertRaises(ValueError):
            decide(p, [], control)

    def test_repair_retest_provenance_and_tamper_detection(self):
        for key in PROFILES:
            with TemporaryDirectory() as d, patch("paperflow.validation.assert_inputs"):
                job = synthetic_task(d, key)
                generate(job)
                first = report(job, True)
                job.put("r0.checks.json", first)
                job.flush()
                with self.assertRaises(ValueError):
                    permit(job)
                repair(job, first)
                self.assertNotEqual(job.token("r0.py"), job.token("r1.py"))
                self.assertEqual(job.get("r1.source.json")["evidence_sha256"], job.token("r0.checks.json"))
                with self.assertRaises(ValueError):
                    permit(job)
                job.put("r1.checks.json", report(job, False))
                self.assertEqual(permit(job)["revision"], 1)
                job.file("r1.py").write_bytes(b"print('modified')")
                with self.assertRaises(ValueError):
                    permit(job)

    def test_no_gate_after_failed_worker(self):
        with TemporaryDirectory() as d, patch("paperflow.workflow.cpu", side_effect=TimeoutError()):
            job = synthetic_task(d, "dkd")
            generate(job)
            with self.assertRaises(TimeoutError):
                verify(job)
            self.assertFalse(job.has("permit.json"))
            self.assertFalse(job.has("r0.checks.json"))

    def test_bounded_repair_and_resume(self):
        with TemporaryDirectory() as d, patch("paperflow.workflow.input_check", return_value=True), \
                patch("paperflow.workflow.cpu", side_effect=lambda j, _: report(j, True)) as worker:
            job = synthetic_task(d, "itransformer")
            self.assertFalse(authorize(job, through="first_check"))
            self.assertEqual(job.state["status"], "repair_pending")
            reopened = Job(job.path)
            self.assertFalse(authorize(reopened))
            self.assertEqual(worker.call_count, 3)
            self.assertEqual(reopened.state["revision"], 2)
            self.assertEqual(reopened.state["status"], "needs_review")
            self.assertFalse(reopened.has("permit.json"))

    def test_evidence_substitution_rejected(self):
        with TemporaryDirectory() as d, patch("paperflow.validation.assert_inputs"):
            job = synthetic_task(d, "dkd", fault=False)
            generate(job)
            good = report(job, False)
            job.put("r0.checks.json", dict(good, model_sha256="another model"))
            with self.assertRaises(ValueError):
                permit(job)


if __name__ == "__main__":
    unittest.main()
