"""Exercise the actual two CPU histories without loading a neural network."""
from datetime import datetime
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase

from paperflow.course import execution
from paperflow.catalog import ROOT, read, sha

P0 = ROOT / "evidence/p0_live"


def inspect(path, budget=3600, profile="dkd"):
    data = execution.inspect_run(path, profile=profile, budget_seconds=budget)
    json.dumps(data, allow_nan=False)
    return data


class CourseExecution(TestCase):
    def test_two_published_scopes_use_actual_full_test_counts(self):
        for key, metric, value, seconds in (
            ("itransformer", "MSE", .48807391010105955, 681),
            ("dkd", "Top-1", 17.84, 1745)
        ):
            with self.subTest(key):
                path = P0/key
                row = inspect(path, seconds, key)
                self.assertTrue(row["success"] and all(row["checks"].values()))
                self.assertEqual((row["metric"], row["value"]), (metric,value))
                self.assertEqual(row["elapsed_seconds"], seconds)
                self.assertEqual(row["source"], "archive")
                self.assertFalse(row["raw_artifacts_verified"])
                for name, digest in row["evidence"].items():
                    self.assertFalse(Path(name).is_absolute())
                    self.assertEqual(sha(path/name), digest)

    def test_budget_is_required_even_when_result_is_valid(self):
        for bad in (None, 0, True, float("nan"), float("inf"), 1744):
            with self.subTest(bad):
                row = inspect(P0/"dkd", bad)
                self.assertFalse(row["success"] or row["checks"]["within_budget"])
                self.assertTrue(row["checks"]["valid_metric"])
                self.assertTrue(row["reasons"])

    def test_unsupported_scope_missing_file_and_mismatched_profile(self):
        self.assertFalse(inspect(P0/"itransformer")["success"])
        with self.assertRaises(ValueError):
            inspect(P0/"dkd", profile="unregistered")
        with TemporaryDirectory() as directory:
            self.assertEqual(inspect(directory)["source"], "missing")
            (Path(directory)/"task.json").write_bytes(b"{")
            self.assertFalse(inspect(directory)["success"])

    def test_release_source_log_and_verification_are_not_interchangeable(self):
        for name in ("permit.json", "r1.py", "r1.diff", "r0.json",
                     "training/verification.json", "training/workflow.jsonl"):
            with self.subTest(name), TemporaryDirectory() as folder:
                path = shutil.copytree(P0/"dkd", Path(folder)/"dkd")
                with (path/name).open("ab") as file:
                    file.write(b" ")
                result = inspect(path)
                self.assertFalse(result["success"] or result["checks"]["artifacts"])
                self.assertIsNone(result["value"])
                self.assertTrue(result["reasons"])

    def test_gate_only_and_interrupted_do_not_pass(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"replay/independent"
            path.mkdir(parents=True)
            for stage,status in (("verify","eligible"),("train","interrupted"),("train","running")):
                data = {"stage":stage,"status":status,"profile":"dkd"}
                (path/"task.json").write_text(json.dumps(data), encoding="utf8")
                r = inspect(path)
                self.assertEqual(r["source"], "local")
                self.assertFalse(r["success"] or r["checks"]["no_fatal_error"])
                self.assertIsNone(r["elapsed_seconds"])
                self.assertIsNone(r["value"])

    def test_cannot_relabel_archived_receipts_as_new_local_training(self):
        with TemporaryDirectory() as folder:
            target = Path(folder)/"replay/independent"
            src = P0/"dkd"
            artifacts = target/"artifacts"
            artifacts.mkdir(parents=True)
            for f in src.iterdir():
                if f.is_file():
                    shutil.copyfile(f, artifacts/f.name)
            shutil.copytree(src/"training", target/"training/cpu")
            data = dict(stage="test", status="completed", profile="dkd", revision=1,
                        result=read(src/"result.json"), events=read(src/"lineage.json")["child_timeline"],
                        assets={file.name:sha(file) for file in artifacts.iterdir()})
            (target/"task.json").write_text(json.dumps(data), encoding="utf8")
            result = inspect(target)
            self.assertEqual(result["source"], "local")
            self.assertFalse(result["success"] or result["raw_artifacts_verified"])
            self.assertIn("student.pt", result["reasons"][0])

    def test_incomplete_training_and_corrupt_sums_are_independently_rejected(self):
        pins = read(ROOT/"paperflow/releases.json")
        for key, scorer in (("dkd",execution._dkd), ("itransformer",execution._traffic)):
            with self.subTest(key):
                folder = P0/key
                result = read(folder/"result.json")
                data = execution._records(execution._Files(folder),result,key,False)
                begin,end = execution._timeline(read(folder/"lineage.json")["child_timeline"])
                scorer(data,result,pins[key],begin,end)
                wrong = dict(result, value=result["value"]+.001)
                with self.assertRaises(ValueError):
                    scorer(data,wrong,pins[key],begin,end)
                if key == "dkd":
                    data["frozen.json"]["updates"] -= 1
                else:
                    data["training.jsonl"] = [e for e in data["training.jsonl"]
                                              if not (e["event"]=="epoch" and e["epoch"]==2)]
                with self.assertRaises(ValueError):
                    scorer(data,result,pins[key],begin,end)

    def test_fatal_event_bad_clock_and_training_before_gate_do_not_pass(self):
        events = read(P0/"dkd/lineage.json")["child_timeline"][-3:]
        start,end = execution._timeline(events)
        self.assertEqual(start,datetime.fromisoformat(events[-2]["time"]))
        self.assertGreater(end,start)
        with self.assertRaises(ValueError):
            execution._timeline(events[1:])
        with self.assertRaises(ValueError):
            execution._timeline(events[:-1]+[dict(events[1],status="failed"),events[-1]])
        with self.assertRaises(ValueError):
            execution._timeline(events[:-1]+[dict(events[-1],time=events[0]["time"])])


def fixture(folder, profile):
    """Simulate collect.py's file layout in a temporary folder using old test data.

    These synthetic indices are for testing the adapter only. They are not
    independent training results. No weights, datasets or model calls needed.
    """
    from zipfile import ZipFile
    case = "traffic96" if profile == "itransformer" else "dkd"
    src = P0/profile
    study = ROOT/"evidence/accuracy/paths-v2"/case.replace("96","")
    artifacts = folder/"artifacts"
    artifacts.mkdir()

    def save(path, obj):
        path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")
        return sha(path)

    with ZipFile(ROOT/"acceptance"/f"{case}-cpu.zip") as kit:
        (folder/"manifest.json").write_bytes(kit.read("manifest.json"))
        (artifacts/"r0.py").write_bytes(kit.read("model.py"))
        (artifacts/"r0.json").write_bytes(kit.read("program.json"))
        spec = json.loads(kit.read("spec.json"))
    shutil.copyfile(src/"inputs.json", artifacts/"inputs.json")
    spec.update(origin="portable", inputs_sha256=sha(artifacts/"inputs.json"))
    spec_hash = save(artifacts/"spec.json", spec)
    meta, checks = (read(study/f"r1.{suffix}.json") for suffix in ("source","checks"))
    meta.update(revision=0, origin="portable", spec_sha256=spec_hash)
    checks.update(revision=0, spec_sha256=spec_hash)
    chain = dict(source=save(artifacts/"r0.source.json", meta),
                 checks=save(artifacts/"r0.checks.json", checks))
    permit = dict(read(src/"permit.json"), revision=0, chain=[chain], spec_sha256=spec_hash)
    result = read(src/"result.json")
    result["permit_sha256"] = save(artifacts/"permit.json", permit)
    train = folder/"training"/result["folder"]
    shutil.copytree(src/"training", train)
    if profile == "dkd":
        log = train/"workflow.jsonl"
        inputs = read(train/"inputs.json")
        save(train/"inputs.json", dict(inputs, permit=result["permit_sha256"]))
    else:
        log = train/"training.jsonl"
        save(train.parent/"current.json", dict(attempt=1))
        shutil.copyfile(artifacts/"permit.json", train/"release.json")
    # Simulate the same scores on a later day in the temporary directory.
    log.write_bytes(log.read_bytes().replace(b"2026-12-26T",b"2026-12-27T"))
    result["files"].update({f.name:sha(f) for f in train.iterdir()})
    save(artifacts/"result.json",result)
    events = read(src/"lineage.json")["child_timeline"][-3:]
    for event in events:
        event["time"] = event["time"].replace("2026-12-26T","2026-12-27T")
    events[0]["revision"] = 0
    events.insert(0,dict(stage="generation",status="ready",origin="portable",time=events[0]["time"],
                         revision=0,model_sha256=permit["model_sha256"]))
    save(folder/"task.json", dict(profile=profile,id="independent",events=events,mode="reviewed",
                                   status="completed",stage="test",fault=False,revision=0,result=result,
                                   assets={f.name:sha(f) for f in artifacts.iterdir()}))
    packages = dict.fromkeys(("scipy","pandas","pypdf","scikit-learn"),"test")
    packages.update(torch="2.5.1+cpu", numpy="2.1.2")
    save(folder/"environment.json",dict(os="test",release="test",cpu="test",python="3.12.5",packages=packages))


class IndependentReceipts(TestCase):
    def test_explicit_receipt_opt_in_does_not_claim_local_verification(self):
        for key in ("dkd", "itransformer"):
            with self.subTest(key), TemporaryDirectory() as out:
                path = Path(out)
                fixture(path,key)
                for arg in ({}, {"allow_receipt":1}):
                    row = execution.inspect_run(path, profile=key, budget_seconds=3600, **arg)
                    self.assertFalse(row["success"] or row["raw_artifacts_verified"])
                    self.assertIn("轻量回执",row["reasons"][0])
                row = execution.inspect_run(path, profile=key, budget_seconds=3600, allow_receipt=True)
                self.assertTrue(row["success"],row["reasons"])
                self.assertTrue(row["receipt_only"])
                self.assertEqual(row["source"],"receipt")
                self.assertFalse(row["raw_artifacts_verified"])
                self.assertEqual(row["model_sha256"],read(path/"manifest.json")["model_sha256"])
                self.assertEqual(row["value"],read(P0/key/"result.json")["value"])
                self.assertEqual(row["evidence"]["environment.json"],sha(path/"environment.json"))
                self.assertEqual(row["evidence"]["manifest.json"],sha(path/"manifest.json"))
                short = execution.inspect_run(path, profile=key, budget_seconds=1, allow_receipt=True)
                self.assertFalse(short["success"] or short["checks"]["within_budget"])
                archive = execution.inspect_run(P0/key, profile=key, budget_seconds=3600, allow_receipt=True)
                self.assertEqual(archive,inspect(P0/key,profile=key))
                self.assertFalse(archive["receipt_only"])

    def test_invalid_release_or_inconsistent_receipt_fails_even_when_enabled(self):
        for name in ("manifest.json","environment.json","artifacts/r0.py","artifacts/r0.checks.json",
                     "training/cpu/verification.json","training/cpu/workflow.jsonl",
                     "training/attempt-001/release.json","training/current.json","task.json"):
            key = "itransformer" if name.startswith(("training/attempt","training/current")) else "dkd"
            with self.subTest(name), TemporaryDirectory() as out:
                root = Path(out)
                fixture(root,key)
                f = root/name
                if name == "task.json":
                    f.write_text(json.dumps(dict(read(f), id="old-run")), encoding="utf8")
                elif name == "environment.json":
                    f.write_bytes(b"{}")
                elif name == "training/current.json":
                    f.write_bytes(b'{"attempt": 2}')
                else:
                    f.write_bytes(f.read_bytes()+b" ")
                row = execution.inspect_run(root, profile=key, budget_seconds=3600, allow_receipt=True)
                self.assertFalse(row["success"] or row["raw_artifacts_verified"])
                self.assertTrue(row["receipt_only"] and row["reasons"])

    def test_self_consistent_receipt_cannot_change_training_inputs(self):
        # Rebuild all submitted hashes so only the independent release pins can catch drift.
        for key, fields in (("dkd", ("config", "card", "trainer", "seed")),
                            ("itransformer", ("card_sha256", "loader_sha256", "paper_sha256"))):
            for field in fields:
                with self.subTest(key, field=field), TemporaryDirectory() as out:
                    root = Path(out)
                    fixture(root, key)
                    task = read(root/"task.json")
                    result = task["result"]
                    folder = root/"training"/result["folder"]
                    if key == "dkd":
                        log = folder/"inputs.json"
                        data = read(log)
                        data[field] = 0 if field == "seed" else "0"*64
                        log.write_text(json.dumps(data), encoding="utf8")
                    else:
                        log = folder/"training.jsonl"
                        start, rest = log.read_bytes().split(b"\n", 1)
                        first = dict(json.loads(start), **{field:"0"*64})
                        log.write_bytes(json.dumps(first).encode()+b"\n"+rest)
                    result["files"][log.name] = sha(log)
                    artifact = root/"artifacts/result.json"
                    artifact.write_text(json.dumps(result), encoding="utf8")
                    task["assets"]["result.json"] = sha(artifact)
                    (root/"task.json").write_text(json.dumps(task), encoding="utf8")
                    row = execution.inspect_run(root, profile=key, budget_seconds=3600, allow_receipt=True)
                    self.assertFalse(row["success"] or row["checks"]["valid_metric"])
                    self.assertIn("训练程序" if field == "trainer" else "训练输入", row["reasons"][0])

    def test_old_log_cannot_be_forwarded_as_new_execution(self):
        with TemporaryDirectory() as out:
            root = Path(out)
            fixture(root,"dkd")
            log = root/"training/cpu/workflow.jsonl"
            shutil.copyfile(P0/"dkd/training/workflow.jsonl",log)
            task = read(root/"task.json")
            task["result"]["files"][log.name] = sha(log)
            result = root/"artifacts/result.json"
            result.write_text(json.dumps(task["result"]), encoding="utf8")
            task["assets"]["result.json"] = sha(result)
            (root/"task.json").write_text(json.dumps(task), encoding="utf8")
            row = execution.inspect_run(root, profile="dkd", budget_seconds=3600, allow_receipt=True)
            self.assertFalse(row["success"])
            self.assertIn("历史训练记录",row["reasons"][0])
