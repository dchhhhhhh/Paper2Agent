"""Reconstruct P0 graph, repair, gate and arithmetic from the shareable receipts only."""
from __future__ import annotations

import difflib
import json
import math
from pathlib import Path

from paperflow.catalog import PROFILES, read, sha
from paperflow.generation import REPLAY, TARGETS, locations
from paperflow.operators import inject, lower
from paperflow.validation import decide

HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(profile):
    folder = HERE/profile.key
    get = lambda name: read(folder/name)
    file_sha = lambda name: sha(folder/name)
    spec, inputs = get("spec.json"), get("inputs.json")
    permit, lineage = get("permit.json"), get("lineage.json")
    reviewed = get("review.json")
    require(spec["inputs_sha256"] == file_sha("inputs.json") == permit["inputs_sha256"], "inputs")
    require(file_sha("spec.json") == permit["spec_sha256"] == lineage["parent"]["spec"], "spec")
    require(spec["profile"] == permit["profile"] == profile.key and not spec["unresolved"], "release")
    require(spec["verifier_sha256"] == sha(profile.program) == inputs["files"]["verifier"]["sha256"],
            "verifier")
    require(inputs["files"]["config"]["sha256"] == sha(profile.settings), "settings")
    require(inputs["files"]["task"]["sha256"] == sha(profile.card), "task")
    require(not inputs["issues"] and spec["origin"] == "live"
            and inputs["files"]["api"]["sha256"] == sha(profile.api)
            and inputs["files"]["base"]["sha256"] == sha(profile.candidate), "issued interface")
    require(permit["revision"] == 1 and len(permit["chain"]) == 2
            and permit["scope"] == profile.scope, "scope")
    require([(row["id"], row["expected_checks"]) for row in spec["mechanisms"]]
            == [(k, checks.split()) for k, _, checks in profile.topics], "coverage")
    for mechanism in spec["mechanisms"]:
        require(all(mechanism[k] == v for k,v in reviewed["requirements"][mechanism["id"]].items()),
                "semantic review")
    require(not reviewed["unresolved"] and reviewed["review"] == spec["review"], "unresolved review")
    recipe = read(REPLAY/(profile.key+".json"))
    normal = recipe["programs"]
    require(recipe["paper"] == inputs["files"]["paper"]["sha256"], "paper version")
    require(get("r0.json") == inject(profile, normal), "controlled mutation")
    require(get("r1.json") == normal, "mismatch against the normal control")
    expected = ["repair", "pass"]
    outcomes = []
    for i, decision in enumerate(expected):
        prefix = f"r{i}"
        program, source, report = (get(prefix+ext) for ext in (".json",".source.json",".checks.json"))
        code = lower(profile, program)
        require((folder/(prefix+".py")).read_bytes() == code.encode(), "lowering")
        require(source["base_sha256"] == inputs["files"]["base"]["sha256"]
                and source["symbols"] == locations(profile, code), "source map")
        require(source["graph_sha256"] == file_sha(prefix+".json"), "graph")
        require(source["model_sha256"] == report["model_sha256"] == file_sha(prefix+".py"), "model")
        require(source["revision"] == report["revision"] == i, "revision")
        require(report["spec_sha256"] == source["spec_sha256"] == permit["spec_sha256"], "spec link")
        require(report["verifier_sha256"] == spec["verifier_sha256"], "verifier link")
        require(permit["chain"][i] == {"source": file_sha(prefix+".source.json"),
                                      "checks": file_sha(prefix+".checks.json")}, "chain")
        decision_now = decide(profile, report["checks"], report["control"])
        require(all(report[k] == v for k,v in decision_now.items()) and decision_now["decision"] == decision,
                "eligibility")
        outcomes.append((decision, len(report["checks"])))
    changed = {k for k, value in get("r0.json").items() if normal[k] != value}
    require(source["origin"] == "live_repair" and get("r0.source.json")["origin"] == "controlled_negative"
            and changed == set(source["parts"]) == {TARGETS[k] for k in get("r0.checks.json")["confirmed"]},
            "repair scope")
    delta = "".join(difflib.unified_diff((folder/"r0.py").read_text(encoding="utf8").splitlines(True),
                                         code.splitlines(True), "r0.py", "r1.py"))
    require(delta.encode() == (folder/"r1.diff").read_bytes(), "source diff")
    require(source["evidence_sha256"] == file_sha("r0.checks.json")
            and source["diff_sha256"] == file_sha("r1.diff")
            and source["previous_sha256"] == file_sha("r0.py"), "revision links")
    base = get("normal.checks.json")
    require(decide(profile, base["checks"], base["control"])["decision"] == "pass", "control failed")
    require(base["spec_sha256"] == permit["spec_sha256"] and base["verifier_sha256"] == spec["verifier_sha256"]
            and base["checks"] == report["checks"] and base["control"] == report["control"], "paired control")
    result = get("result.json")
    require(result["permit_sha256"] == file_sha("permit.json"), "permission")
    require(result["model_sha256"] == permit["model_sha256"] == recipe["model"] == base["model_sha256"]
            == file_sha("r1.py") == lineage["parent"]["model"], "training provenance")
    calls = lineage["normal_calls"] + lineage["repair_calls"]
    require([c["stage"] for c in calls] == ["extract", "review", "generation", "repair"]
            and all(c["status"] == "completed" for c in calls), "call sequence")
    milestones = [(row["stage"], row["status"]) for row in lineage["child_timeline"]]
    require(milestones[-1] == ("test", "completed")
            and milestones.index(("repair", "ready")) < milestones.index(("verify", "eligible"))
            < milestones.index(("train", "running")), "training before permit")
    for channel in ("input","output"):
        require(sum(c["usage"][channel+"_tokens"] for c in calls) == lineage["summaries"][channel],
                "call tally")
    for entry in (folder/"training").iterdir():
        require(sha(entry) == result["files"][entry.name], "training log")
    require(result["status"] == result["audit"]["status"] == "verified"
            and result["scope"] == permit["scope"], "no local audit")
    audit_record = result["audit"]
    if profile.key == "itransformer":
        events = [json.loads(x) for x in (folder/"training/training.jsonl").read_bytes().splitlines()]
        epochs = [e for e in events if e["event"]=="epoch"]
        require(len(epochs)==10 and all(e["train_windows"]==12089 and e["val"]["windows"]==1661 for e in epochs),
                "forecast coverage")
        selected = min(epochs, key=lambda e: e["val"]["mse"])
        require(selected["epoch"] == result["audit"]["best_epoch"] and
                selected["val"]["mse"] == result["audit"]["best_validation_mse"], "selection")
        metrics = get("training/metrics.json")
        require(metrics["model_sha256"] == result["model_sha256"], "training source")
        require(metrics["checkpoint_sha256"] == result["files"]["best.pt"] == audit_record["checkpoint_sha256"]
                and audit_record["raw_data_verification"]["truth_elementwise_exact"]
                and audit_record["test_mse"] == result["value"]
                and metrics["test_mse"] == result["reported"]
                and abs(result["value"] - result["reported"]) == audit_record["absolute_mse_difference"],
                "test replay")
        require(metrics["elements"] == result["test_count"] == 3413*96*862, "test coverage")
        require(math.isclose(metrics["sse"]/metrics["elements"],result["value"],rel_tol=1e-12),
                "MSE arithmetic")
    else:
        held, current = get("initial-hold.json"), get("r0.checks.json")
        require(held["decision"]=="hold" and held["checks"]==current["checks"] and held["control"]==current["control"]
                and held["model_sha256"]==current["model_sha256"], "held case")
        frozen, test = get("training/frozen.json"), get("training/verification.json")
        require(get("training/inputs.json")["candidate"] == result["model_sha256"], "training source")
        require(frozen["teacher_unchanged"] and frozen["updates"] == 782
                and frozen["epochs"][-1]["train_samples"] == 50000, "DKD coverage")
        require(test["test"]["count"] == result["test_count"] == 10000, "test coverage")
        require(get("training/inputs.json")["permit"] == result["permit_sha256"]
                and frozen["student_sha256"] == test["student_sha256"] == result["files"]["student.pt"]
                and test["logits_sha256"] == result["files"]["logits.npy"], "training hashes")
        require(audit_record["student_changed"] and audit_record["teacher_unchanged"]
                and audit_record["replayed_rows"] == result["test_count"] and audit_record["logits_max_abs"] == 0
                and audit_record["correct"] == test["test"]["numerator"] == test["torch_hits"]
                and result["reported"] == result["value"] == test["test"]["value"]
                and not test["test_used_for_selection"], "weight replay")
        require(100*test["torch_hits"]/test["test"]["count"] == result["value"], "Top-1 arithmetic")
    return dict(profile=profile.key, decisions=outcomes, model=result["model_sha256"],
                metric=result["metric"], score=result["value"], calls=len(calls))


if __name__ == "__main__":
    for profile in PROFILES.values():
        print(json.dumps(audit(profile), ensure_ascii=False))
    print("OK: saved evidence, graph assembly, decisions and arithmetic. Raw arrays are local.")
