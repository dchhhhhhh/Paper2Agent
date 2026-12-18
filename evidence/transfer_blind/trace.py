"""Independently rebuild the model requests and compare their captured responses."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

from verification_planner import (MODES, PLAN, PROGRAM, basis, digest, extract_prompt, load_plan,
                                  program_prompt, read_json, read_paper, save, validate)
from .generate import CARDS, HERE, ROUNDS, TASKS, inputs, papers

PREFIX = ("Return your answer directly. Use only the material in this request. "
          "Do not use tools, read local files, browse, or execute commands.\n\n")


def checksum(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def audit(logs, generated=HERE / "generated"):
    material = read_json(HERE / "inputs.json")
    if material["inputs"] != inputs() or material["papers"] != papers():
        raise ValueError("Input drift")
    inventory = read_json(generated / "inventory.json")
    results, identities = [], set()
    for task in TASKS:
        public_dir = CARDS / task
        card, api = public_dir / "task.json", public_dir / "verification_api.json"
        plan = load_plan(card)
        pages = read_paper(plan)
        public = basis(plan, read_json(api))
        for rep in ROUNDS:
            spec = None
            for phase in ("extract", *MODES):
                key = f"{task}/{rep}/{phase}"
                out = generated / key
                meta_files = list((logs/task/rep).glob(phase + "-*/call.json"))
                if phase != "extract" and spec is None:
                    if inventory[key] or meta_files:
                        raise ValueError("Generated without an accepted extraction")
                    results.append(dict(key=key, status="blocked_by_extraction"))
                    continue
                if len(meta_files) != 1:
                    raise ValueError(f"Unexpected attempt count for {key}")
                folder = meta_files[0].parent
                meta = read_json(meta_files[0])
                prompt = (extract_prompt(public, pages) if phase == "extract" else
                          program_prompt(public, pages, spec, phase))
                if (meta["stage"] != phase or meta["attempt_id"] != folder.name
                        or meta["attempt_id"] in identities
                        or (folder/"prompt.txt").read_text(encoding="utf8") != PREFIX + prompt
                        or read_json(folder/"output-schema.json") != (PLAN if phase=="extract" else PROGRAM)):
                    raise ValueError(f"Unexpected request for {key}")
                identities.add(meta["attempt_id"])
                row = dict(key=key, prompt_sha256=checksum(prompt), request_reconstructed=True,
                           **{k:meta[k] for k in ("attempt_id", "provider", "requested_model",
                                                  "started_utc", "finished_utc", "usage")})
                results.append(row)
                if meta["status"] != "completed":
                    if inventory[key]:
                        raise ValueError("Source marked available despite failed call")
                    row["status"] = "call_failed"
                    continue
                raw = (folder/"response.txt").read_text(encoding="utf8")
                obj = json.loads(raw)
                row["response_sha256"] = checksum(raw)
                try:
                    if phase == "extract":
                        validate(obj, pages)
                    else:
                        code = obj.pop("python").strip() + "\n"
                        tree = ast.parse(code)
                        if not any(isinstance(n, ast.FunctionDef) and n.name=="verify" for n in tree.body):
                            raise ValueError("Missing verify")
                except (ValueError, SyntaxError, KeyError) as exc:
                    if inventory[key]:
                        raise ValueError("Invalid generation marked available") from exc
                    row.update(status="invalid_generation", reason=str(exc)[:160])
                    continue
                if phase == "extract":
                    spec = read_json(out/"mechanisms.json")
                    if obj != spec:
                        raise ValueError("Mechanism text changed")
                    artifact = out/"mechanisms.json"
                    row["located_claims"] = len(spec["mechanisms"])
                else:
                    artifact = out/"verifier.py"
                    if code.encode("utf8") != artifact.read_bytes() or obj != read_json(out/"scope.json"):
                        raise ValueError("Generated code or scope edited")
                frozen = dict(phase=phase, paper_sha256=material["papers"][task],
                              card_sha256=digest(card), api_sha256=digest(api),
                              prompt_sha256=row["prompt_sha256"], response_sha256=row["response_sha256"],
                              artifact_sha256=digest(artifact))
                if phase != "extract":
                    frozen["spec_sha256"] = digest(out.parent/"extract/mechanisms.json")
                if not inventory[key] or frozen != read_json(out/"freeze.json"):
                    raise ValueError(f"Provenance mismatch at {key}")
                row.update(status="verified", artifact_sha256=frozen["artifact_sha256"])
    if identities != {p.parent.name for p in logs.rglob("call.json")}:
        raise ValueError("Unaccounted attempts")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    records = audit(opts.logs)
    save(opts.out, records)
    print("Verified requests and responses", sum(x["status"] == "verified" for x in records), "/", len(records))
