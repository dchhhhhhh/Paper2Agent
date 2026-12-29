"""Reduce private CLI logs to bounded, portable receipts. No remote calls on import."""
import hashlib
from pathlib import Path

from .review import (MODEL, LEVELS, preparation, prompt, read, fingerprint, require, sha, validate)

FIELDS = ("attempt_id","stage","requested_model","started_utc","finished_utc","status","cost")
TOKENS = ("input_tokens","output_tokens","cached_input_tokens",
          "reasoning_output_tokens","cache_write_input_tokens")


def pack(profile, level, candidate, references, work, model=MODEL):
    root = Path(work)/profile/level
    raw = read(root/"review.json")
    core = preparation(profile, level, candidate, model)
    full = prompt(core, candidate, Path(references)/profile)
    digest = hashlib.sha256(full.encode()).hexdigest()
    require(raw["binding"] == fingerprint(core) and raw["input_sha256"] == digest
            and all(raw[k] == core[k] for k in ("model","level","version"))
            and raw["profile"] == profile, "评分与候选实现、提示或参考版本不匹配")
    validate(profile, core, raw["reply"])
    calls = []
    accepted = []
    for log in sorted((root/"calls").glob("*/call.json")):
        path = log.parent
        data = read(log)
        item = {k:data[k] for k in FIELDS}
        require(item["stage"] == "judge_"+level and item["attempt_id"] == path.name,
                "外评阶段或调用编号不一致")
        require((path/"prompt.txt").read_text(encoding="utf8").endswith(full)
                and read(path/"output-schema.json") == core["schema"], "外评输入已变动")
        usage = data.get("usage")
        item["usage"] = {k:usage.get(k) for k in TOKENS} if usage else None
        item["prompt_sha256"] = sha(path/"prompt.txt")
        response = path/"response.txt"
        item["response_sha256"] = sha(response) if response.exists() else None
        calls.append(item)
        if item["status"] == "completed" and item["requested_model"] == model:
            try:
                reply = read(response)
                validate(profile, core, reply)
            except (OSError, ValueError, TypeError, KeyError):
                continue
            require(reply == raw["reply"], "不得替换有效的评分")
            accepted.append(item)
    require(len(accepted)==1, "找不到唯一有效评分")
    record = {k:raw[k] for k in ("profile","level","version","model","binding","reply","input_sha256")}
    record.update(calls=sorted(calls,key=lambda c:c["started_utc"]),
                  prompt_sha256=accepted[0]["prompt_sha256"],response_sha256=accepted[0]["response_sha256"])
    record["receipt_sha256"] = fingerprint(record)
    return record


def verify_inputs(base, plan, references):
    """Optional verification using the exact reference bytes in an external folder."""
    from .execution import inspect_run
    from .review import source_files
    for spec in plan["attempts"]:
        profile = spec["profile"]
        run = base/spec["source"]
        audit = inspect_run(run,profile=profile,budget_seconds=plan["budget_seconds"])
        candidate = source_files(run,profile,audit)
        for level in LEVELS:
            raw = read(base/spec["reviews"]/(level+".json"))
            core = preparation(profile,level,candidate,plan["model"])
            full = prompt(core,candidate,Path(references)/profile)
            require(raw["input_sha256"]==hashlib.sha256(full.encode()).hexdigest(),
                    "参考实现与外评输入不一致")
