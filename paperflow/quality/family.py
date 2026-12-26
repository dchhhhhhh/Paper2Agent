"""Request a configuration-aware verifier. Generation and approval are separate operations."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

from verification_planner import (basis, extract_prompt, program_prompt, PLAN, PROGRAM,
                                  read_paper, validate, save, invoke_model)
from task_input import load_plan
from ..catalog import PROFILES, ROOT, read, sha

PUBLIC = ROOT/"evidence/accuracy/width/api.json"


def prompt(profile, api, pages, spec=None, *, independent=False):
    public = basis(load_plan(profile.card), read(api))
    if spec is None:
        return extract_prompt(public, pages), PLAN
    template = program_prompt(public, pages, spec, "mechanisms")
    text = template.replace("Define verify(subject),", "Define verify(subject, config),", 1)
    text = text.replace("The supplied callable is the only argument.",
                        "The caller supplies the factory AND one specific configuration dictionary. "
                        "Check the supplied configuration only. Never replace its values.", 1)
    if "Define verify(subject, config)" not in text:
        raise ValueError("Updated verifier contract required")
    if independent:
        text = ("This is an independent implementation from the public paper. Derive the equations "
                "from first principles. For different latent projection layouts, explicitly derive and "
                "check the shapes at every step: map each hypothesis separately into a canonical "
                "[batch, head, token, feature] basis before comparing equivalent forms. Use plain "
                "per-hypothesis loops on tiny examples. Keep the implementation simple and short. "
                "Check consistency of variable counts and feature factors at each configured width. "
                "Do a mental shape walkthrough. No tools.\n") + text
    return text, PROGRAM


def produce(profile, api, out, calls, *, independent=False):
    plan = load_plan(profile.card)
    pins = read(ROOT/"paperflow/releases.json")[profile.key]
    if sha(plan.paper_path) != pins["paper"] or sha(profile.card) != pins["task"]:
        raise ValueError("Incorrect release")
    pages = read_paper(plan)
    spec = None
    for phase, name in [("extract", "mechanisms.json"), ("probe", "verifier.py")]:
        text, schema = prompt(profile, api, pages, spec, independent=independent)
        folder = out/phase
        manifest = folder/"freeze.json"
        artifact = folder/name
        meta = dict(card=sha(profile.card), paper=sha(plan.paper_path), interface=sha(api),
                    prompt=hashlib.sha256(text.encode()).hexdigest())
        if manifest.exists():
            m = read(manifest)
            if any(m[k] != v for k,v in meta.items()) or m["artifact"] != sha(artifact):
                raise ValueError("Frozen request differs")
        else:
            folder.mkdir(parents=True, exist_ok=True)
            before = set(calls.glob(phase+"-*"))
            response = invoke_model(stage=phase, prompt=text, log_dir=calls, schema=schema, timeout=1200)
            result = json.loads(response)
            [entry] = set(calls.glob(phase+"-*"))-before
            record = read(entry/"call.json")
            if phase == "extract":
                validate(result, pages)
                save(artifact, result)
            else:
                code = result.pop("python").strip()+"\n"
                if not any(isinstance(n, ast.FunctionDef) and n.name == "verify" and
                           len(n.args.args) == 2 for n in ast.parse(code).body):
                    raise ValueError("Missing config-aware verifier")
                artifact.write_bytes(code.encode("utf-8"))
                save(folder/"scope.json",result)
            save(manifest, dict(**meta, artifact=sha(artifact),
                                response=hashlib.sha256(response.encode()).hexdigest(),
                                usage=record["usage"], started=record["started_utc"],
                                ended=record["finished_utc"]))
        if phase == "extract":
            spec = read(artifact)
            validate(spec, pages)
        print(phase, sha(artifact), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calls", type=Path, required=True)
    parser.add_argument("--independent", action="store_true")
    args = parser.parse_args()
    produce(PROFILES["itransformer"], PUBLIC, args.out, args.calls, independent=args.independent)
