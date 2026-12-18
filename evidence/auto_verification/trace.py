"""Check first-pass provenance against private local call logs; publish hashes only."""
import argparse
import hashlib
from pathlib import Path
import json
from verification_planner import (MODES, basis, digest, extract_prompt, load_plan,
                                  program_prompt, read_json, read_paper, save, validate)

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def archive(local):
    calls = []
    for task, card_folder in (("dkd","dkd"),("itransformer","forecast")):
        d=HERE/task
        c=ROOT/"examples/reproducebench"/card_folder
        plan=load_plan(c/"task.json")
        data=basis(plan,read_json(c/"verification_api.json"))
        pages=read_paper(plan)
        spec=read_json(d/"extract/mechanisms.json")
        validate(spec,pages)
        for phase in ("extract",*MODES):
            dirs=list((local/task).glob(phase+"-*/call.json"))
            if len(dirs)!=1:
                raise ValueError(f"Expected one attempt for {task} {phase}, got {len(dirs)}")
            meta=read_json(dirs[0])
            folder=dirs[0].parent
            output=d/phase
            rec=read_json(output/"freeze.json")
            if meta["status"]!="completed" or meta["stage"]!=phase or rec["paper_sha256"]!=digest(plan.paper_path):
                raise ValueError("Incomplete attempt or different paper")
            prompt=(extract_prompt(data,pages) if phase=="extract" else program_prompt(data,pages,spec,phase))
            # model_call prepends a fixed isolation instruction. Check both it and the payload.
            actual=(folder/"prompt.txt").read_text(encoding="utf8")
            prefix=("Return your answer directly. Use only the material in this request. "
                    "Do not use tools, read local files, browse, or execute commands.\n\n")
            if actual!=prefix+prompt or hashlib.sha256(prompt.encode()).hexdigest()!=rec["prompt_sha256"]:
                raise ValueError("Request differs from paper-only reconstruction")
            answer=(folder/"response.txt").read_text(encoding="utf8")
            if hashlib.sha256(answer.encode()).hexdigest()!=rec["response_sha256"]:
                raise ValueError("Response mismatch")
            obj=json.loads(answer)
            if phase=="extract":
                if obj!=spec:
                    raise ValueError("Edited specification")
            else:
                if (obj.pop("python").strip()+"\n").encode()!=(output/"verifier.py").read_bytes():
                    raise ValueError("Edited verifier")
                if obj!=read_json(output/"scope.json"):
                    raise ValueError("Changed limitations")
            calls.append(dict(task=task,phase=phase,artifact_sha256=rec["artifact_sha256"],
                              request_reconstructed=True,response_matches=True,
                              **{k:meta[k] for k in ("attempt_id","provider","requested_model",
                                                     "started_utc","finished_utc","usage")}))
    return calls


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    opts=parser.parse_args()
    records=archive(opts.logs)
    save(opts.out,records)
    print("Verified",len(records),"requests and archived artifacts.")
