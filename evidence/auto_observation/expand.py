"""Re-examine only traces that reported truncation. This changes no verdict."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

if __name__=="__main__" and sys.flags.isolated:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from evidence.auto_observation.run import HERE, BLOCKS, inputs, recorded, cycle, read_json, save, digest
from verification_observer import observe, compare_sites
from verification_trial import verdict

LIMITS = dict(max_events=384, max_records=12288, max_elements=2**25)


def plans(root, blocks=BLOCKS):
    for block in blocks:
        name = "-".join(block)
        data = read_json(root/(name+".json"))
        if digest(HERE.parents[1]/"verification_observer.py") != data["observer"]:
            raise ValueError("Observer version changed")
        rows = data["rows"]
        for key, row in rows.items():
            if row["trace"]["statistics"].get("limit"):
                yield block, name, key, data["program"], rows


def worker(block, case, stamp):
    import torch
    import numpy as np
    torch.set_num_threads(1)
    program, _, build = inputs(*block)
    torch.manual_seed(2701)
    random.seed(2701)
    np.random.seed(2701)
    subject = build(case)
    verify = cycle.load_file(program, stamp)["verify"]
    checks, trace = observe(verify, subject, **LIMITS)
    return dict(result=dict(status=verdict(checks), checks=checks), trace=trace)


def compact(trace):
    return dict(statistics=trace["statistics"],errors=trace["instrumentation_errors"],
                matches=len(trace["pairs"]),ambiguous=sum(not p["unique"] for p in trace["pairs"]),
                partial=len(trace["partial"]))


def rerun(root):
    output = {}
    for block, name, case, stamp, rows in plans(root):
        with tempfile.TemporaryDirectory(prefix="observer-cap-") as folder:
            p = subprocess.run([sys.executable,"-B","-I","-X","utf8",str(Path(__file__).resolve()),"worker"],
                    cwd=folder, capture_output=True, input=json.dumps([block,case,stamp]),
                    encoding="utf8",errors="replace",timeout=420)
        if p.returncode:
            raise RuntimeError(p.stderr[-500:])
        data = json.loads(p.stdout)
        old = rows[case]["trace"]
        control = next(iter(rows.values()))["trace"]
        new = data["trace"]
        changed = data["result"] != recorded(*block)[case]
        output[name+"/"+case] = dict(changed=changed, prior=compact(old), expanded=compact(new),
                prior_contrast=compare_sites(control,old), expanded_contrast=compare_sites(control,new))
        print(name,case,"changed",changed,"caps",old["statistics"].get("limit"),new["statistics"].get("limit",0),
              "matches",len(old["pairs"]),len(new["pairs"]),flush=True)
    return dict(limits=LIMITS, trials=output)


if __name__=="__main__":
    if sys.argv[1:]==["worker"] and sys.flags.isolated:
        print(json.dumps(worker(*json.load(sys.stdin)),ensure_ascii=False,allow_nan=False))
    else:
        p=argparse.ArgumentParser()
        p.add_argument("--out",type=Path,required=True)
        p.add_argument("--root",type=Path,default=HERE/"run")
        opts=p.parse_args()
        if opts.out.exists():
            raise FileExistsError(opts.out)
        save(opts.out,rerun(opts.root))
