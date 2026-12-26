"""Bind each approved interface width to its own observed evidence before fitting."""
import random

import torch
import numpy as np

from method_checks import check_model
from verification_trial import verdict
from ..catalog import read, sha, TRAFFIC, ROOT
from ..training import check, save
from ..validation import source, module_from, SEED, permit
from ..differential import exercise, conclusion
from ..store import signature


def program(p,width):
    if width==32:
        checks={name for _,_,row in p.topics for name in row.split()}
        return p.program, sha(p.program), checks
    from .reviewed import approved_verifier
    return approved_verifier(width)


def authorize(job,width,out):
    release=permit(job)
    check(release == job.get("permit.json") and job.profile.key=="itransformer", "Parent changed")
    check(width in (32,128,256), "Unknown CPU width")
    cfg=dict(read(job.profile.settings),d_model=width,d_ff=width*2)
    selected=release["revision"]
    p=job.profile
    graph=job.get(f"r{selected}.json")
    approved=source(job,selected)
    path,pin,required=program(p,width)
    check(sha(path)==pin,"Unrecognized verifier")
    forecast=job.file(f"r{selected}.py")
    control=check_model(forecast,cfg,TRAFFIC/"task.json")
    check(control["model_sha256"]==release["model_sha256"], "Mismatched candidate")
    model=module_from(approved,"_chosen").Forecaster
    checker=module_from(path.read_bytes(),"_approved_probe")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    spec={k:cfg[k] for k in read(p.api)["config"]}
    observed=checker.verify(model) if width==32 else checker.verify(model,dict(spec))
    gradients=exercise(p,graph,cfg)
    state=conclusion(gradients)
    check({r["check"] for r in observed}==required and verdict(observed)=="passed",
          "Incomplete independent probe at width "+str(width)+": "+str([r for r in observed if r["status"]!="passed"]))
    check(control["status"]=="passed" and len(control["checks"])==8 and
          all(c["status"]=="passed" for c in control["checks"]), "Real window/behavior check failed")
    check(state["status"]=="passed","Directional evidence incomplete")
    receipt=dict(width=width,config=spec,model=release["model_sha256"],checker=pin,
                 profile=p.key,gradients=gradients,independent=observed,control=control)
    path=out/f"gate-{width}.json"
    if path.exists():
        check(read(path)==receipt,"Check replay differs from published width record")
    else:
        save(path,receipt)
    return dict(width=width,model=release["model_sha256"],checks=len(observed),control=len(control["checks"]),
                verifier=pin,digest=sha(path),status="passed",config=signature(spec))
