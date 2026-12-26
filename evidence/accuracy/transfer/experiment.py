"""Four published callable interfaces feeding the *same* numerical diagnostic."""
import argparse
from importlib import import_module
from pathlib import Path
import random

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from paperflow import differential
from paperflow.catalog import PROFILES, ROOT, read, sha
from paperflow.operators import lower
from paperflow.generation import REPLAY
from paperflow.quality import gradient_audit as numeric
from paperflow.training import check, save
from paperflow.validation import module_from

HERE = Path(__file__).parent
OLD = ROOT/"evidence/transfer_blind"
TASKS = ("itransformer","dkd","simvp","tdgnn")
HOOKS = (1.,0.,-1.,.25)
LABELS = {"v74","m50","t15"}
TARGET = 72809


def factory(key,case):
    if key in PROFILES:
        profile = PROFILES[key]
        programs = read(REPLAY/(key+".json"))["programs"]
        return getattr(module_from(lower(profile,programs),"_previous"),profile.entry)
    src = OLD/"cases"/(key+".py")
    check(sha(src) == read(OLD/"cases.json")[key+".py"],"Archive changed")
    return import_module("evidence.transfer_blind.cases."+key).subject(case)


def sample(key,case,seed,dtype):
    """Only the public I/O contract is adapted. The diagnostic sees a scalar and a leaf list."""
    torch.random.default_generator.manual_seed(seed)
    fn = factory(key,case)
    def draw(*shape):
        return torch.randn(*shape,dtype=torch.float32).to(dtype)
    if key in ("itransformer","simvp"):
        spec = (PROFILES[key].api if key in PROFILES else
                ROOT/"examples/reproducebench"/key/"verification_api.json")
        cfg = read(spec)["config"]
        model = fn(cfg).cpu().eval().to(dtype)
        leaves = list(model.parameters())
        x = draw(2,cfg["seq_len"],7) if key=="itransformer" else draw(2,*[cfg[k] for k in ("T","C","H","W")])
        def forward():
            return model(x)
    elif key=="dkd":
        student = draw(6,11).requires_grad_()
        fixed = draw(6,11)
        leaves = [student]
        def forward():
            return fn(student,fixed,torch.arange(6),4.)
    elif key=="tdgnn":
        n = 9
        edges = torch.triu((draw(n,n)>.65).to(dtype),diagonal=1)
        adj = edges + edges.T
        h = draw(n,6).requires_grad_()
        weights = draw(4).requires_grad_()
        leaves = [h,weights]
        def forward():
            return fn(adj,h,weights,5)
    else:
        raise ValueError(key)

    def output():
        val=forward()
        return torch.cat([v.flatten() for v in val]) if isinstance(val,(list,tuple)) else val.flatten()

    with torch.no_grad():
        reference = output().clone()
        projection = draw(len(reference))/len(reference)**.5
    def objective():
        return (projection*output()).sum()
    return objective,leaves,reference,output


def labels():
    for key in ("simvp","tdgnn"):
        factory_file = OLD/"cases"/(key+".py")
        check(sha(factory_file) == read(OLD/"cases.json")[key+".py"],"Unknown fixture source")
        cases = import_module("evidence.transfer_blind.cases."+key).CASES
        for case,meta in cases.items():
            yield dict(profile=key,case=case,group=-1,mode="archive",scale=None,target=None,
                       kind="cut" if case in LABELS else "control" if meta["label"]=="correct" else "forward")
    for k,key in enumerate(TASKS):
        default = (next(iter(import_module("evidence.transfer_blind.cases."+key).CASES))
                   if key not in PROFILES else "original")
        for group in range(4):
            seed = differential.SEEDS[0]+(group+1)*100019
            size = len(sample(key,default,seed,torch.double)[1])
            target = random.Random(TARGET+100*k+group).randrange(size)
            for scale in HOOKS:
                yield dict(profile=key,case=default,group=group,mode="hook",target=target,scale=scale,
                           kind="identity" if scale==1 else "changed")


def manifest():
    paths = [Path(__file__), HERE/"PROTOCOL.md", Path(differential.__file__), Path(numeric.__file__),
             ROOT/"paperflow/operators.py",OLD/"cases.json"]
    for key in TASKS:
        if key in PROFILES:
            paths += [PROFILES[key].candidate,PROFILES[key].api,REPLAY/(key+".json")]
        else:
            paths += [OLD/"cases"/(key+".py"),ROOT/"examples/reproducebench"/key/"verification_api.json"]
    return dict(files={f.resolve().relative_to(ROOT.resolve()).as_posix():sha(f) for f in paths},
                seeds=list(differential.SEEDS),torch=str(torch.__version__),samples=list(labels()))


def observe(row,seed):
    task,case,index,scale = (row[k] for k in ("profile","case","target","scale"))
    fn64,p64,y64,out64 = sample(task,case,seed,torch.double)
    fn32,p32,y32,out32 = sample(task,case,seed,torch.float)
    check(y32.shape==y64.shape and len(p32)==len(p64),"Mismatched precision interfaces")
    check(all(torch.equal(a.double(),b) for a,b in zip(p32,p64,strict=True)), "Initialization differs")
    with torch.no_grad():
        maximum = float((y32.double()-y64).abs().max())
        relative = float((y32.double()-y64).norm()/y64.norm().clamp_min(1e-8))
    baseline = numeric.autograd(fn64,p64,seed)[2]
    handles = []
    try:
        if index is not None:
            for leaves in (p32,p64):
                handles.append(leaves[index].register_hook(lambda g:g*scale))
            check(torch.equal(out64(),y64) and torch.equal(out32(),y32),"Forward changed")
        _,native,_ = numeric.autograd(fn32,p32,seed)
        arm = numeric.audit(fn64,p64,seed,localize=index is not None)
        _,exact,by_leaf = numeric.autograd(fn64,p64,seed)
        if index is not None:
            check(all(abs(g*(scale if i==index else 1)-h) < 1e-10*(1+abs(h))
                      for i,(g,h) in enumerate(zip(baseline,by_leaf,strict=True))),"Unexpected gradient intervention")
        check(torch.equal(out64(),y64),"Diagnostic changed the forward state")
        return dict(**arm,seed=seed,leaves=len(p64),native=native,double=exact,max_abs=maximum,relative=relative,
                    precision_ok=relative<5e-4 and abs(native-exact)<5e-4*(1+abs(exact)),
                    target_signal=None if index is None else abs(baseline[index]))
    finally:
        for handle in handles:
            handle.remove()


def run(out):
    lock = read(HERE/"registration.json")
    check(lock==manifest(),"Diagnostic or sample changed after registration")
    out.mkdir(parents=True,exist_ok=True)
    file = out/"trials.json"
    results = read(file) if file.exists() else []
    check(len(results)<=len(lock["samples"]),"Extra observations")
    for i,row in enumerate(lock["samples"]):
        if i < len(results):
            check(results[i]["input"]==row and "decision" in results[i],"Different resume inputs")
            continue
        trials = []
        for initial in lock["seeds"]:
            seed = initial+(row["group"]+1)*100019
            try:
                trials.append(observe(row,seed))
            except (RuntimeError,TypeError,ValueError,IndexError) as exc:
                trials.append(dict(seed=seed,precision_ok=False,error=type(exc).__name__,reason=str(exc)[:150]))
        decision = numeric.decide(trials)
        results.append(dict(input=row,conditions=trials,decision=decision))
        save(file,results)
        print(i+1,row["profile"],row["case"],row["mode"],decision,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with sdpa_kernel([SDPBackend.MATH]),torch.random.fork_rng(devices=[]):
        if args.register:
            file = HERE/"registration.json"
            check(not file.exists(),"Already frozen")
            data = manifest()
            check(len(data["samples"])==86,"Expected 22 old and 64 new trials")
            save(file,data)
            print(sha(file))
        elif args.out:
            run(args.out)
        else:
            parser.error("Supply --out or --register")
