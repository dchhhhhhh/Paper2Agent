"""Only score explicitly frozen classifier plans. Do not retrain or change heads here."""
import argparse
from pathlib import Path

import numpy as np
import torch

from run_experiment import exclusive_run
from ..catalog import read,sha
from ..store import Job
from ..training import check
from . import classifier_fit as fit,dkd_flip as io,dkd_eval as ev


def loaded(module,net,dest,key,study):
    s = study["models"][key]
    adjusted = ev.student(module,dest/(key+".pt"),s["snapshot"],s["weight"])
    state = net.state_dict()
    names = [k for k,v in adjusted.state_dict().items() if not torch.equal(v,state[k])]
    owner,_ = fit.classifier(net)
    expected = [] if s["selected"]["size"]==0. else [owner+".weight",owner+".bias"]
    check(names==s["changed"]==expected and fit.math.digest(fit.matrix(adjusted).numpy())==s["head"],
          "Unexplained classifier or feature change")
    return adjusted


@torch.inference_mode()
def evaluate_one(module,net,dest,key,study,cfg,data,images,y):
    adjusted = loaded(module,net,dest,key,study)
    chunks=[]
    for i in range(0,10000,ev.SIZE):
        index=slice(i,i+ev.SIZE)
        x,labels=ev.cpu.batch(data,index,cfg)
        check(np.array_equal(labels.numpy(),y[index]),"Dataset order changed")
        chunks.append(adjusted(x).numpy())
    scores=np.concatenate(chunks)
    check(scores.dtype==np.float32 and scores.shape==(10000,100) and np.isfinite(scores).all(),
          "Invalid classification scores")
    guessed=scores.argmax(1).astype(np.uint8)
    restored=loaded(module,net,dest,key,study)
    maximum=0.
    for i in range(0,10000,ev.SIZE):
        sl=slice(i,i+ev.SIZE)
        independent=restored(ev.normalize(images[sl],cfg)).numpy()
        gap=float(np.abs(scores[sl]-independent).max())
        maximum=max(maximum,gap)
        check(np.allclose(scores[sl],independent,rtol=1.e-5,atol=1.e-6)
              and np.array_equal(guessed[sl],independent.argmax(1)),"Wrong answers on raw replay")
    check(ev.snapshot(restored)==ev.snapshot(adjusted)==study["models"][key]["snapshot"],"Weights changed")
    correct=guessed==y
    hits=int(correct.sum())
    result=dict(hits=hits,top1=hits/100,count=len(y),replay_rows=len(y),max_abs_error=maximum,
                logits_sha256=io.store_array(dest/(key+"-logits.npy"),scores),
                classes_sha256=io.store_array(dest/(key+"-classes.npy"),guessed))
    return correct,result


def test(job,root,end):
    from evidence.accuracy.dkd.head_score import validate_fit
    from evidence.accuracy.provenance import lineage
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    folder=root/"heads"/str(end)
    check((folder/"fit.json").is_file(),"Run the training-only fit first")
    with exclusive_run(folder):
        study=validate_fit(root,end,lineage("dkd",job.path))
        module,cfg,_,net,_=fit.inputs(job,root,end)
        for k in fit.NAMES:
            loaded(module,net,folder,k,study)
        if (folder/"verified.json").exists():
            check(all((folder/(s+"-"+kind+".npy")).is_file() for s in fit.NAMES
                      for kind in ("classes","logits")),"Cannot replace incomplete outputs")
        path=ev.training_inputs(job.profile.card).resources["test_data"]
        data=ev.cpu.split_data(path,False)
        images,y=ev.load_test(path)
        base=root/fit.PATHS[end]/"test"
        record=read(base/"verified.json")
        baseline=record["scores"]["C"]
        check(record["status"]=="verified" and record["plan"]==study["task"]==sha(base/"plan.json")
              and baseline["classes_sha256"]==sha(base/"C-classes.npy")
              and baseline["logits_sha256"]==sha(base/"C-logits.npy"),"Unverified baseline")
        cls=np.load(base/"C-classes.npy",allow_pickle=False)
        correct={"original":cls==y}
        check(int(correct["original"].sum())==baseline["hits"],"Changed labels")
        info={}
        for k in fit.NAMES:
            correct[k],info[k]=evaluate_one(module,net,folder,k,study,cfg,data,images,y)
            if study["models"][k]["selected"]["size"]==0.:
                check(all(info[k][s]==baseline[s] for s in ("logits_sha256","classes_sha256")),
                      "Zero step changed predictions")
            print(end,k,info[k]["top1"],info[k]["max_abs_error"],flush=True)
        pairs={a+"->"+b:ev.pairs(correct[a],correct[b])
               for a,b in (("original","label"),("original","distilled"),("label","distilled"))}
        report=dict(epoch=end,status="verified",study=sha(folder/"fit.json"),program=sha(__file__),
                    original=sha(base/"verified.json"),scores=info,pairs=pairs)
        io.freeze(folder/"verified.json",report)
        return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--epoch",type=int,required=True,choices=tuple(fit.PATHS))
    a=p.parse_args()
    test(Job(a.base),a.root,a.epoch)
