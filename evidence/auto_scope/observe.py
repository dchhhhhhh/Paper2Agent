"""Post-hoc debugger: locate two returned tensors in a program's own execution record.
No model execution paths, test inputs, labels or verdicts are modified by this observer.
"""
import argparse
import sys
from pathlib import Path
from .generate import HERE, ROUNDS, EXTRA, digest, read_json, save
from .measure import approved, worker


def inspect_pair(rep,case,function,records,value,parents,origins):
    import torch
    f=approved(rep)
    samples=[]

    def capture(frame,event,pair):
        if frame.f_code.co_filename!="<reviewed>" or frame.f_code.co_name!=function:
            return None
        if event!="return" or not isinstance(pair,tuple) or len(pair)!=2:
            return capture
        if not all(isinstance(x,torch.Tensor) for x in pair):
            return capture
        outer=frame
        while outer is not None and records not in outer.f_locals:
            outer=outer.f_back
        if outer is None:
            raise ValueError("No execution record in captured locals")
        store=outer.f_locals[records]
        a,b=pair
        if a.shape!=b.shape:
            raise ValueError("Different shape")
        rows=[]
        with torch.no_grad():
            for index,item in enumerate(store):
                v=item.get(value)
                if not torch.is_tensor(v) or v.shape!=a.shape:
                    continue
                rows.append(dict(index=index,parents=list(item.get(parents,())),
                    origins=sorted(item.get(origins,())),
                    to_first=(v-a).abs().max().item(),to_second=(v-b).abs().max().item()))
            samples.append(dict(shape=list(a.shape),difference=(a-b).abs().max().item(),records=rows))
        return capture

    original=read_json(HERE/"run"/(rep+".json"))["rows"][case]
    old=sys.gettrace()
    try:
        sys.settrace(capture)
        fresh=worker(rep,case,digest(f))
    finally:
        sys.settrace(old)
    if fresh!=original:
        raise ValueError("The observation changed the recorded result")
    if not samples:
        raise ValueError("Missing measurement")
    return dict(program=digest(f),case=case,rep=rep,operation=function,fields=[records,value,parents,origins],
                same_observation=True,comparison=samples)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rep",choices=(*ROUNDS,*EXTRA))
    parser.add_argument("cases",nargs="+")
    parser.add_argument("--function",required=True)
    parser.add_argument("--fields",nargs=4,required=True,metavar=("LIST","VALUE","PARENTS","ORIGINS"))
    parser.add_argument("--out",type=Path,required=True)
    p=parser.parse_args()
    observations=[inspect_pair(p.rep,k,p.function,*p.fields) for k in p.cases]
    save(p.out,observations)
    for row in observations:
        for comp in row["comparison"]:
            print(row["case"],comp["shape"],comp["difference"],
                  [[d["index"] for d in comp["records"] if d[k]==0] for k in ("to_first","to_second")])
