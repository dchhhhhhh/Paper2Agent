"""Compare CPU state dictionaries including all buffers, and record both actual file digests."""
import hashlib
import json
import math
from zipfile import ZipFile

from paperflow.catalog import read,sha
from .pairs import need


def describe(path,reference):
    need(not path.is_symlink() and sha(path)==reference,"Wrong original file digest")
    members = {}
    with ZipFile(path) as bundle:
        names = bundle.infolist()
        need(0<len(names)<2048 and sum(e.file_size for e in names)<64*1024**2,"Not a small CPU model")
        top = names[0].filename.partition("/")[0]
        for entry in names:
            prefix,_,key = entry.filename.partition("/")
            need(top==prefix and top not in ("",".","..") and key and key not in members and
                 not set(key.split("/")) & {"",".",".."} and "\\" not in entry.filename,
                 "Unexpected container layout")
            members[key] = [entry.file_size,hashlib.sha256(bundle.read(entry)).hexdigest()]
    need("data.pkl" in members and "version" in members,"Not a state archive")
    return dict(file=reference,root=top,payloads=members)


def compare(a,b,reference,actual):
    import torch
    one,two = describe(a,reference),describe(b,actual)
    need(one["payloads"]==two["payloads"],"Checkpoint contents differ")
    x,y = [torch.load(p,map_location="cpu",weights_only=True) for p in (a,b)]
    need(list(x)==list(y) and len(x)>0,"Different state keys")
    state = {}
    for k,t in x.items():
        v = y[k]
        need(t.shape==v.shape and t.dtype==v.dtype and torch.isfinite(t).all()
             and torch.equal(t,v),"Different parameter or buffer")
        need(t.stride()==v.stride() and t.storage_offset()==v.storage_offset()==0,
             "Different tensor layout")
        raw = t.as_strided((t.numel(),),(1,)).numpy().tobytes()
        state[k] = dict(shape=list(t.shape),dtype=str(t.dtype),stride=list(t.stride()),
                        sha256=hashlib.sha256(raw).hexdigest())
    return dict(reference=one["file"],actual=two["file"],roots=[one["root"],two["root"]],
                contents=one["payloads"],state=state)


def validate(report,reference,actual,tensors):
    need((report["reference"],report["actual"])==(reference,actual) and len(report["roots"])==2
         and all(x and "/" not in x and "\\" not in x for x in report["roots"]),
         "Model filenames do not match the two frozen inputs")
    items = report["contents"]
    state = report["state"]
    need("data.pkl" in items and "version" in items and len(state)==tensors
         and len(items)==tensors+4 and len({k for k in items if k.startswith("data/")})==tensors,
         "Missing state or file contents")
    need(all(s>=0 and len(bytes.fromhex(h))==32 for s,h in items.values()),"Invalid member size or digest")
    sizes = {"torch.float32":4,"torch.int64":8}
    for i,item in enumerate(state.values()):
        size = sizes[item["dtype"]]*math.prod(item["shape"])
        need(len(item["stride"])==len(item["shape"]) and
             all(type(d) is int and d>0 for d in item["shape"]+item["stride"]) and
             items["data/"+str(i)]==[size,item["sha256"]],"Stored bytes and state digest differ")


def bind(file,source,target,old,new,tensors):
    record = compare(source,target,old,new)
    validate(record,old,new,tensors)
    if file.exists():
        need(read(file)==record,"A previous comparison is different")
    else:
        with file.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(record,f,indent=2,allow_nan=False)
            f.write("\n")
    return record
