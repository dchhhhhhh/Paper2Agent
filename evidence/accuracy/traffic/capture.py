"""Take a read-only copy of the last committed epoch, with a before/after pointer check."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def need(value,message):
    if not value:
        raise ValueError(message)


def capture(one,out,epoch=6):
    base = one.resolve()
    src = base/"s2026-d256-late"
    dest = out.resolve()
    root = Path(__file__).resolve().parents[3]
    need(not dest.is_relative_to(base) and not base.is_relative_to(dest)
         and not dest.is_relative_to((root/"evidence").resolve()),"Use a separate output folder")
    need(not dest.exists() or (dest.is_dir() and not any(dest.iterdir())),"Capture directory is not empty")
    files = ("study.json","progress.json")
    data = {k:(src/k).read_bytes() for k in files}
    study,now = [json.loads(data[k]) for k in files]
    bounds = study["config"]
    need(bounds["d_model"]==256 and bounds["seed"]==2026 and study["flat"]==6 and
         study["gate"]["status"]=="passed" and study["gate"]["model"]==study["model"],
         "Unexpected training setup")
    need(1<=epoch<=6 and now["epoch"]==epoch and now["updates"]==378*epoch
         and now["slot"] in [0,1],"Capture after epoch %d has been saved" % epoch)
    file = "resume-%d.pt"%now["slot"]
    data[file] = (src/file).read_bytes()
    need(hashlib.sha256(data[file]).hexdigest()==now["sha256"] and
         all((src/k).read_bytes()==data[k] for k in files),"Checkpoint advanced or changed")
    dest.mkdir(parents=True,exist_ok=True)
    for k,raw in data.items():
        with (dest/k).open("xb") as stream:
            stream.write(raw)
        need((dest/k).read_bytes()==raw,"Copy differs")
    return now["sha256"]


def wait_for_epoch(one,limit):
    path = one/"s2026-d256-late/progress.json"
    start = time.monotonic()
    while True:
        if path.is_file():
            n = json.loads(path.read_bytes())["epoch"]
            need(n<=6,"Epoch 6 has already passed. Keep the completed run and use another directory.")
            if n==6:
                return
        need(time.monotonic()-start<limit,"Epoch 6 was not saved within the requested time")
        time.sleep(10)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--single",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--wait",type=int,default=0,help="Seconds to wait for epoch 6, monitoring only")
    args = p.parse_args()
    if args.wait:
        wait_for_epoch(args.single,args.wait)
    print(capture(args.single,args.out))
