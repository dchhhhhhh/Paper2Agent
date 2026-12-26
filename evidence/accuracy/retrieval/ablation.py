"""Matched, separately trained controls for the selected QASPER paragraph ranker."""
from __future__ import annotations

import random

import torch
from paperflow.quality import reranking as rr
from paperflow.catalog import read, sha
from paperflow.store import canonical, signature
from . import train as t, metrics as m, ablation_check as chk


class Pool(rr.Ranker):
    """Same layout/init as D. S keeps its own value, U averages non-padding values."""
    def __init__(self, arm):
        m.check(arm in ("U", "S"), "Unknown control")
        super().__init__("attention")
        self.arm = arm

    def forward(self, x, valid):
        m.check(x.ndim == 3 and x.shape[:2] == valid.shape and valid.dtype == torch.bool
                and valid.any(1).all(), "Invalid document")
        h = self.local(x)
        v = self.qkv(h).chunk(3, dim=-1)[2]
        if self.arm == "U":
            total = v.masked_fill(~valid[:, :, None], 0.).sum(1, keepdim=True)
            v = (total / valid.sum(1)[:, None, None]).expand_as(v)
        h = self.mix(torch.cat([h, v], dim=-1))
        return (x[:, :, 0]*3. + self.delta(h).squeeze(-1)).masked_fill(~valid, -torch.inf)


def create(arm, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return (Pool(arm) if arm in ("U", "S") else
                rr.Ranker({"L": "linear", "D": "attention"}[arm]))


def fit_arm(arm, mini, epochs):
    # Independent loop. Require an exact replay of D and, for the first split, L.
    models, losses, orders = [], [], []
    for seed in rr.SEEDS:
        model = create(arm, seed)
        opt = torch.optim.AdamW(model.parameters(), lr=t.LR[model.kind],
                                weight_decay=.01, foreach=False)
        rng = random.Random(seed)
        order_history = []
        for _ in range(epochs):
            order = list(range(len(mini)))
            rng.shuffle(order)
            order_history.append(order)
            total = n = 0
            for j in order:
                x, valid, y = mini[j]
                opt.zero_grad(set_to_none=True)
                loss = t.objective(model(x, valid), valid, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                total += loss.item()*len(x)
                n += len(x)
        orders.append(order_history)
        losses.append(total/n)
        models.append(model.eval())
    return rr.encode(models, epochs), losses, orders


def frozen_inputs(location, out, part):
    choice = t.frozen(location, out)
    m.check((choice["kind"], choice["epoch"]) == ("attention", 8), "Not the registered D")
    linear = min((r for r in read(out/"selection.json")["candidates"]
                  if r["kind"] == "linear"), key=t.selection_key)
    m.check(linear["epoch"] == 4, "Not the registered L")
    if part == "dev":
        refit = read(out/"refit.json")
        m.check(refit["inputs"] == t.metadata(location) and
                refit["confirmation"] == sha(out/"confirm-freeze.json") and
                refit["selection"] == sha(out/"selection.json") and
                refit["model"] == sha(out/"final.json"), "Refit missing or changed")
        chk.verify(out, "confirm")
        choice = dict(digest=refit["digest"], loss=refit["losses"])
    else:
        m.check(part == "confirm", "Invalid stage")
    return choice, linear


def fit(archive, location, out, part):
    choice, linear = frozen_inputs(location, out, part)
    name = f"controls-{part}"
    data = t.examples(archive, location, "fit" if part == "confirm" else "all")
    mini = t.batches(data)
    summary = t.summary(data)
    x, valid, _ = mini[0]
    initial = {}
    for arm in "DUS":
        nets = [create(arm, seed) for seed in rr.SEEDS]
        with torch.no_grad():
            initial[arm] = dict(params=rr.encode(nets, 1)["digest"],
                                outputs=signature([model(x, valid)[valid].tolist() for model in nets]))
    m.check(initial["D"] == initial["U"] == initial["S"], "Inconsistent initialization")
    records, controls, orders = {}, {}, {}
    for arm, epochs in chk.EPOCHS.items():
        blob, losses, steps = fit_arm(arm, mini, epochs)
        if arm == "D" or arm == "L" and part == "confirm":
            source = choice if arm == "D" else linear
            m.check(blob["digest"] == source["digest"] and losses == source["loss"],
                    f"Fit differs from the registered {arm}")
        orders[arm] = steps
        # Do not publish U/S as inference-ready D weights. The wrapper records their semantics.
        if arm != "D":
            controls[arm] = blob
        records[arm] = dict(epochs=epochs, digest=blob["digest"], losses=losses,
                            batches=signature(steps))
        print(part, arm, epochs, records[arm]["digest"], flush=True)
    m.check(orders["D"] == orders["U"] == orders["S"] and
            [s[:4] for s in orders["D"]] == orders["L"], "Different batch order")
    private = out/f"{name}-local.json"
    t.put(private, t.compact(controls))
    info = dict(stage=part, training=summary, initial=initial, arms=records, local=sha(private),
                main=sha(out/("selection.json" if part == "confirm" else "refit.json")),
                code=chk.source(), linear_order_matches=True)
    t.put(out/f"{name}.json", canonical(info))


def reopen(arm, blob):
    nets = rr.decode(blob)
    if arm == "L":
        return nets
    models = []
    for net, seed in zip(nets, rr.SEEDS, strict=True):
        model = create(arm, seed)
        model.load_state_dict(net.state_dict(), strict=True)
        models.append(model.eval())
    return models


def evaluate(archive, location, out, part):
    frozen_inputs(location, out, part)
    name = f"controls-{part}"
    freeze = chk.frozen(out, part)
    private = out/f"{name}-local.json"
    m.check(sha(private) == freeze["local"], "Changed control models")
    blobs = read(private)
    m.check(set(blobs) == set("USL") and all(blobs[k]["digest"] == freeze["arms"][k]["digest"]
            for k in blobs), "Wrong weight fingerprint")
    nets = {key: reopen(key, blob) for key, blob in blobs.items()}
    main = m.records(out/f"{part}.jsonl")
    chosen = rr.restore(out/("selected.json" if part == "confirm" else "final.json"))
    rows = []
    for ex, r in zip(t.examples(archive, location, part), main, strict=True):
        # The annotator sets contain tuples in memory and arrays on disk.
        m.check(t.compact(t.infer(ex, chosen)) == t.compact(r), "Other feature inputs, labels or segment order")
        ranks = {key: rr.ranked(ex.lexical, rr.predict(models, ex.x))[:3]
                 for key, models in nets.items()}
        rows.append(dict(id=r["id"], paper=r["paper"], **ranks))
    file = out/f"{name}.jsonl"
    t.put(file, b"".join(map(t.compact, rows)))
    report = chk.compute(out, part)
    t.put(out/f"{name}-scores.json", canonical(report))
    chk.verify(out, part)


if __name__ == "__main__":
    t.cli({f"{action}-{part}": (lambda a, l, o, f=fn, p=part: f(a, l, o, p))
           for part in ("confirm", "dev") for action, fn in (("fit", fit), ("score", evaluate))})
