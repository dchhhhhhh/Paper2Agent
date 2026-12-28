"""Retry numerically unresolved derivatives where a scalar sum hides a weak term.

Read-only evidence for smooth objectives. A derivative disagreement is not permission
to change a detached target or to start training.
"""
from __future__ import annotations

import math

import torch

from . import curvature, retrace, sparse
from .retrace import require

ATEN = torch.ops.aten
UNIT = 32*retrace.EPS


class Scalars(torch.fx.Interpreter):
    """Capture only scalar boundaries. Never approximate nonlinear operations."""
    def run_node(self, node):
        value = super().run_node(node)
        if isinstance(value,torch.Tensor) and value.dtype==torch.double and value.numel()==1:
            self.values[node] = float(value.detach())
        return value

    def read(self, xs, seed):
        self.values = {}
        torch.random.default_generator.manual_seed(seed+91)
        return float(self.run(*(x.detach().clone().requires_grad_() for x in xs)).detach())

    def split(self, index):
        nodes = list(self.module.graph.nodes)
        changed = { [p for p in nodes if p.op=="placeholder"][index] }
        pieces = []
        for p in nodes:
            if changed.intersection(p.all_input_nodes):
                changed.add(p)

        def visit(x, sign, depth=0):
            require(depth < 48 and len(pieces)<64, "Excessive additive graph")
            if isinstance(x,(int,float)):
                pieces.append((float(x),sign,False))
                return
            require(x in self.values, "Expected a scalar boundary")
            if x in changed and x.op=="call_function":
                op = x.target
                if op in (ATEN.add.Tensor,ATEN.sub.Tensor) and x.kwargs.get("alpha",1)==1 and len(x.args)==2:
                    visit(x.args[0],sign,depth+1)
                    visit(x.args[1],sign if op==ATEN.add.Tensor else -sign,depth+1)
                    return
                if op in (ATEN.alias.default,ATEN.neg.default,ATEN.sum.default) and x.args[0] in self.values:
                    visit(x.args[0],-sign if op==ATEN.neg.default else sign,depth+1)
                    return
            pieces.append((x, sign, x in changed))

        visit(nodes[-1].args[0],1)
        return pieces

    def terms(self, layout, active):
        return [s*(self.values[x] if isinstance(x,torch.fx.Node) else x)
                for x,s,depends in layout if depends==active]


def check_sum(value, fixed, active):
    terms = fixed+active
    scale = math.fsum(map(abs, terms))
    require(all(math.isfinite(x) for x in terms) and abs(math.fsum(terms)-value)<=UNIT*scale,
            "Expansion changed the output")


def residual(record, center, origin):
    """Compare signed changes, charging roundoff on active terms before centering."""
    v = record["parts"]
    absolute = math.fsum(max(abs(a),abs(b)) for a,b in zip(origin,v,strict=True))
    delta = math.fsum(b-a for a,b in zip(origin,v,strict=True))
    visible = max(abs(center),abs(record["value"]),absolute)
    require(abs((record["value"]-center)-delta)<=UNIT*visible, "Resolved changes differ")
    return delta, absolute


def reduce(rows, center, origin, back, replay):
    samples = []
    bounds = []
    visible = []
    for row in rows:
        a,b = row["left"],row["right"]
        x,u = residual(a,center,origin)
        y,v = residual(b,center,origin)
        samples.append(dict(h=row["h"],left=x,right=y))
        bounds.append(UNIT*max(u,v)/row["h"])
        visible.append(abs(b["value"]-a["value"])>UNIT*max(abs(a["value"]),abs(b["value"]),abs(center)))
    measurements = []
    for i in range(0,len(rows)-3,2):
        pair = curvature.pair(samples[i:i+4],0.,back,replay)
        floors = [(bounds[j]+4*bounds[j+2])/3 for j in (i,i+1)]
        resolved = all(f<=pair[k]["tolerance"]/4 for f,k in zip(floors,("first","second"),strict=True))
        ok = pair["confirmed"] and resolved and all(visible[i:i+2])
        measurements.append(dict(pair=pair, floors=floors, visible=visible[i:i+2], confirmed=ok))
    return dict(measurements=measurements,confirmed=any(s["confirmed"] for s in measurements))


def probe(fn, xs, seed, center, lead, earlier):
    index,q = lead["index"],lead["coordinate"]
    x = xs[index]
    at = tuple(int(k) for k in torch.unravel_index(torch.tensor(q),x.shape))
    point = float(x[at].detach())
    saved = [t.detach().clone() for t in xs]
    torch.random.default_generator.manual_seed(seed+91)
    graph,_ = retrace.graph(fn,xs)
    engine = Scalars(graph)
    require(engine.read(xs,seed)==center and all(torch.equal(t,p) for t,p in zip(xs,saved,strict=True)),
            "Different traced center")
    layout = engine.split(index)
    origin,fixed = (engine.terms(layout,k) for k in (True,False))
    require(origin, "No scalar depends on the selected leaf")
    check_sum(center,fixed,origin)
    rows = []
    try:
        for prior in earlier["rows"]:
            h = prior["h"]
            require(point-h<point<point+h, "Lost step")
            row = dict(h=h)
            for key,d in (("left",-h),("right",h)):
                with torch.no_grad():
                    x[at]=point+d
                torch.random.default_generator.manual_seed(seed+91)
                value = float(retrace.objective(fn).detach())
                repeated = engine.read(xs,seed)
                require(value==repeated==prior[key] and engine.terms(layout,False)==fixed, "Changed path")
                parts = engine.terms(layout,True)
                check_sum(value,fixed,parts)
                row[key]=dict(value=value,parts=parts)
            rows.append(row)
    finally:
        with torch.no_grad():
            x.copy_(saved[index])
    torch.random.default_generator.manual_seed(seed+91)
    require(float(retrace.objective(fn).detach())==center==engine.read(xs,seed)
            and engine.terms(layout,True)==origin and engine.terms(layout,False)==fixed
            and all(torch.equal(t,p) for t,p in zip(xs,saved,strict=True)), "Endpoint changed")
    return dict(origin=origin,fixed=fixed,rows=rows,calls=1+2*len(rows),replays=2+2*len(rows),traces=1,
                **reduce(rows,center,origin,lead["backward"],lead["replay"]))


def supplement(prior, previous, count, rebuild):
    require(prior["training_authorized"] is previous["training_authorized"] is False, "Unexpected authority")
    result = dict(status=previous["status"], coordinates=previous["coordinates"], training_authorized=False,
                  conditions=[], calls=0, replays=0, traces=0)
    if previous["status"]!="inconclusive" or not previous["conditions"]:
        return result
    records=prior["base"]["conditions"]
    positions=[[[c["index"],c["coordinate"]] for c in r["candidates"]] for r in records]
    require(len(records)==2 and records[0]["seed"]!=records[1]["seed"] and positions[0]==positions[1]
            and 0<len(positions[0])<=sparse.LIMIT, "Unmatched locations")
    complete = True
    for row,old in zip(records,previous["conditions"],strict=True):
        seed=row["seed"]
        require(seed==old["seed"],"Wrong observation")
        measurements=[]
        for loc,source in zip(row["candidates"],old["measurements"],strict=True):
            if source is None or source["confirmed"]:
                measurements.append(None)
                continue
            with torch.random.fork_rng(devices=[]),torch.enable_grad(),rebuild(seed) as (fn,xs):
                retrace.validate_inputs(xs)
                require(len(xs)==count,"Leaves changed")
                result_one=probe(fn,xs,seed,row["center"],loc,source)
            measurements.append(result_one)
            complete=complete and result_one["confirmed"]
            for k in ("calls","replays","traces"):
                result[k]+=result_one[k]
        result["conditions"].append(dict(seed=seed,measurements=measurements))
    if complete and result["traces"]:
        result.update(status="failed",coordinates=positions[0])
    return result


def inspect(seeds, count, rebuild):
    prior=sparse.inspect(seeds,count,rebuild)
    try:
        previous=curvature.supplement(prior["base"],prior["extended"],count,rebuild)
        return supplement(prior,previous,count,rebuild)
    except (RuntimeError,ArithmeticError,AttributeError,IndexError,KeyError,TypeError,ValueError) as exc:
        return dict(status="inconclusive", coordinates=None, training_authorized=False, conditions=[],
                    calls=None,replays=None,traces=None,error=type(exc).__name__)
