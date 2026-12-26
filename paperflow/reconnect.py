"""Minimal, evidence-driven repair on the bounded graph, with no answer template.

Only a unary gradient barrier whose forward implementation is literally the
identity is eligible. Intermediate forward values, consumers, RNG draws and
parameter identities are preserved. Never infer a fault from an operator name.
"""
from __future__ import annotations

from .differential import conclusion, exercise
from .operators import SPACES, compile_part
from .store import signature

LIMIT = 3
MAX_EDITS = 8


def contract(part, program, affected):
    """Drop just the proved identity nodes. Rebase every consumer in topological order."""
    compile_part(part, program)
    inputs, _, vocabulary, _ = SPACES[part]
    names = {n:n for n in inputs}
    kept = []
    if not affected or not affected.issubset(range(len(program["steps"]))):
        raise ValueError("无效的断路位置")
    for i,row in enumerate(program["steps"]):
        op = vocabulary[row["op"]]
        args = [names[arg] for arg in row["args"]]
        if i in affected:
            if (len(args) != 1 or op.expression != "{0}.detach()" or op.arguments != op.result):
                raise ValueError("候选变化会影响前向计算")
            names[f"v{i}"] = args[0]
        else:
            names[f"v{i}"] = f"v{len(kept)}"
            kept.append(dict(op=row["op"],args=args))
    after = dict(steps=kept,outputs=[names[y] for y in program["outputs"]])
    compile_part(part,after)
    return after


def step(graph, proof):
    parts = {}
    for part, i, arg, instance in proof["matched"]:
        if (part not in graph or arg != 0 or type(i) is not int or type(instance) is not int or instance < 0):
            raise ValueError("未匹配到可重连的输入")
        parts.setdefault(part,set()).add(i)
    if not parts or proof["status"] != "failed":
        raise ValueError("没有一致的断路证据")
    after = graph.copy()
    for name, nodes in parts.items():
        after[name] = contract(name,graph[name],nodes)
    return after, {k:sorted(v) for k,v in sorted(parts.items())}


def plan(profile, graph, proof, *, recorded=None):
    """Generate or reconstruct the intervention. A tentative patch cannot authorize training."""
    existing = recorded is not None
    history = []
    start = signature(graph)
    allowed = set(proof["parts"])
    budget = MAX_EDITS
    while (len(history)<LIMIT and proof["status"]=="failed" and
           set(proof["parts"]).issubset(allowed)):
        try:
            new, dropped = step(graph,proof)
        except ValueError:
            break
        budget -= sum(len(v) for v in dropped.values())
        if budget < 0:
            break
        if existing:
            if len(recorded["rounds"]) <= len(history):
                raise ValueError("缺少局部干预证据")
            trials = recorded["rounds"][len(history)]["trials"]
        else:
            trials = exercise(profile,new)
        proof = conclusion(trials)
        history.append(dict(removed=dropped, after=signature(new), trials=trials, proof=proof))
        graph = new
    record = dict(start=start, rounds=history, parts=sorted(allowed), result=signature(graph),
                  status="ready" if history and proof["status"]=="passed" else "unresolved")
    if existing and record != recorded:
        raise ValueError("干预记录与原始程序不符")
    return graph, record


def eligible(result, control, all_checks):
    """A hold can propose repair only for a linked, observed but ambiguous structural check.

    Unrelated gaps, missing measurements, and disagreements block the proposal.
    Existing two-witness decisions remain intact for failures of forward equations.
    """
    from .validation import CONTROL_LINK
    proof = result["gradient_check"]
    if proof["status"] != "failed":
        return False
    if result["decision"] == "repair":
        return True
    if result["decision"] != "hold" or result["independent_status"] != "passed" or result["missing"]:
        return False
    observed = {r["check"]:r["status"] for r in control["checks"]}
    if (len(observed) != len(control["checks"]) or set(observed) != all_checks
            or set(observed.values()) != {"passed","inconclusive"}):
        return False
    uncertain = {key for key,v in observed.items() if v=="inconclusive"}
    linked = {name for part in proof["parts"] for name in CONTROL_LINK.get(part,((),()))[1]}
    return bool(uncertain) and uncertain <= linked and set(proof["parts"]) <= {
        t["id"] for t in result["mechanisms"]}


def propose(profile, graph, result, control, required, *, record=None):
    """May upgrade hold to repair. Cannot upgrade any decision to pass."""
    if not eligible(result,control,required):
        if record is not None and record.get("path_patch") is not None:
            raise ValueError("缺少支持这次修改的独立检查")
        return result
    previous = None if record is None else record.get("path_patch")
    if record is not None and not isinstance(previous,dict):
        raise ValueError("缺少数值干预结果")
    proof = result["gradient_check"]
    _, patch = plan(profile,graph,proof,recorded=previous)
    result["path_patch"] = patch
    if patch["status"] != "ready":
        result.update(decision="hold",reason="局部修改后仍未找回稳定梯度，等待复核")
        return result
    if result["decision"] == "hold":
        result["confirmed"] = list(patch["parts"])
        for row in result["mechanisms"]:
            if row["id"] in patch["parts"]:
                row.update(status="failed",corroborated=True)
                row["independent_failures"].append("whole_gradient")
                row["control_failures"].append("edge_gradient")
    result.update(decision="repair",reason="局部重连后两组梯度恢复一致，需重新执行全部独立检查")
    return result
