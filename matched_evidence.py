"""Compare a single fault with both the canonical control and a fault-free, similar rewrite."""
from evidence.transfer_blind.score import pairs
from verifier_quality import evaluate


def measure(cases, rows, parents):
    """Use a declared lineage. No classifier, program text or tensor is inspected here."""
    ordinary = evaluate(cases, rows)
    canonical = next(iter(cases))
    if set(parents) != set(ordinary["paired"]):
        raise ValueError("Declare one matched control for every faulty variant")
    details = {}
    for fault, control in parents.items():
        if control not in cases or cases[control]["label"] != "correct":
            raise ValueError("Each matched control must be an approved correct implementation")
        base_hits = ordinary["paired"][fault]
        matched = pairs(rows[control], rows[fault])
        both = sorted(set(base_hits).intersection(matched))
        other = {c["check"] for c in rows[control]["checks"] if c["status"] == "failed"}
        shared = sorted(other.intersection(base_hits))
        valid = rows[canonical]["status"] == rows[control]["status"] == "passed"
        details[fault] = dict(control=control, control_status=rows[control]["status"],
            case_status=rows[fault]["status"], canonical=base_hits, matched=matched,
            supported_by_both=both, failed_on_correct_too=shared,
            complete_parents=valid, hit=bool(both) and valid)
    hits = sum(bool(r["supported_by_both"]) for r in details.values())
    full = sum(r["hit"] for r in details.values())
    return dict(ordinary=ordinary, details=details, dual_hits=hits, full_hits=full,
                qualified=bool(ordinary["qualified"] and full==len(parents)))


def contrasts(cases, rows, parents):
    """Send only anonymous development evidence to a repair model."""
    stats=measure(cases,rows,parents)
    output=[]
    baseline=next(iter(cases))
    def summary(k, keep):
        checks=[c for c in rows[k]["checks"] if c["check"] in keep]
        return dict(change=cases[k]["description"], rationale=cases[k]["basis"],
                    status=rows[k]["status"], checks=checks)
    for name,record in stats["details"].items():
        other=record["control"]
        focus={c["check"] for k in (other,name) for c in rows[k]["checks"] if c["status"]!="passed"}
        if not record["supported_by_both"]:
            focus.update(c["check"] for c in rows[name]["checks"])
        output.append(dict(canonical=summary(baseline,focus), valid_variant=summary(other,focus),
                       single_fault=summary(name,focus), supported=record["supported_by_both"],
                       non_discriminating=record["failed_on_correct_too"]))
    return output
