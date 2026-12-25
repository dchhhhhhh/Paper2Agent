"""Optional, schema-neutral observation evidence for a scientific repair request."""
from verification_observer import compare_sites


def measured_contrasts(control, alternative):
    """Compare traces of the same reviewed verifier on two independently valid subjects.

    No verdict, class name, case id, chosen function or language-model guess is
    used to locate an observation. Missing data result in less feedback.
    """
    changes=compare_sites(control,alternative)
    out=dict(incomplete=changes["incomplete"],ambiguous=changes["ambiguous"],
             unavailable=changes["unavailable"],observations=[])
    if out["incomplete"]:
        return out
    def select(report,point):
        matches=[p for p in report["pairs"]+report.get("partial",[])
                 if all(p[key]==point[key] for key in ("function","line","collection","field","shape"))]
        if len(matches)!=1:
            raise ValueError("Non-unique observation")
        item=matches[0]
        return {k:item[k] for k in ("difference","matches","records","closest") if k in item}
    for pair in changes["changes"]:
        point={k:pair[k] for k in ("function","line","collection","field","shape")}
        out["observations"].append(dict(**point,first=select(control,point),second=select(alternative,point)))
    return out
