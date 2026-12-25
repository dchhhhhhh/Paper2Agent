"""Supplemental diagnostics. No input from here is used for selection or generation."""
import argparse
import builtins
import symtable
import sys

from .run import verifier, panel, worker, digest
from .assess import check_seal, rows


def undefined_names(code):
    """Flag direct unresolved global reads. This is a narrow diagnostic, not full static analysis."""
    root=symtable.symtable(code,"<reviewed>","exec")
    known=set(dir(builtins))|{"__name__"}
    known.update(s.get_name() for s in root.get_symbols()
                 if s.is_imported() or s.is_assigned() or s.is_namespace())
    issues=[]
    def visit(scope):
        for s in scope.get_symbols():
            if s.is_global() and s.is_referenced() and s.get_name() not in known:
                issues.append(dict(scope=scope.get_name(),definition=scope.get_lineno(),
                                   unknown=s.get_name()))
        for child in scope.get_children():
            visit(child)
    visit(root)
    return issues


def trace_names(task,stage,arm,case):
    """Rerun a single reviewed case and report NameError locations, including caught errors."""
    _,stamp,n=panel(task,stage)
    path=verifier(task,arm)
    expected=rows(task,stage,arm)[case]["status"]
    events=[]
    def trace(frame,event,arg):
        if frame.f_code.co_filename!="<reviewed>":
            return None
        if event=="exception" and issubclass(arg[0],NameError):
            events.append(dict(function=frame.f_code.co_name,line=frame.f_lineno,
                               exception=arg[0].__name__,name=getattr(arg[1],"name",None)))
        return trace
    prev=sys.gettrace()
    try:
        sys.settrace(trace)
        raw=worker("score",task,stage,n,stamp,arm,case,digest(path))
    finally:
        sys.settrace(prev)
    return dict(task=task,stage=stage,arm=arm,case=case,original=expected,
                replay=raw["status"],events=events)


def static_audit():
    return {t:{a:undefined_names(verifier(t,a).read_text(encoding="utf8"))
               for a in pick["pool"]} for t,pick in check_seal().items()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace",nargs=4,metavar=("TASK","STAGE","ARM","CASE"))
    args=p.parse_args()
    print(trace_names(*args.trace) if args.trace else static_audit())
