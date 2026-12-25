"""Limit record copying to an exact plain class, including indirectly sourced records.

The original static policy is used unchanged for panels and all existing archives.
No new access to arbitrary objects or builtins is granted to the generated code.
This is a reproducibility check for manually reviewed code, not a sandbox.
"""
import ast
from verification_planner import digest


def copy_sites(tree):
    names={s.name for s in tree.body if isinstance(s,ast.ClassDef)
           and not (s.bases or s.keywords or s.decorator_list)
           and len(s.body)==1 and isinstance(s.body[0],ast.Pass)}
    allowed=set()
    targets=set()
    for node in ast.walk(tree):
        if not (isinstance(node,ast.Expr) and isinstance(node.value,ast.Call)):
            continue
        call=node.value
        if not (isinstance(call.func,ast.Attribute) and call.func.attr=="update"
                and len(call.args)==1 and not call.keywords):
            continue
        terms=(call.func.value,call.args[0])
        if all(isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=="vars"
               and len(x.args)==1 and not x.keywords and isinstance(x.args[0],ast.Name)
               for x in terms):
            allowed.update(x.func for x in terms)
            targets.add(terms[0].args[0].id)
    if not allowed:
        return set(),None
    if len(names)!=1:
        raise ValueError("Require exactly one plain record type")
    name,=names
    if sum(isinstance(n,ast.ClassDef) and n.name==name for n in ast.walk(tree))!=1:
        raise ValueError("Duplicate record type")
    # Destination records must have a visible local constructor. Both operands
    # must also have that exact type when the expression is evaluated.
    declared={n.targets[0].id for n in ast.walk(tree) if isinstance(n,ast.Assign)
              and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
              and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name)
              and n.value.func.id==name and not (n.value.args or n.value.keywords)}
    if not targets.issubset(declared):
        raise ValueError("Missing plain record constructor")
    for node in ast.walk(tree):
        if ((isinstance(node,ast.Name) and node.id==name and not isinstance(node.ctx,ast.Load))
            or isinstance(node,ast.arg) and node.arg in (name,"vars")
            or isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in (name,"vars")
            or isinstance(node,ast.alias) and (node.asname or node.name) in (name,"vars")):
            raise ValueError("Shadowing is forbidden")
    return allowed,name


# Same blocked names, attributes, imports and dynamic-code restrictions as panels.py.
def guarded_inspection(text):
    tree=ast.parse(text)
    copies,record=copy_sites(tree)
    imports=set()
    forbidden={"eval","exec","compile","open","print","help","input","globals","locals",
               "vars","breakpoint","__import__","exit","quit","execfile"}
    blocked={"load","save","loadtxt","savetxt","fromfile","tofile","from_file","memmap",
             "system","popen","ctypes","subprocess","requests","distributed","multiprocessing",
             "load_library","cpp_extension","__globals__","__subclasses__","__builtins__",
             "hub","package","serialization","savez","savez_compressed","cuda","to_pickle"}
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            imports.update(x.name for x in node.names)
        if isinstance(node,ast.ImportFrom):
            if node.level or not node.module or any(x.name in blocked or x.name=="*" for x in node.names):
                raise ValueError("Unsupported import")
            imports.add(node.module)
        if isinstance(node,ast.Name) and node.id in forbidden|{"__builtins__"} and node not in copies:
            raise ValueError(f"Unsupported name {node.id}")
        if isinstance(node,ast.Attribute) and node.attr in blocked:
            raise ValueError(f"Unsupported attribute {node.attr}")
    if not imports.issubset({"torch","torch.nn","torch.nn.functional","torch.overrides","math","numpy"}):
        raise ValueError(f"Unreviewed import set: {sorted(imports)}")
    return dict(imports=sorted(imports),record=record,sites=sorted(set(x.lineno for x in copies)))


def load_guarded(path,stamp,policy):
    from verification_planner import read_json
    if digest(path)!=stamp:
        raise ValueError("Source changed")
    source=path.read_bytes()
    actual=guarded_inspection(source)
    if (policy!=actual or read_json(path.parent/"review.json")!=dict(sha256=stamp,**actual)):
        raise ValueError("Review does not match the input")
    return checked_namespace(source,actual["record"])


def checked_namespace(source,name):
    # Never hand a generated verifier the object's attribute dictionary.
    record=None
    class CopyOnly:
        __slots__=("value",)
        def __init__(self,value):
            if record is None or type(value) is not record:
                raise TypeError("Only exact plain records can be copied")
            self.value=value
        def update(self,other):
            if type(other) is not CopyOnly:
                raise TypeError("A plain record source is required")
            vars(self.value).update(vars(other.value))
    env={"__name__":"_reviewed_submission","vars":CopyOnly}
    exec(compile(source,"<reviewed>","exec"),env)
    if name is not None:
        record=env[name]
        if (type(record) is not type or record.__bases__!=(object,) or record.__name__!=name
            or record.__module__!=env["__name__"] or env["vars"] is not CopyOnly):
            raise TypeError("The declared record type was changed")
    return env
