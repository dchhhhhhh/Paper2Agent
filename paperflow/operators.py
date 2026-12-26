"""Lower finite, shape-checked tensor programs into two previously reviewed backbones.

The model chooses the dataflow, including order, axes, scaling and gradient paths.
No identifier, expression, comment or Python fragment from the response is copied to code.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from textwrap import indent

from verification_planner import obj, TEXT
from .catalog import ROOT, read, sha


@dataclass(frozen=True)
class Op:
    arguments: str
    result: str
    expression: str
    description: str

    def describe(self):
        return f"({self.arguments}) -> {self.result} | {self.description}"


# Each type denotes a bounded shape. Dynamic dimensions come from the checked inputs.
ATTENTION = {
    "sdpa": Op("A A A", "A", "F.scaled_dot_product_attention({0}, {1}, {2}, dropout_p=drop)",
               "Scaled dot product attention, Q K V in order. Contracts across penultimate axis. Uses dropout."),
    "swap": Op("A", "A", "{0}.transpose(1, 2)", "Interchange axes 1 and 2."),
    "causal": Op("A A A", "A", "F.scaled_dot_product_attention({0}, {1}, {2}, dropout_p=drop, is_causal=True)",
                 "Causal scaled dot product attention."),
    "stop": Op("A", "A", "{0}.detach()", "Stop gradients."),
}
BLOCK = {
    "attention": Op("H", "H", "self.attention({0})", "Apply multi-head attention and output projection."),
    "dropout": Op("H", "H", "self.attention_output_dropout({0})", "Apply attention-output dropout."),
    "sum": Op("H H", "H", "{0} + {1}", "Elementwise addition."),
    "norm1": Op("H", "H", "self.norm1({0})", "First feature LayerNorm."),
    "norm2": Op("H", "H", "self.norm2({0})", "Second feature LayerNorm."),
    "ff": Op("H", "H", "self.ffn({0})", "Shared nonlinear feed-forward transformation including dropout."),
    "stop": Op("H", "H", "{0}.detach()", "Stop gradients."),
}
FORECAST = {
    "normalize": Op("X", "X", "({0} - mean) / scale", "Subtract historical mean, divide by historical std."),
    "restore": Op("X", "X", "{0} * scale + mean", "Multiply by historical std and add historical mean."),
    "to_vars": Op("X", "V", "{0}.transpose(1, 2)", "Transpose time and variable axes."),
    "to_time": Op("V", "X", "{0}.transpose(1, 2)", "Transpose variable and time axes."),
    "embed": Op("V", "H", "self.embedding_dropout(self.embedding({0}))", "Shared last-axis embedding with dropout."),
    "stack": Op("H", "H", "_encoder_stack(self.encoder, {0})", "Apply all configured blocks in sequence."),
    "readout": Op("H", "V", "self.projection({0})", "Shared last-axis projection to prediction length."),
    "stop": Op("H", "H", "{0}.detach()", "Stop gradients."),
}
LOSS = {
    "divide": Op("L", "L", "{0} / temperature", "Divide full logits by temperature."),
    "stop_logits": Op("L", "L", "{0}.detach()", "Stop logits gradient."),
    "label": Op("L", "Y", "{0}.gather(1, labels.reshape(-1, 1))", "Gather ground-truth column per row."),
    "remaining": Op("L", "R", "{0}.masked_select(mask).reshape(labels.size(0), -1)",
                    "Keep all columns except the ground-truth column, in order."),
    "logsum": Op("R", "Y", "torch.logsumexp({0}, 1, keepdim=True)", "Log-sum-exp across remaining classes."),
    "maximum": Op("R", "Y", "{0}.amax(1, keepdim=True)", "Maximum across remaining classes."),
    "pair": Op("Y Y", "D", "torch.cat(({0}, {1}), dim=1)", "Concatenate two single columns into binary logits."),
    "binary_logp": Op("D", "P", "F.log_softmax({0}, dim=1)", "Log softmax over binary logits."),
    "other_logp": Op("R", "Q", "F.log_softmax({0}, dim=1)", "Log softmax over remaining logits."),
    "binary_kl": Op("P P", "S", "F.kl_div({1}, {0}, reduction='batchmean', log_target=True)",
                    "Mean over rows of KL(first distribution || second), log probabilities as inputs."),
    "other_kl": Op("Q Q", "S", "F.kl_div({1}, {0}, reduction='batchmean', log_target=True)",
                   "Mean over rows of KL(first distribution || second), log probabilities as inputs."),
    "scale": Op("S", "S", "{0} * (temperature ** 2)", "Multiply scalar by temperature squared."),
    "stop_loss": Op("S", "S", "{0}.detach()", "Stop scalar gradient."),
    "sum": Op("S S", "S", "{0} + {1}", "Add two scalar losses."),
}

# names -> (bound inputs, result types, vocabulary, number of instructions)
SPACES = {
    "attention": ({"q": "A", "k": "A", "v": "A"}, "A", ATTENTION, 10),
    "block": ({"tokens": "H"}, "H", BLOCK, 14),
    "forecast": ({"x": "X"}, "X", FORECAST, 12),
    "loss": ({"student_logits": "L", "teacher_logits": "L"}, "S S", LOSS, 36),
}
PARTS = {"itransformer": ("attention", "block", "forecast"), "dkd": ("loss",)}
DESCRIPTIONS = {
    "itransformer": ("A is [batch, heads, variables, head_width] initially and must be returned in the same "
                     "layout. Attention receives already projected Q,K,V. The caller merges heads and projects. "
                     "H is [batch, variables, hidden]. Use both configured LayerNorms, attention output dropout "
                     "and the feed-forward module of the block. X is [batch, 96, variables], V [batch, variables, "
                     "96]. History normalization enabled. History length equals horizon. Prediction in X layout."),
    "dkd": ("L is [batch, classes] raw logits. Labels, positive temperature supplied implicitly. Teacher fixed, "
            "student trainable. Return two scalars S in paper order before mixing weights, each including the "
            "common temperature factor. R excludes the true label. Y is one column. D is two columns.")
}


def grammar(parts):
    description, schemas = {}, {}
    strings = {"type": "array", "items": TEXT}
    for part in parts:
        inputs, outputs, ops, limit = SPACES[part]
        description[part] = {"inputs": inputs, "required_types": outputs.split(), "max_steps": limit,
                             "operations": {k: v.describe() for k, v in ops.items()}}
        step = obj(op={"type": "string", "enum": list(ops)}, args=strings)
        schemas[part] = obj(steps={"type": "array", "items": step}, outputs=strings)
    return description, obj(**schemas)


def compile_part(part, program):
    inputs, outputs, ops, limit = SPACES[part]
    values, parents, lines = dict(inputs), {}, []
    if (not isinstance(program, dict) or set(program) != {"steps", "outputs"}
            or not isinstance(program["steps"], list) or not 1 <= len(program["steps"]) <= limit):
        raise ValueError("计算步骤格式或数量有误 " + part)
    for i, row in enumerate(program["steps"]):
        if not isinstance(row, dict) or set(row) != {"op", "args"} or row["op"] not in ops:
            raise ValueError("未支持的张量操作")
        op, args = ops[row["op"]], row["args"]
        if not isinstance(args, list) or [values.get(a) for a in args] != op.arguments.split():
            raise ValueError(f"{part} 第 {i+1} 步的参数顺序、来源或类型有误")
        key = f"v{i}"
        values[key], parents[key] = op.result, args
        # args have to be exact keys of the bounded, compiler-owned symbol table.
        lines.append(f"{key} = " + op.expression.format(*args))
    result = program["outputs"]
    if not isinstance(result, list) or [values.get(v) for v in result] != outputs.split():
        raise ValueError("输出类型不符合契约 " + part)
    used = set(result)
    for variable, args in reversed(parents.items()):
        if variable in used:
            used.update(args)
    if not set(parents).issubset(used):
        raise ValueError("存在不参与输出的操作 " + part)
    return lines, result


def base_code(profile):
    if sha(profile.candidate) != read(ROOT/"paperflow/releases.json")[profile.key]["base"]:
        raise ValueError("历史模型与已核对的版本不一致")
    return profile.candidate.read_text(encoding="utf-8")


def lower(profile, programs, *, observe=False):
    """Compile the model-selected operators into a standalone training module."""
    if set(programs) != set(PARTS[profile.key]):
        raise ValueError("缺少主干所需的计算程序")
    converted = {part: compile_part(part, value) for part, value in programs.items()}
    if observe:
        # Wrap only compiler-owned expressions. The saved training module is always uninstrumented.
        for part, (lines, _) in converted.items():
            for i, row in enumerate(programs[part]["steps"]):
                template = SPACES[part][2][row["op"]].expression
                inputs = [f"_probe.before({part!r},{i},{j},{v})" for j,v in enumerate(row["args"])]
                lines[i] = f"v{i} = _probe.after({part!r},{i},{template.format(*inputs)})"
    source = base_code(profile)
    if profile.key == "dkd":
        lines, result = converted["loss"]
        source = source[:source.index("def dkd_components(")]
        source += "def dkd_components(student_logits, teacher_logits, labels, temperature):\n"
        source += "    mask = ~F.one_hot(labels, num_classes=student_logits.size(1)).bool()\n"
        source += indent("\n".join(lines + ["return " + ", ".join(result)]), "    ") + "\n"
    else:
        a, result = converted["attention"]
        start = source.index("        # Softmax is over")
        end = source.index("        # Concatenate heads", start)
        body = ["drop = self.attention_dropout if self.training else 0.0", *a, f"attended = {result[0]}"]
        source = source[:start] + indent("\n".join(body), "        ") + "\n" + source[end:]
        lines, result = converted["block"]
        start = source.index("        # U = LayerNorm")
        end = source.index("class Forecaster", start)
        block = indent("\n".join([*lines, f"return {result[0]}"]), "        ")
        source = source[:start] + block + "\n\n\n" + source[end:]
        lines, result = converted["forecast"]
        source = source[:source.index("        normalized = ")]
        source += indent("\n".join([*lines, f"return {result[0]}.contiguous()"]), "        ") + "\n"
        source += "\n\ndef _encoder_stack(layers, tokens):\n    for layer in layers:\n"
        source += "        tokens = layer(tokens)\n    return tokens\n"
    ast.parse(source)
    return source


def insert_edge(program, step, arg, ops):
    """Reindex a straight-line program after editing just one consumer's input."""
    rows, refs = [], {}
    if not ops or not 0 <= step <= len(program["steps"]):
        raise ValueError("Invalid mutation")
    def append(op, args):
        rows.append(dict(op=op, args=args))
        return "v"+str(len(rows)-1)
    def edit(i, names):
        args = [refs.get(n,n) for n in names]
        if step == i:
            if not 0 <= arg < len(args):
                raise ValueError("Unknown consumer input")
            for op in ops:
                args[arg] = append(op,[args[arg]])
        return args
    for i, row in enumerate(program["steps"]):
        refs[f"v{i}"] = append(row["op"], edit(i,row["args"]))
    return dict(steps=rows, outputs=edit(len(program["steps"]),program["outputs"]))


def gradient_variant(profile, programs):
    """Controlled negative for demonstrations, kept outside every verification step."""
    from copy import deepcopy
    data = deepcopy(programs)
    if profile.key == "itransformer":
        part, op, name, cut = "attention", "sdpa", "q", "stop"
    else:
        part, op, name, cut = "loss", "label", "student_logits", "stop_logits"
    rows = data[part]["steps"]
    deps = {}
    for i,row in enumerate(rows):
        inputs = [deps.get(k,{k}) for k in row["args"]]
        if row["op"] == op and name in inputs[0]:
            data[part] = insert_edge(data[part],i,0,[cut])
            compile_part(part,data[part])
            return data
        deps[f"v{i}"] = set().union(*inputs)
    raise ValueError("当前计算图没有适于演示的可训练分支")


def inject(profile, programs):
    """A controlled mutation *in the input graph*. There is no fault flag in the compiler."""
    from copy import deepcopy
    bad = deepcopy(programs)
    if profile.key == "dkd":
        loss = bad["loss"]
        loss["steps"].append({"op": "stop_loss", "args": [loss["outputs"][1]]})
        loss["outputs"][1] = "v" + str(len(loss["steps"])-1)
    else:
        # Exchange the axes before and after SDPA. The external shape stays identical.
        part = bad["attention"]
        names = {k: k for k in ("q", "k", "v")}
        steps = []

        def append(op, args):
            steps.append({"op": op, "args": args})
            return f"v{len(steps)-1}"

        for i, row in enumerate(part["steps"]):
            args = [names[key] for key in row["args"]]
            if row["op"] == "sdpa":
                outputs = append("sdpa", [append("swap", [a]) for a in args])
                names[f"v{i}"] = append("swap", [outputs])
            else:
                names[f"v{i}"] = append(row["op"], args)
        bad["attention"] = {"steps": steps, "outputs": [names[k] for k in part["outputs"]]}
    if bad == programs:
        raise ValueError("未成功生成负例")
    return bad
