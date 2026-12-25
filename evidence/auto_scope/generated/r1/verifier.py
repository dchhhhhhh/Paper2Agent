import numpy as np
import torch
import torch.nn.functional as F

CONFIG = dict(C=1, C_s=8, C_t=32, H=16, W=24, T=10, N_s=4, N_t=3, groups=4, kernels=[3, 5, 7, 11])
B = 2
LABELS = ('E1', 'E2', 'E3', 'D1', 'D2', 'D3')


def snapshot(x):
    return x.numpy(force=True).astype(np.float64, copy=True)


def error(x, y):
    if x is None or y is None or x.shape != y.shape:
        return float('inf')
    return float(np.max(np.abs(x - y)))


def close(x, y):
    return error(x, y) <= 2e-5 * (1 + np.max(np.abs(y)))


def center(x, h, w):
    if x is None or x.ndim != 4 or x.shape[2] < h or x.shape[3] < w:
        return None
    i, j = (x.shape[2] - h) // 2, (x.shape[3] - w) // 2
    return x[:, :, i:i+h, j:j+w]


class Recorder(torch.overrides.TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.events = []
        self.stack = []
        self.ends = []

    def enter(self, module, inputs):
        self.stack.append(len(self.events))

    def leave(self, module, inputs, output):
        start = self.stack.pop()
        if isinstance(output, torch.Tensor) and output.ndim in (4, 5) and output.shape[0] == B:
            self.ends.append((start, len(self.events), snapshot(output)))

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = {} if kwargs is None else kwargs
        def arg(i, name):
            return args[i] if len(args) > i else kw.get(name)
        kind, kernel = 'v', None
        if func in (F.conv2d, F.conv_transpose2d):
            kind = 'c'
            kernel = tuple(arg(1, 'weight').shape[-2:])
        elif func is F.linear:
            kind = 'f'
        elif func in (F.leaky_relu, F.leaky_relu_, F.relu, torch.relu):
            kind = 'a'
        elif func in (F.group_norm, torch.group_norm, F.layer_norm, torch.layer_norm, F.batch_norm, F.instance_norm):
            kind = 'n'
        elif func is F.pad:
            kind = 'pad'
        x = snapshot(arg(0, 'input')) if kind != 'v' else None
        out = func(*args, **kw)
        if isinstance(out, torch.Tensor) and out.ndim >= 2 and out.is_floating_point():
            y = snapshot(out)
            if kind == 'f' and y.shape[-1] == 16 and y.size == B * 16 * 4 * 6:
                x = x.reshape(B, 4, 6, -1).transpose(0, 3, 1, 2)
                y = y.reshape(B, 4, 6, 16).transpose(0, 3, 1, 2)
                kind, kernel = 'c', (1, 1)
            if kind == 'c' and kernel == (1, 1) and y.shape == (B, 16, 4, 6):
                kind = 'b'
            self.events.append((kind, x, y, kernel))
        return out


def operand(events, pos, h, w):
    x = events[pos][1]
    if x.ndim != 4:
        return None
    if x.shape[-2:] != (h, w):
        for kind, src, dst, _ in reversed(events[:pos]):
            if kind == 'pad' and src.ndim == 4 and close(x, dst):
                x = src
                if x.shape[-2:] == (h, w):
                    break
    return center(x, h, w)


def feature(x, c):
    if x is None or x.size != B * c * 4 * 6:
        return None
    if x.shape[-2:] == (4, 6):
        return x.reshape(B, c, 4, 6)
    if x.shape[-1] == c:
        return x.reshape(B, 4, 6, c).transpose(0, 3, 1, 2)
    return None


def stages(trace):
    e = trace.events
    groups = []
    for j, item in enumerate(e):
        if item[0] == 'b':
            if groups and not any(v[0] == 'c' for v in e[groups[-1][-1]+1:j]):
                groups[-1].append(j)
            else:
                groups.append([j])
    if len(groups) != 6:
        return []
    terminal = next((j for j in range(groups[-1][-1]+1, len(e)) if e[j][0] == 'c' and e[j][1].shape[:2] == (B * 10, 8)), len(e))
    blocks = []
    for i, projections in enumerate(groups):
        start = projections[0]
        stop = groups[i+1][0] if i < 5 else terminal
        previous = groups[i-1][-1] if i else -1
        c = 80 if i == 5 else 32
        branches = [j for j in range(projections[-1]+1, stop) if e[j][0] == 'c' and e[j][3] != (1, 1)]
        acts = [j for j in range(projections[-1]+1, stop) if e[j][0] == 'a']
        last = max(branches + acts + projections)
        boxes = [feature(z, c) for lo, hi, z in trace.ends if previous < lo <= start and last < hi <= stop]
        boxes = [z for z in boxes if z is not None]
        consumer = operand(e, stop, 4, 6) if stop < len(e) else None
        if i == 5:
            consumer = feature(consumer, c)
        candidates = [feature(e[j][2], c) for j in range(last, stop)]
        candidates = [z for z in candidates if z is not None]
        z = boxes[-1] if boxes else None
        if z is None:
            for v in reversed(candidates):
                if consumer is not None and any(close(v, consumer[:, k:k+c]) for k in range(0, consumer.shape[1]-c+1, c)):
                    z = v
                    break
        if z is None and candidates and last < stop - 1:
            z = candidates[-1]
        base = e[projections[0]][2] if len(projections) == 1 else None
        if base is None and branches:
            u = operand(e, branches[0], 4, 6)
            if u is not None and u.shape == (B, 16, 4, 6):
                delta = u - sum(e[j][2] for j in projections)
                if np.max(np.abs(delta - delta.mean((0, 2, 3), keepdims=True))) < 2e-5:
                    base = u
        blocks.append(dict(p=projections, start=start, stop=stop, branches=branches, acts=acts, z=z, base=base, c=c, boxed=bool(boxes)))
    return blocks


def packs(values, c):
    if not values or sum(v.size for v in values) != 4 * B * c * 4 * 6:
        return []
    if all(feature(v, c) is not None for v in values) and len(values) == 4:
        return [np.stack([feature(v, c) for v in values])]
    a = np.concatenate([v.reshape(-1) for v in values])
    return [a.reshape(4, B, c, 4, 6),
            a.reshape(B, 4, c, 4, 6).transpose(1, 0, 2, 3, 4),
            a.reshape(B, c, 4, 4, 6).transpose(2, 0, 1, 3, 4),
            a.reshape(B, 4, 4, c//4, 4, 6).transpose(2, 0, 1, 3, 4, 5).reshape(4, B, c, 4, 6)]


def shared_operand(x, base):
    if x is None or base is None or x.shape[0] != B:
        return False
    n = x.shape[1]
    if n <= 16:
        return any(close(x, base[:, j:j+n]) for j in range(17-n))
    return n % 16 == 0 and close(x, np.tile(base, (1, n//16, 1, 1)))


def check_sum(trace, blocks):
    e = trace.events
    measured, gaps = [], []
    for label, block in zip(LABELS, blocks):
        z, c = block['z'], block['c']
        js = block['branches']
        if z is None or not js or not all(shared_operand(operand(e, j, 4, 6), block['base']) for j in js):
            gaps.append(label)
            continue
        values = [e[j][2] for j in block['acts']]
        options = packs(values, c)
        direct = bool(options)
        if not options:
            norms = [v[2] for v in e[block['p'][-1]+1:block['stop']] if v[0] == 'n']
            options = packs([np.where(v >= 0, v, 0.2*v) for v in norms], c)
        fits = []
        for a in options:
            r = a.reshape(4, -1).T
            target = z.reshape(-1)
            coeff, _, rank, singular = np.linalg.lstsq(r, target, rcond=1e-7)
            if rank == 4 and singular[-1] > singular[0] * 1e-6:
                residual = float(np.max(np.abs(r @ coeff - target)))
                gap = error(a.sum(0), z)
                fits.append((gap, residual, coeff))
        if not fits:
            gaps.append(label)
            continue
        tol = 3e-5 * (1 + np.max(np.abs(z)))
        gap, residual, coeff = min(fits, key=lambda v: v[0])
        if gap <= tol and np.max(np.abs(coeff - 1)) < 5e-4:
            measured.append((gap, coeff))
        elif direct and (block['boxed'] or len(options) == 1):
            gap, residual, coeff = min(fits, key=lambda v: v[1])
            if residual <= tol:
                weights = ','.join('%.4g' % v for v in coeff)
                return 'failed', f'{label}四支拟合系数为[{weights}]，单位权重求和最大差{gap:.3g}，拟合残差{residual:.2g}'
            if len(options) == 1:
                return 'failed', f'{label}实测四支响应之和与块输出最大差{gap:.3g}，四支线性拟合残差{residual:.3g}'
            gaps.append(label)
        else:
            gaps.append(label)
    if len(measured) != 6:
        return 'inconclusive', f'已核实{len(measured)}/6块，未分离共享瓶颈、四支响应或输出的位置为{",".join(gaps) or "未知"}'
    weights = np.concatenate([v[1] for v in measured])
    return 'passed', '6块均由共享瓶颈产生四支响应，24个拟合系数范围[%.6g,%.6g]，求和最大差%.2g' % (weights.min(), weights.max(), max(v[0] for v in measured))


def projected_match(params, x, y):
    if y is None:
        return False
    for w in params:
        if w.shape == (16, x.shape[1]):
            d = y - np.einsum('oi,bihw->bohw', w, x)
            if np.max(np.abs(d - d.mean((0, 2, 3), keepdims=True))) < 3e-5 * (1 + np.max(np.abs(y))):
                return True
    return False


def check_skips(trace, blocks, model):
    e = trace.events
    params = [snapshot(p).reshape(16, -1) for p in model.parameters() if p.requires_grad and p.ndim in (2, 4) and p.shape[0] == 16 and (p.ndim == 2 or tuple(p.shape[2:]) == (1, 1))]
    sources = [(2,), (3, 1), (4, 0)]
    tested, gaps, diffs = [], [], []
    for i, src in enumerate(sources, 3):
        name = LABELS[i]
        parts = [blocks[j]['z'] for j in src]
        if any(v is None for v in parts):
            gaps.append(name)
            continue
        want = np.concatenate(parts, axis=1)
        p = blocks[i]['p']
        if len(p) != 1:
            if projected_match(params, want, blocks[i]['base']):
                tested.append(name + '分片投影')
            elif len(parts) == 2 and projected_match(params, np.concatenate(parts[::-1], axis=1), blocks[i]['base']):
                return 'failed', f'{name}分片投影数值对应快捷特征在前，当前特征在后'
            else:
                gaps.append(name)
            continue
        actual = operand(e, p[0], 4, 6)
        if actual is None:
            gaps.append(name)
            continue
        d = error(actual, want)
        if close(actual, want):
            if len(parts) == 2 and close(parts[0], parts[1]):
                gaps.append(name)
                continue
            tested.append(name + '=' + '+'.join(LABELS[j] for j in src))
            diffs.append(d)
            continue
        if actual.shape != want.shape:
            return 'failed', f'{name}实际瓶颈输入{actual.shape[1]}通道，要求{want.shape[1]}通道'
        found = []
        for k in range(0, actual.shape[1], 32):
            piece = actual[:, k:k+32]
            matches = [LABELS[j] for j in range(i) if blocks[j]['z'] is not None and close(piece, blocks[j]['z'])]
            found.append('/'.join(matches) or '其他')
        if all(blocks[j]['boxed'] for j in src) or all(v != '其他' for v in found):
            return 'failed', f'{name}实测通道顺序[{",".join(found)}]，要求[{",".join(LABELS[j] for j in src)}]，最大差{d:.3g}'
        gaps.append(name)
    if gaps:
        return 'inconclusive', f'已核实{len(tested)}/3级，{",".join(gaps)}的来源或顺序无法独立确认'
    return 'passed', '三级瓶颈输入依次为E3、[D1,E2]、[D2,E1]，通道数32/64/64，' + ('直接比较最大差%.2g' % max(diffs) if diffs else '分片投影重构相符')


def norm_fit(raw, pre, groups, frames=1):
    n, c, h, w = raw.shape
    x, y = raw.reshape(n, c, -1), pre.reshape(n, c, -1)
    pool = x.reshape(n//frames, frames, groups, c//groups, h*w)
    def expand(v):
        return np.repeat(np.repeat(v, frames, axis=0), c//groups, axis=1)
    mu = expand(pool.mean((1, 3, 4)))
    var = expand(pool.var((1, 3, 4)))
    xm, ym = x.mean(2), y.mean(2)
    xc = x - xm[:, :, None]
    den = np.sum(xc*xc, axis=2)
    if np.min(den) < 1e-13 or np.min(y.std((0, 2))) < 1e-8:
        return float('inf'), float('inf')
    slope = np.sum(xc * (y - ym[:, :, None]), axis=2) / den
    beta = ym - slope * (xm - mu)
    sq = slope**2
    centered = sq - sq.mean(0)
    product = sq * var
    eps = max(0.0, -np.sum(centered * (product - product.mean(0))) / max(np.sum(centered**2), 1e-30))
    scale = np.sqrt(var + eps + 1e-30)
    gamma = (slope * scale).mean(0)
    pred = (x - mu[:, :, None]) * (gamma / scale)[:, :, None] + beta.mean(0)[None, :, None]
    spread = y.std((0, 2))
    relative = np.sqrt(np.mean((pred-y)**2, axis=(0, 2))) / spread
    return float(relative.max()), float((beta.std(0) / spread).max())


def spatial_pairs(trace):
    e = trace.events
    cuts = [j for j, v in enumerate(e) if v[0] in ('c', 'b')] + [len(e)]
    pairs = []
    for lo, hi in zip(cuts, cuts[1:]):
        kind, inp, raw, kernel = e[lo]
        if kind != 'c' or raw.ndim != 4 or raw.shape[1] != 8 or inp.shape[1] not in (1, 8, 16) or kernel == (1, 1):
            continue
        segment = e[lo+1:hi]
        acts = [v[1] for v in segment if v[0] == 'a']
        norms = [v for v in segment if v[0] == 'n']
        if not acts and len(norms) == 1:
            v = norms[0][2]
            activated = np.where(v >= 0, v, 0.2*v)
            if any(close(o[2], activated) for o in segment if o[0] == 'v'):
                acts = [v]
        if not acts:
            continue
        if len(acts) == 1:
            pre = acts[0]
        elif all(a.ndim == 4 and a.shape[1:] == acts[0].shape[1:] for a in acts):
            pre = np.concatenate(acts, axis=0)
        else:
            continue
        if pre.shape != raw.shape and pre.ndim == 4 and pre.shape[-1] == 8:
            pre = pre.transpose(0, 3, 1, 2)
        if pre.shape != raw.shape and pre.size == raw.size and pre.shape[-2:] == raw.shape[-2:]:
            pre = pre.reshape(raw.shape)
        if pre.shape != raw.shape and pre.ndim == 4 and pre.shape[:2] == raw.shape[:2]:
            cropped = center(raw, *pre.shape[-2:])
            if cropped is not None and any(close(v[1], cropped) for v in norms):
                raw = cropped
        if pre.shape == raw.shape and np.isfinite(raw).all() and np.isfinite(pre).all():
            pairs.append((raw, pre))
    return pairs


def check_norm(trace):
    pairs = spatial_pairs(trace)
    sizes = [(16, 24), (8, 12), (8, 12), (4, 6), (8, 12), (8, 12), (16, 24), (16, 24)]
    if len(pairs) > 8 and len(pairs) % 8 == 0:
        chunks = len(pairs)//8
        for order in ([pairs[i::8] for i in range(8)], [pairs[i*chunks:(i+1)*chunks] for i in range(8)]):
            if all(sum(len(x) for x, y in group) == B*10 and all(x.shape[2:] == sizes[i] for x, y in group) for i, group in enumerate(order)):
                pairs = [(np.concatenate([x for x, y in group]), np.concatenate([y for x, y in group])) for group in order]
                break
    good, residuals, gaps = 0, [], []
    for i, (x, y) in enumerate(pairs):
        if len(x) != B * 10:
            gaps.append(i)
            continue
        scores = {(g, t):norm_fit(x, y, g, t) for g in (1, 2, 4, 8) for t in (1, 10, 20)}
        required, bias_gap = scores[(2, 1)]
        alternatives = [(s[0], k) for k, s in scores.items() if k != (2, 1)]
        other, (g, t) = min(alternatives)
        label = ('编码' + str(i+1) if i < 4 else '解码' + str(i-3)) if len(pairs) == 8 else '空间块' + str(i+1)
        if not np.isfinite(required):
            gaps.append(i)
        elif required < 5e-5 and other > 2e-4:
            good += 1
            residuals.append(required)
        elif required > 5e-4 and other < 5e-5:
            return 'failed', f'{label}实测{g}组、统计跨{t}帧，拟合相对误差{other:.2g}，逐帧两组误差{required:.3g}'
        elif required > 1e-3 and bias_gap > 1e-3:
            return 'failed', f'{label}逐帧两组重构相对误差{required:.3g}，所需通道偏置跨帧变化{bias_gap:.3g}'
        else:
            gaps.append(i)
    if len(pairs) != 8 or good != 8 or gaps or [x.shape[2:] for x, y in pairs] != sizes:
        return 'inconclusive', f'取得{len(pairs)}组卷积与激活前数值，{good}/8块可唯一识别为逐帧两组，覆盖或分辨率证据不足'
    return 'passed', '空间编码4块及解码4块均逐帧分2组，每组4通道及全部空间位置，最大相对重构误差%.2g' % max(residuals)


def verify(subject):
    def result(key, status, detail):
        return dict(check=key, status=status, detail=detail)
    trace = Recorder()
    handles = []
    try:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(1739)
            cfg = dict(CONFIG, kernels=list(CONFIG['kernels']))
            model = subject(cfg)
            model.train(False)
            x = torch.rand((B, 10, 1, 16, 24), dtype=torch.float32, device='cpu')
            x = x * torch.linspace(0.45, 1.0, 20).reshape(B, 10, 1, 1, 1)
            for module in model.modules():
                handles.append(module.register_forward_pre_hook(trace.enter))
                handles.append(module.register_forward_hook(trace.leave))
            with torch.no_grad(), trace:
                prediction = model(x)
    except Exception:
        return [result(k, 'inconclusive', '固定配置下未能完成受控前向测量') for k in ('q1', 'q2', 'q3')]
    finally:
        for handle in handles:
            handle.remove()
    try:
        blocks = stages(trace)
    except Exception:
        blocks = []
    answers = []
    for key, measure in [('q1', lambda: check_sum(trace, blocks)), ('q2', lambda: check_skips(trace, blocks, model)), ('q3', lambda: check_norm(trace))]:
        try:
            if key != 'q3' and len(blocks) != 6:
                status, detail = 'inconclusive', '未能由实际投影及分支数据定位翻译器两侧全部6块'
            else:
                status, detail = measure()
        except Exception:
            status, detail = 'inconclusive', '该项的算子布局或数值关系无法可靠重构'
        answers.append(result(key, status, detail))
    return answers
