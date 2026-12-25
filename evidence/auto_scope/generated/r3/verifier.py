import torch
import torch.nn.functional as F


def result(key, status, detail):
    return {'check': key, 'status': status, 'detail': detail}


def gap(key, detail):
    return result(key, 'inconclusive', detail)


def grad(y, xs):
    return torch.autograd.grad(y, tuple(xs), allow_unused=True, retain_graph=True)


def score(x):
    return (x * torch.randn_like(x)).sum()


def nonzero(x):
    return x is not None and bool(torch.isfinite(x).all()) and bool(x.ne(0).any())


class Tape(torch.overrides.TorchFunctionMode):
    def __init__(self, isolate):
        super().__init__()
        self.isolate = isolate
        self.rows = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        act = func in (F.leaky_relu, torch.ops.aten.leaky_relu.default,
                       torch.ops.aten.leaky_relu_.default)
        conv = func in (F.conv2d, F.conv_transpose2d, torch.convolution, F.linear)
        if act or conv:
            x = args[0] if args else kw['input']
        if act:
            before = x.clone()
        y = func(*args, **kw)
        if not torch.is_tensor(y) or not y.requires_grad:
            return y
        if conv:
            w = args[1] if len(args) > 1 else kw['weight']
            if w.requires_grad:
                kind = 'k'
                if func is F.linear and y.shape[-1] == 16:
                    kind = 'l'
                elif w.ndim == 4 and tuple(w.shape[-2:]) == (1, 1) and y.ndim == 4 and y.shape[1] == 16:
                    kind = 'p'
                z = y.detach().requires_grad_(True) if self.isolate else y
                self.rows.append((kind, z, x, w))
                return z.clone() if self.isolate else y
        if act:
            self.rows.append(('a', y, before, y.detach().clone()))
        elif y.ndim >= 2 and y.numel() >= 128:
            self.rows.append(('v', y, None, None))
        return y


def spatial(rows, weights, live):
    key = 'q3'
    stages = [i for i in weights if i in live and rows[i][1].ndim == 4
              and rows[i][1].shape[1] == 8 and rows[i][1].shape[0] <= 20]
    measured = 0
    frames = 0
    grids = []
    failures = []
    for i in stages:
        try:
            raw = rows[i][1]
            n, c, h, w = raw.shape
            end = next((j for j in weights if j > i), len(rows))
            acts = [j for j in range(i + 1, end) if rows[j][0] == 'a' and j in live]
            if len(acts) != 1:
                continue
            a = rows[acts[0]][2]
            if a.numel() % (n * c):
                continue
            if a.ndim == 4 and a.shape[1] != c and a.shape[-1] == c:
                a = a.movedim(-1, 1)
            area = a.numel() // (n * c)
            if area > h * w:
                continue
            a = a.reshape(n, c, area)
            seen = set()
            complete = True
            for ch in range(c):
                f = ch * (n - 1) // (c - 1)
                pos = (13 * ch + 3) % area
                d = grad(a[f, ch, pos], [raw])[0]
                if not nonzero(d):
                    complete = False
                    continue
                support = d.ne(0)
                pairs = support.any(dim=(-2, -1)).nonzero()
                nf = int(pairs[:, 0].unique().numel())
                channels = tuple(sorted(set(pairs[:, 1].tolist())))
                pixels = int(support.any(dim=(0, 1)).sum())
                expected = tuple(range(4 * (ch // 4), 4 * (ch // 4 + 1)))
                if nf != 1 or channels != expected or int(pairs[0, 0]) != f:
                    failures.append('空间层%d通道%d依赖%d帧、通道%s' %
                                    (stages.index(i) + 1, ch, nf, str(channels)))
                    break
                if pixels != area or int(support.sum()) != 4 * area:
                    d2 = grad(a[f, ch, (pos + area // 2 + 1) % area], [raw])[0]
                    if not nonzero(d2):
                        complete = False
                        continue
                    support = support | d2.ne(0)
                    if int(support.sum()) != 4 * area:
                        if area == h * w:
                            failures.append('空间层%d每组实测依赖%d个位置，预期%d' %
                                            (stages.index(i) + 1, int(support.sum()), 4 * area))
                        complete = False
                        break
                if float(d.sum().abs()) > 2e-4 * float(d.abs().sum()):
                    complete = False
                seen.add(ch // 4)
            if complete and len(seen) == 2:
                measured += 1
                frames += n
                grids.append('%dx%d' % (h, w))
        except (RuntimeError, ValueError, IndexError, TypeError):
            continue
    if failures:
        return result(key, 'failed', failures[0])
    if measured != len(stages) or frames != 160:
        return gap(key, '可确认%d个空间卷积片段、%d帧次的统计依赖，未覆盖两侧各4层' % (measured, frames))
    return result(key, 'passed', '空间两侧共%d个片段、160帧次，激活前每帧独立分为0–3和4–7通道，覆盖各组全部空间位置，网格%s' %
                  (measured, ','.join(dict.fromkeys(grids))))


def canonical(x, b, c, h, w):
    if x.numel() != b * c * h * w:
        return None
    if x.ndim == 4 and tuple(x.shape) == (b, h, w, c):
        return x.permute(0, 3, 1, 2)
    if x.ndim == 5 and tuple(x.shape) == (b, 10, h, w, 8):
        return x.permute(0, 1, 4, 2, 3).reshape(b, c, h, w)
    if x.ndim == 3 and tuple(x.shape) == (b, h * w, c):
        return x.transpose(1, 2).reshape(b, c, h, w)
    return x.reshape(b, c, h, w)


def translator(rows, weights, live):
    q1 = gap('q1', '未定位完整的译码输入及对应编码输出')
    q2 = gap('q2', '未定位六个可独立测量的分支汇合点')
    p = [i for i in weights if rows[i][0] in ('p', 'l')]
    if len(p) != 6:
        return gap('q1', '可辨识的瓶颈投影为%d处，无法确定三级对应关系' % len(p)), q2
    tail = next((i for i in weights if i > p[-1] and rows[i][1].ndim == 4
                 and rows[i][1].shape[1] == 8), None)
    if tail is None:
        return q1, q2
    b = 2
    first = rows[p[0]][1]
    if first.ndim == 4 and rows[p[0]][0] == 'p':
        h, w = first.shape[-2:]
    else:
        j = next(i for i in weights if p[0] < i < p[1] and rows[i][1].ndim == 4)
        h, w = rows[j][1].shape[-2:]
    raw = [rows[i][1] for i in weights]
    bounds = p + [tail]
    blocks = {}
    errors = []
    checked = []
    coeffs = []
    for s in range(6):
        left, right = bounds[s:s + 2]
        c = 80 if s == 5 else 32
        size = b * c * h * w
        try:
            if left not in live or right not in live:
                continue
            consumer = rows[right][2]
            candidates = [j for j in range(left + 1, right)
                          if rows[j][0] in ('a', 'v') and rows[j][1].numel() == size]
            if not candidates:
                continue
            connected = grad(score(consumer), [rows[j][1] for j in candidates])
            endpoint = None
            for j, g in reversed(list(zip(candidates, connected))):
                if not nonzero(g):
                    continue
                z = rows[j][1]
                deps = {i for i, d in zip(weights, grad(score(z), raw)) if nonzero(d)}
                if deps and all(left < i < right for i in deps):
                    endpoint = j
                    break
            if endpoint is None:
                continue
            out = rows[endpoint][1]
            value = canonical(out, b, c, h, w)
            if value is None or not bool(torch.isfinite(value).all()):
                continue
            blocks[s] = value
            acts = [j for j in range(left + 1, endpoint + 1) if rows[j][0] == 'a']
            if not acts or sum(rows[j][3].numel() for j in acts) != 4 * size:
                continue
            sources = [i for i in weights if left < i < right]
            if not sources:
                continue
            responses = [rows[j][1] for j in acts]
            snapshots = [rows[j][3] for j in acts]
            if any(not torch.equal(t.detach(), v) for t, v in zip(responses, snapshots)):
                continue
            response_score = sum(score(t) for t in responses)
            used = grad(response_score, [rows[i][1] for i in sources])
            if not any(nonzero(g) for g in used):
                continue
            derivs = grad(out.sum(), responses)
            if any(g is None or not bool(torch.isfinite(g).all()) for g in derivs):
                continue
            lo = min(float(g.min()) for g in derivs)
            hi = max(float(g.max()) for g in derivs)
            packed = torch.cat([v.reshape(-1) for v in snapshots])
            target = value.detach().reshape(-1)
            layouts = {1, b, b * 4, b * c, b * c * h, size}
            if len(acts) == 4 and all(t.numel() == size for t in snapshots):
                layouts.add(1)
            err = min(float((packed.reshape(k, 4, -1).sum(1).reshape(-1) - target).abs().max())
                      for k in layouts if size % k == 0)
            tol = 3e-5 * (1 + float(target.abs().max()))
            if max(abs(lo - 1), abs(hi - 1)) > 3e-5:
                errors.append('第%d块分支响应的输出和导数范围[%.5g,%.5g]，单位求和误差%.3g' % (s + 1, lo, hi, err))
            elif err > tol:
                total_err = abs(float(packed.double().sum() - target.double().sum()))
                if total_err > tol * size or (len(acts) == 4 and all(tuple(t.shape) == (b, c, h, w) for t in snapshots)):
                    errors.append('第%d块直接求和最大误差%.4g，输出总和差%.4g' % (s + 1, err, total_err))
            else:
                checked.append(err)
                coeffs.extend([lo, hi])
        except (RuntimeError, ValueError, IndexError, TypeError):
            continue
    if errors:
        q2 = result('q2', 'failed', errors[0])
    elif len(checked) == 6:
        q2 = result('q2', 'passed', '6块各4路激活响应，导数范围[%.5g,%.5g]，逐元素求和最大误差%.3g' %
                    (min(coeffs), max(coeffs), max(checked)))
    else:
        q2 = gap('q2', '完成%d/6块响应求和及导数测量，其余块的分支边界或布局未确定' % len(checked))
    try:
        names = ['E1', 'E2', 'E3', 'D1', 'D2']
        mismatches = []
        matched = []
        maxerr = 0.0
        for d, expected in enumerate(((2,), (3, 1), (4, 0))):
            index = p[3 + d]
            if index not in live or any(i not in blocks for i in expected):
                continue
            x = rows[index][2]
            if rows[index][0] == 'l':
                if x.numel() != b * h * w * x.shape[-1]:
                    continue
                x = x.reshape(b, h, w, -1).permute(0, 3, 1, 2)
            if x.ndim != 4 or x.shape[0] != b:
                continue
            if tuple(x.shape[-2:]) != (h, w):
                continue
            ref = torch.cat([blocks[i] for i in expected], dim=1)
            if x.shape != ref.shape:
                mismatches.append('D%d投影实收%d通道，预期%d通道' % (d + 1, x.shape[1], ref.shape[1]))
                continue
            if not bool(torch.isfinite(x).all()):
                continue
            err = float((x.detach() - ref.detach()).abs().max())
            maxerr = max(maxerr, err)
            labels = []
            for piece in x.split(32, dim=1):
                matches = [names[i] for i in range(3 + d) if i in blocks and
                           torch.allclose(piece, blocks[i], atol=2e-5, rtol=2e-5)]
                labels.append(matches[0] if len(matches) == 1 else '?')
            if not torch.allclose(x, ref, atol=2e-5, rtol=2e-5):
                mismatches.append('D%d实收%s，预期%s，最大误差%.4g' %
                                  (d + 1, '|'.join(labels), '|'.join(names[i] for i in expected), err))
                continue
            ds = grad(score(x - ref), raw)
            if any(g is not None and float(g.abs().max()) > 2e-5 for g in ds):
                continue
            matched.append('D%d←%s' % (d + 1, '|'.join(names[i] for i in expected)))
        if mismatches:
            q1 = result('q1', 'failed', mismatches[0])
        elif len(matched) == 3:
            q1 = result('q1', 'passed', '、'.join(matched) + '，投影输入为32/64/64通道，%dx%d网格最大误差%.3g' % (h, w, maxerr))
        else:
            q1 = gap('q1', '已确认%d/3级输入的数值和直接依赖，其他级无法唯一定位' % len(matched))
    except (RuntimeError, ValueError, IndexError, TypeError):
        q1 = gap('q1', '已定位%d个块输出，无法完整核对三级投影输入' % len(blocks))
    return q1, q2


def verify(subject):
    config = {'C': 1, 'C_s': 8, 'C_t': 32, 'H': 16, 'N_s': 4, 'N_t': 3,
              'T': 10, 'W': 24, 'groups': 4, 'kernels': [3, 5, 7, 11]}
    keys = ('q1', 'q2', 'q3')
    answers = [gap(k, '未取得可验证的前向数据流') for k in keys]
    try:
        with torch.enable_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(1731)
            model = subject(dict(config))
            model.train(False)
            x = torch.rand(2, 10, 1, 16, 24, dtype=torch.float32, requires_grad=True)
            natural = Tape(False)
            with natural:
                y = model(x)
            if not torch.is_tensor(y) or y.shape != x.shape or not y.requires_grad or not bool(torch.isfinite(y).all()):
                return [gap(k, '预测结果无法用于有限值、可微的前向测量') for k in keys]
            r = natural.rows
            weights = [i for i, row in enumerate(r) if row[0] in ('k', 'p', 'l')]
            observed = [i for i, row in enumerate(r) if row[0] != 'v']
            if not weights:
                return [gap(k, '未捕获可训练的卷积或投影运算') for k in keys]
            gs = grad(score(y), [r[i][1] for i in observed] + [r[i][3] for i in weights])
            live = {i for i, g in zip(observed, gs) if nonzero(g)}
            for i, g in zip(weights, gs[len(observed):]):
                if not nonzero(g):
                    live.discard(i)
            local = Tape(True)
            with local:
                replay = model(x)
            rows = local.rows
            if len(rows) != len(r) or any(a[0] != b[0] or a[1].shape != b[1].shape for a, b in zip(r, rows)) or not torch.allclose(y, replay, atol=2e-5, rtol=2e-5):
                return [gap(k, '隔离局部梯度后的运算轨迹或前向数值未能复现') for k in keys]
            try:
                answers[2] = spatial(rows, weights, live)
            except (RuntimeError, ValueError, IndexError, TypeError):
                answers[2] = gap('q3', '无法重建空间归一化的局部统计依赖')
            try:
                answers[0], answers[1] = translator(rows, weights, live)
            except (RuntimeError, ValueError, IndexError, TypeError, StopIteration):
                answers[0] = gap('q1', '译码投影与编码输出的直接依赖无法分离')
                answers[1] = gap('q2', '分支响应与后续消费者之间的数值边界无法分离')
    except Exception:
        return answers
    return answers
