import torch
import torch.nn.functional as F


def argument(args, kw, i, name):
    return args[i] if len(args) > i else kw.get(name)


def error(x, y):
    if x is None or y is None or x.shape != y.shape:
        return float('inf')
    return float((x.detach() - y.detach()).abs().max())


def close(x, y):
    return error(x, y) < 5e-5


def crop(x, h, w):
    a, b = x.shape[-2] - h, x.shape[-1] - w
    if a < 0 or b < 0:
        raise ValueError()
    return x[..., a // 2:a // 2 + h, b // 2:b // 2 + w]


class Measure(torch.overrides.TorchFunctionMode):
    def __init__(self):
        self.ops, self.norms, self.values, self.ends = [], [], [], []

    def boundary(self, module, args, out):
        if not args or not torch.is_tensor(args[0]) or not torch.is_tensor(out):
            return
        x = args[0]
        if x.ndim == out.ndim == 4 and x.shape[0] == out.shape[0] == 2:
            self.ends.append((len(self.ops), x.detach().clone(), out.detach().clone()))

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        out = func(*args, **kw)
        if not torch.is_tensor(out):
            return out
        if func in (F.conv2d, F.conv_transpose2d) and out.ndim == 4:
            x = argument(args, kw, 0, 'input')
            w = argument(args, kw, 1, 'weight')
            # 保留数值，在卷积输出处截断上游梯度，便于测量局部依赖。
            z = out.detach().requires_grad_(True)
            self.ops.append((x.clone(), z, tuple(w.shape[-2:]), bool(w.requires_grad)))
            out = z.clone()
        elif func == F.linear and out.ndim >= 2 and out.shape[-1] == 16 and out.numel() == 2 * 4 * 6 * 16:
            x = argument(args, kw, 0, 'input')
            w = argument(args, kw, 1, 'weight')
            u = x.reshape(2, 4, 6, -1).movedim(-1, 1)
            z = out.detach().reshape(2, 4, 6, 16).movedim(-1, 1).requires_grad_(True)
            self.ops.append((u.clone(), z, (1, 1), bool(w.requires_grad)))
            out = z.clone().movedim(1, -1).reshape_as(out)
        elif func in (F.group_norm, torch.group_norm, F.layer_norm, torch.layer_norm):
            x = argument(args, kw, 0, 'input')
            if func in (F.group_norm, torch.group_norm):
                g = argument(args, kw, 1, 'num_groups')
                width = x.numel() // (x.shape[0] * g)
            else:
                shape = argument(args, kw, 1, 'normalized_shape')
                width = 1
                for d in shape:
                    width *= d
            self.norms.append((len(self.ops), x.detach().reshape(-1, width).clone(), out.detach().reshape(-1, width).clone()))
        if out.requires_grad and out.ndim >= 2 and out.numel() in (2 * 32 * 4 * 6, 2 * 80 * 4 * 6):
            self.values.append((len(self.ops), out.clone()))
        return out


def normalized(t, lo, hi, x, groups):
    # 按实际统计域逐行找回归一化结果，包括分拆或合批执行及其仿射参数。
    x = x.detach()
    rows = x.reshape(x.shape[0] * groups, -1)
    pairs = [(a, b) for p, a, b in t.norms if lo < p <= hi and a.shape[1] == rows.shape[1]]
    for a, b in pairs:
        if torch.equal(a, rows):
            return b.reshape_as(x), True
    if pairs:
        a = torch.cat([v[0] for v in pairs])
        b = torch.cat([v[1] for v in pairs])
        key = (rows[:, None, :4] == a[None, :, :4]).all(-1)
        idx = key.int().argmax(1)
        if torch.equal(a[idx], rows):
            return b[idx].reshape_as(x), True
    # 未暴露归一化调用时，仅把数值重建作为待检验的假设。
    return F.group_norm(x, groups), False


def dependencies(t, v):
    if not v.requires_grad:
        return set()
    probe = torch.randn(v.shape, generator=torch.Generator().manual_seed(73))
    grads = torch.autograd.grad(v, [r[1] for r in t.ops], probe, allow_unused=True, retain_graph=True)
    return {i for i, d in enumerate(grads) if d is not None and bool(d.abs().max() > 0)}


def block_output(t, lo, hi, channels):
    x, z = t.ops[lo][:2]
    h, w = z.shape[-2:]
    for p, a, b in reversed(t.ends):
        if p == hi and close(a, x) and b.shape[-2:] == (h, w) and b.shape[1] in (channels, 4 * channels):
            return b
    for p, v in reversed(t.values):
        if p != hi or v.numel() != 2 * channels * h * w:
            continue
        owners = dependencies(t, v)
        if owners and all(lo < i < hi for i in owners):
            if v.shape[-1] == channels:
                return v.detach().reshape(2, h, w, channels).movedim(-1, 1)
            return v.detach().reshape(2, channels, h, w)
    return None


def branch_layouts(t, lo, hi, c):
    h, w = t.ops[lo][1].shape[-2:]
    raw = [crop(z.detach(), h, w) for x, z, k, trainable in t.ops[lo + 1:hi] if k != (1, 1)]
    if not raw or sum(v.numel() for v in raw) != 2 * 4 * c * h * w:
        return []
    layouts = []
    if all(v.shape[0] == 2 for v in raw):
        joined = torch.cat(raw, 1)
        layouts.append(joined.reshape(2, 4, c, h, w))
        layouts.append(joined.reshape(2, 4, 4, c // 4, h, w).transpose(1, 2).reshape(2, 4, c, h, w))
    if len(raw) == 1:
        layouts.append(raw[0].reshape(4, 2, c, h, w).transpose(0, 1))
        layouts.append(raw[0].reshape(2, 4, c, h, w))
    return layouts


def combination(t, lo, hi, c, actual):
    if actual is None:
        return None, '未定位独立块输出'
    layouts = branch_layouts(t, lo, hi, c)
    if not layouts:
        return None, '未分离四支卷积响应'
    best, observed, alternative = float('inf'), False, ''
    def act(v):
        return F.leaky_relu(v, negative_slope=0.2)
    def norm(v, g=4):
        return normalized(t, lo, hi, v, g)
    for packed in layouts:
        raw = list(packed.unbind(1))
        if any(float(v.std()) < 1e-7 for v in raw):
            continue
        pairs = [norm(v) for v in raw]
        ns = [p[0] for p in pairs]
        activated = [act(v) for v in ns]
        expected = torch.stack(activated).sum(0)
        delta = error(actual, expected)
        best = min(best, delta)
        if delta < 5e-5:
            return True, delta
        observed |= all(p[1] for p in pairs)
        total = torch.stack(raw).sum(0)
        normsum = torch.stack(ns).sum(0)
        tests = [('逐支处理后取均值', expected / 4), ('先求和再归一化激活', act(norm(total)[0])), ('先求和再激活', act(total)), ('逐支归一化后合并激活', act(normsum)), ('仅归一化后相加', normsum), ('直接相加', total), ('逐支激活后相加', act(packed).sum(1)), ('逐支先激活再归一化', torch.stack([norm(act(v))[0] for v in raw]).sum(0)), ('沿通道拼接', torch.cat(activated, 1))]
        for label, value in tests:
            if close(actual, value):
                alternative = label
        for g in (1, 2, 8, c):
            other = [norm(v, g) for v in raw]
            if all(p[1] for p in other) and close(actual, torch.stack([act(p[0]) for p in other]).sum(0)):
                alternative = '逐支归一化实测为%d组' % g
    if alternative:
        return False, alternative
    if observed:
        if best == float('inf'):
            return False, '四支归一化可追踪，合并后通道数为%d' % actual.shape[1]
        return False, '实测逐支归一化后重建求和，最大偏差%.3g' % best
    return None, '未还原全部归一化及合并路径'


def assembly(t, starts, states, stage):
    ids = [(2,), (3, 1), (4, 0)][stage]
    names = ['E1', 'E2', 'E3', 'D1', 'D2', 'D3']
    if any(states[i] is None for i in ids):
        return None, '缺少对应块输出'
    target = torch.cat([states[i] for i in ids], 1)
    x = t.ops[starts[stage + 3]][0].detach()
    x = crop(x, *target.shape[-2:])
    delta = error(x, target)
    if delta < 5e-5 and float(target.std()) > 1e-7:
        if len(ids) == 2 and close(states[ids[0]], states[ids[1]]):
            return None, '两路数值相同，无法区分次序'
        return True, delta
    pieces = []
    if x.shape[1] % 32 == 0:
        for v in x.split(32, 1):
            hits = [names[i] for i, s in enumerate(states[:stage + 3]) if close(v, s)]
            pieces.append('/'.join(hits) if hits else '?')
    if len(ids) == 2 and states[ids[0]].shape == states[ids[1]].shape and close(x, states[ids[0]] + states[ids[1]]):
        return False, '实测两路相加，输入%d通道' % x.shape[1]
    if pieces and '?' not in pieces:
        return False, '消费输入为' + '|'.join(pieces)
    if x.shape != target.shape:
        return False, '消费输入%d通道，目标%d通道' % (x.shape[1], target.shape[1])
    if torch.isfinite(x).all() and delta >= 5e-5:
        return False, '消费输入与指定配对及次序最大偏差%.3g' % delta
    return None, '输入数值退化或不可比较'


def spatial_group(t, i, j):
    raw = t.ops[i][1]
    x = t.ops[j][0]
    if x.shape[0] == 2 and x.shape[1] == 80:
        x = x.reshape(20, 8, *x.shape[-2:])
    if x.shape[0] != 20 or x.shape[1] % 8:
        return None, '无法对应逐帧消费输入'
    h, w = raw.shape[-2:]
    if x.shape[-2] < h or x.shape[-1] < w:
        return None, '卷积后另有裁剪，统计边界未定位'
    consumers = list(crop(x, h, w).split(8, 1))
    if float(raw.detach().std()) < 1e-7:
        return None, '卷积响应退化'
    for g in (2, 4, 1, 8):
        u, seen = normalized(t, i, j, raw, g)
        y = F.leaky_relu(u, negative_slope=0.2)
        if float(y.std()) > 1e-7 and any(close(y, v) for v in consumers):
            if g == 2:
                return True, 4 * h * w
            return False, '逐帧%d组，每组%d通道×%d位置' % (g, 8 // g, h * w)
    # 对手写归一化或不同仿射表达，直接测量消费值对卷积响应的依赖域。
    for c in range(8):
        f = (3 * c + 1) % 20
        d = None
        for v in consumers:
            plane = v[f, c].reshape(-1)
            if not plane.requires_grad:
                continue
            scalar = plane[plane.detach().abs().argmax()]
            grad = torch.autograd.grad(scalar, raw, allow_unused=True, retain_graph=True)[0]
            if grad is not None and float(grad.abs().max()) > 0:
                d = grad.detach()
                break
        if d is None or not bool(torch.isfinite(d).all()):
            return None, '通道%d缺少有效局部梯度' % c
        mask = d.ne(0).reshape(20, 2, -1).sum(-1)
        inside = int(mask[f, c // 4])
        outside = int(mask.sum()) - inside
        if outside or inside < 4 * h * w - 1:
            return False, '通道%d依赖组内%d/%d、组外%d个元素' % (c, inside, 4 * h * w, outside)
        if abs(float(d.sum())) > 2e-4 * float(d.abs().sum()) + 1e-8:
            return None, '依赖域吻合，未验证组内平移不变性'
    return True, 4 * h * w


def guarded(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None, '局部测量无法完成'


def report(key, labels, rows, success):
    for flag, status in ((False, 'failed'), (None, 'inconclusive')):
        notes = [name + ' ' + str(value) for name, (ok, value) in zip(labels, rows) if ok is flag]
        if notes:
            return {'check': key, 'status': status, 'detail': '；'.join(notes[:3])}
    return {'check': key, 'status': 'passed', 'detail': success([value for ok, value in rows])}


def gap(key, message):
    return {'check': key, 'status': 'inconclusive', 'detail': message}


def verify(subject):
    cfg = dict(C=1, C_s=8, C_t=32, H=16, W=24, N_s=4, N_t=3, T=10, groups=4, kernels=[3, 5, 7, 11])
    with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
        torch.manual_seed(1741)
        t = Measure()
        handles = []
        try:
            model = subject(cfg)
            model.train(False)
            for m in model.modules():
                handles.append(m.register_forward_hook(t.boundary))
            x = torch.randn(2, 10, 1, 16, 24, generator=torch.Generator().manual_seed(91))
            with t:
                prediction = model(x)
        except Exception:
            return [gap(k, '固定配置的前向测量未完成') for k in ('q1', 'q2', 'q3')]
        finally:
            for handle in handles:
                handle.remove()
        starts = [i for i, (x, z, k, trainable) in enumerate(t.ops) if k == (1, 1) and z.shape[0] == 2 and z.shape[1] == 16 and trainable]
        spatial = [i for i, (x, z, k, trainable) in enumerate(t.ops) if z.shape[:2] == (20, 8) and trainable]
        names = ['E1', 'E2', 'E3', 'D1', 'D2', 'D3']
        q1 = gap('q1', '定位到%d个翻译器瓶颈，无法覆盖六块' % len(starts))
        q2 = gap('q2', '无法独立定位三级翻译器解码输入')
        if len(starts) == 6:
            end = next((i for i in range(starts[-1] + 1, len(t.ops)) if t.ops[i][0].shape[0] == 20), len(t.ops))
            stops = starts[1:] + [end]
            states, rows = [], []
            for s, (lo, hi) in enumerate(zip(starts, stops)):
                c = 80 if s == 5 else 32
                try:
                    state = block_output(t, lo, hi, c)
                except Exception:
                    state = None
                states.append(state)
                rows.append(guarded(combination, t, lo, hi, c, state))
            if rows[-1][0] is True:
                try:
                    y = states[-1]
                    consumer = crop(t.ops[end][0], *y.shape[-2:]).reshape_as(y)
                    if not close(y, consumer):
                        rows[-1] = (None, '末块输出与空间解码输入的布局未对应')
                except Exception:
                    rows[-1] = (None, '未追踪到空间解码消费端')
            q1 = report('q1', names, rows, lambda a: '6块各4支，逐支4组归一化、斜率0.2激活后相加，最大偏差%.3g' % max(a))
            q2 = report('q2', names[3:], [guarded(assembly, t, starts, states, s) for s in range(3)], lambda a: '三级消费输入依次为E3、D1|E2、D2|E1，通道顺序逐值核对，最大偏差%.3g' % max(a))
        q3 = gap('q3', '定位到%d个逐帧空间卷积输出，无法覆盖八块' % len(spatial))
        if len(spatial) == 8:
            rows = [guarded(spatial_group, t, i, i + 1) for i in spatial]
            q3 = report('q3', ['空编1', '空编2', '空编3', '空编4', '空解1', '空解2', '空解3', '空解4'], rows, lambda a: '8块逐帧分2组，通道0–3、4–7各共享全部空间位置，逐块每组元素数%s，配置卷积分组4' % str(a))
        return [q1, q2, q3]
