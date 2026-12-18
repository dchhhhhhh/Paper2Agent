import numpy as np
import torch


def _reference(s, t, y, tau):
    b, c = s.shape
    keep = np.arange(c) != y[:, None]

    def logprob(a):
        return a - np.logaddexp.reduce(a, axis=1, keepdims=True)

    def split(z):
        u = z.astype(np.float64) / tau
        r = u[keep].reshape(b, c - 1)
        binary = np.column_stack((u[~keep], np.logaddexp.reduce(r, axis=1)))
        return logprob(binary), logprob(r), logprob(u)

    bs, qs, ps = split(s)
    bt, qt, pt = split(t)

    def kl(a, v):
        return tau ** 2 * np.sum(np.exp(a) * (a - v)) / b

    # Differentiate the binary log-odds and the conditional softmax separately.
    d = tau / b * (np.exp(bs[:, 0]) - np.exp(bt[:, 0]))
    dt, dn = np.zeros((2, b, c), dtype=np.float64)
    dt[~keep] = d
    dt[keep] = (-d[:, None] * np.exp(qs)).ravel()
    dn[keep] = (tau / b * (np.exp(qs) - np.exp(qt))).ravel()
    ref = dict(T=kl(bt, bs), N=kl(qt, qs), dT=dt, dN=dn)
    full_grad = tau / b * (np.exp(ps) - np.exp(pt))
    return ref, np.exp(bt[:, 1]), kl(pt, ps), full_grad


def verify(subject):
    trials = {}

    def note(name, state, detail, score=0.0):
        trials.setdefault(name, []).append((state, score, detail))

    def compare(name, tag, actual, expected, atol=3e-6):
        if actual is None or expected is None:
            note(name, 1, f'{tag} 缺少可比较的观测量')
            return False
        a, r = np.asarray(actual), np.asarray(expected)
        if a.shape != r.shape:
            note(name, 2, f'{tag} 形状 {a.shape}，应为 {r.shape}')
            return False
        a, r = a.ravel(), r.ravel()
        if not np.isfinite(a).all():
            note(name, 2, f'{tag} 非有限元素 {np.count_nonzero(~np.isfinite(a))}/{a.size}', float('inf'))
            return False
        if not np.isfinite(r).all():
            note(name, 1, f'{tag} 参考量非有限')
            return False
        err = np.abs(a - r)
        tol = atol + 2e-5 * np.abs(r)
        i = int(np.argmax(err / tol))
        ratio = float(err[i] / tol[i])
        msg = f'{tag} [{i}] 实测 {a[i]:.8g}，参考 {r[i]:.8g}，误差 {err[i]:.2g}，限 {tol[i]:.2g}'
        note(name, 2 if ratio > 1 else 0, msg, ratio)
        return True

    def run(tag, s, t, y, tau=1.0, dtype=np.float64, prefix=''):
        s, t = np.asarray(s, dtype=dtype), np.asarray(t, dtype=dtype)
        y = np.asarray(y, dtype=np.int64)
        ref, weight, full, full_grad = _reference(s, t, y, tau)
        tag = f'{tag} {s.shape[0]}x{s.shape[1]} τ={tau:g}'
        eps = 2e-6 if dtype == np.float32 else 5e-7
        x = torch.tensor(s, device='cpu', requires_grad=True)
        observed = {}
        try:
            out = subject(x, torch.tensor(t, device='cpu'), torch.tensor(y, device='cpu'), float(tau))
        except Exception as e:
            note('interface', 2, f'{tag} 有效输入调用失败，{str(e)[:90]}')
            return observed
        if not isinstance(out, tuple) or len(out) != 2:
            n = len(out) if isinstance(out, (tuple, list)) else '未知'
            note('interface', 2, f'{tag} 应返回二元组，tuple={isinstance(out, tuple)}，长度={n}')
            return observed

        def measure(k, loss, value_ref, grad_ref):
            label = {'T': 'TCKD', 'N': 'NCKD', 'K': 'KD_chain'}[k]
            key = prefix + label
            try:
                value = loss.detach().item()
                if compare(key, tag, value, value_ref, eps * max(1, tau ** 2)):
                    observed[k] = value
                key = prefix + 'grad_' + label
                g = torch.autograd.grad(loss, x, retain_graph=True, allow_unused=True)[0] if loss.requires_grad else None
                if g is None:
                    peak = float(np.max(np.abs(grad_ref)))
                    note(key, 2 if peak > eps * max(1, tau) else 1, f'{tag} 无学生梯度连接，参考最大梯度 {peak:.5g}')
                    return
                g = g.detach().cpu().to_dense().double().numpy().copy()
                if compare(key, tag, g, grad_ref, eps * max(1, tau)):
                    observed['d' + k] = g
                    if k == 'N':
                        compare(prefix + 'N_target_zero', tag, g[np.arange(y.size), y], np.zeros(y.size), eps * max(1, tau))
            except Exception as e:
                note(key, 1, f'{tag} 无法取得观测，{str(e)[:90]}')

        for k, loss in zip(('T', 'N'), out):
            if not torch.is_tensor(loss) or loss.ndim != 0 or not loss.is_floating_point():
                desc = f'{tuple(loss.shape)} {loss.dtype}' if torch.is_tensor(loss) else '非张量'
                note('interface', 2, f'{tag} {k} 应为浮点标量，得到 {desc}')
                continue
            note('interface', 0, f'{tag} {k} 为零维 {loss.dtype} 张量')
            measure(k, loss, ref[k], ref['d' + k])
        # The confidence factor belongs only in this reconstruction of classical KD.
        if y.size == 1 and 'T' in observed and 'N' in observed:
            try:
                measure('K', out[0] + float(weight[0]) * out[1], full, full_grad)
            except Exception as e:
                note(prefix + 'KD_chain', 1, f'{tag} 无法重构，{str(e)[:80]}')
        return observed

    def relate(name, new, old, fields, scale=1.0, copies=1):
        for k in fields.split():
            r = old.get(k)
            if r is not None:
                r = np.tile(r, (copies, 1)) * scale / copies if k.startswith('d') else r * scale ** 2
            compare(name, k, new.get(k), r)

    def exercise():
        s, t = np.log([[2., 1., 3.]]), np.log([[4., 3., 1.]])
        base = run('base', s, t, [0])
        run('relabel', s, t, [1])
        run('equal', t, t, [2], 2.3)
        z = np.log([[2., 2., 2.]])
        pooled = run('redistribute', z, t, [0])
        relate('T_mass', pooled, base, 'T')
        expected = base['dT'] * np.exp(z - s) if 'dT' in base else None
        compare('T_mass', 'dT 非目标质量重分配', pooled.get('dT'), expected)
        high_t = run('teacher_conf', s, np.log([[36., 3., 1.]]), [0])
        high_s = run('student_conf', np.log([[4., 1., 3.]]), t, [0])
        relate('teacher_decouple', high_t, base, 'N dN')
        relate('student_exclude', high_s, base, 'N dN')
        scaled = run('scaled', 4 * s, 4 * t, [0], 4.)
        relate('temperature', scaled, base, 'T N dT dN', scale=4.)
        a = np.log([[3., 1., 1., 1.], [6., 1., 1., 8.]])
        b = np.log([[9., 1., 1., 1.], [2., 1., 1., 4.]])
        rows = [run(f'row{i}', a[i:i+1], b[i:i+1], [y]) for i, y in enumerate([0, 3])]
        batch = run('mixed', a, b, [0, 3])
        for k in ('T', 'N', 'dT', 'dN'):
            u, v = (row.get(k) for row in rows)
            r = None if u is None or v is None else (np.vstack((u, v)) if k.startswith('d') else u + v) / 2
            compare('row_mean', k, batch.get(k), r)
        dup = run('repeat', np.tile(a, (2, 1)), np.tile(b, (2, 1)), [0, 3] * 2)
        relate('batch_repeat', dup, batch, 'T N dT dN', copies=2)
        j = np.arange(15).reshape(3, 5)
        a, b = 1.7 * np.sin(j * .83), 2.1 * np.cos(j * .49)
        mixed = run('fractional', a, b, [2, 4, 2], .73)
        shifted = run('shift', a + np.array([[8.], [-7.], [4.]]), b + np.array([[-3.], [9.], [2.]]), [2, 4, 2], .73)
        relate('row_shift', shifted, mixed, 'T N dT dN')
        j = np.arange(300).reshape(3, 100)
        a, b = 3 * np.sin(.41 * j), 4 * np.cos(.67 * j)
        a[0, 73], b[1, 0] = 12., 15.
        run('float32', a, b, [73, 0, 99], 4., np.float32)
        for who in ('student', 'teacher'):
            a, b = s.copy(), t.copy()
            (a if who == 'student' else b)[0, 0] = 1000.
            edge = run(who, a, b, [0], prefix='edge_')
            relate('edge_exclusion', edge, base, 'N dN')

    threads = torch.get_num_threads()
    try:
        if threads > 1:
            torch.set_num_threads(1)
        with torch.inference_mode(False), torch.enable_grad(), np.errstate(under='ignore'):
            exercise()
    except Exception as e:
        note('observation', 1, f'已收集 {len(trials)} 组，后续观测中断，{str(e)[:90]}')
    finally:
        if threads > 1:
            torch.set_num_threads(threads)
    result = []
    for name, entries in trials.items():
        state, _, detail = max(entries, key=lambda v: v[:2])
        result.append(dict(check=name, status=('passed', 'inconclusive', 'failed')[state], detail=f'n={len(entries)}，{detail}'))
    return result
