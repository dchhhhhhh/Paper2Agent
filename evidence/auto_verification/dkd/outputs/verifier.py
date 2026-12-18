import math
import torch


def _lse(z):
    m = max(z)
    return m + math.log(math.fsum(math.exp(x - m) for x in z))


def _kl(t, s):
    a, b = _lse(t), _lse(s)
    return math.fsum(math.exp(x - a) * ((x - a) - (y - b))
                     for x, y in zip(t, s))


def _split(row, label, tau):
    rest = [x / tau for x in row]
    target = rest.pop(label)
    return (target, _lse(rest)), rest


def _oracle(student, teacher, labels, tau):
    losses = []
    for s, t, k in zip(student.tolist(), teacher.tolist(), labels.tolist()):
        bs, qs = _split(s, k, tau)
        bt, qt = _split(t, k, tau)
        losses.append((_kl(bt, bs), _kl(qt, qs)))
    return tuple(tau ** 2 * math.fsum(col) / len(losses)
                 for col in zip(*losses))


def _logs(*weights):
    return [math.log(x) for x in weights]


def _fmt(values):
    return '(' + ','.join(f'{x:.8g}' for x in values) + ')'


def verify(subject):
    results = []

    def add(name, status, detail):
        results.append({'check': name, 'status': status, 'detail': detail})

    def compare(name, rule, got, ref, atol=2e-6, rtol=1e-5):
        ratios = [abs(x - y) / (atol + rtol * abs(y))
                  for x, y in zip(got, ref)]
        bad = [str(i + 1) for i, r in enumerate(ratios) if not r <= 1]
        reason = '第' + ','.join(bad) + '项超差' if bad else '均在容差内'
        add(name, 'failed' if bad else 'passed',
            f'{rule} 实测{_fmt(got)}，对照{_fmt(ref)}，{reason}，最大误差/容差={max(ratios):.3g}')

    def probe(name, ss, tt, yy, tau=1.0, dtype=torch.float64):
        s = torch.tensor(ss, dtype=dtype, device='cpu')
        t = torch.tensor(tt, dtype=dtype, device='cpu')
        y = torch.tensor(yy, dtype=torch.int64, device='cpu')
        ref = _oracle(s, t, y, tau)
        f32 = dtype == torch.float32
        ctx = f'B={len(yy)},C={len(ss[0])},τ={tau:g},f{32 if f32 else 64}'
        try:
            out = subject(s, t, y, float(tau))
            if not isinstance(out, tuple):
                return add(name, 'failed', f'{ctx} 返回结构不符，要求包含两个标量张量的元组')
            if len(out) != 2:
                return add(name, 'failed', f'{ctx} 返回分量数={len(out)}，要求2')
            shapes = [tuple(v.shape) if torch.is_tensor(v) else '非张量' for v in out]
            if shapes != [(), ()]:
                return add(name, 'failed', f'{ctx} 实测形状={shapes}，要求两个零维张量')
            got = tuple(v.item() for v in out)
        except Exception as exc:
            return add(name, 'inconclusive', f'{ctx} 无法取得可读输出，{repr(exc)[:90]}')
        if not all(math.isfinite(abs(x)) for x in got):
            return add(name, 'failed', f'{ctx} 实测{_fmt(got)}含非有限值，有限参考{_fmt(ref)}')
        eps = 3e-6 if f32 else 2e-7
        compare(name, ctx + ' (TCKD,NCKD)', got, ref,
                eps * max(1.0, tau ** 2), 10 * eps)
        return got

    def relation(name, rule, observations, transform):
        count = sum(bool(x) for x in observations)
        if count != len(observations):
            return add(name, 'inconclusive',
                       f'{rule} 仅取得{count}/{len(observations)}组有限标量输出')
        left, right = transform(*observations)
        compare(name, rule, left, right)

    def one(name, s, t, k=1, tau=1.0):
        return probe(name, [s], [t], [k], tau)

    s, t = _logs(7, 2, 1), _logs(1, 6, 3)
    same_q = _logs(2, 2, 6)
    same_p = _logs(7, 12, 1)
    confident = _logs(1, 36, 3)
    a = one('asymmetric_kl', s, t)
    b = one('tckd_only', same_q, t)
    c = one('nckd_only', same_p, t)
    d = one('teacher_target', s, confident)
    e = one('relabel', s, t, 0)
    one('swap_roles', t, s)
    relation('decoupling', '重分配保持T，分别改变师生目标保持N', [a, b, c, d],
             lambda x, y, z, w: ((y[0], z[1], w[1]), (x[0], x[1], x[1])))

    def reconstruct(*pairs):
        actual, full = [], []
        for (lt, ln), teacher, k in zip(pairs, [t, confident, t], [1, 1, 0]):
            mass = 1 - math.exp(teacher[k] - _lse(teacher))
            actual.append(lt + mass * ln)
            full.append(_kl(teacher, s))
        return actual, full

    relation('kd_chain_rule', '逐样本T+(1-p_t)N应等于完整KL', [a, d, e], reconstruct)
    factor = 4.0
    scaled = one('temperature_four', [factor * x for x in s],
                 [factor * x for x in t], 1, factor)
    relation('quadratic_scale', '同步缩放后两项除以倍率平方', [a, scaled],
             lambda x, y: ([v / factor ** 2 for v in y], x))
    one('temperature_only', s, t, 1, 2.35)

    ss, tt, yy = [s, same_q, s, same_p], [t, t, confident, t], [0, 1, 1, 1]
    batch = probe('mixed_batch', ss, tt, yy)
    doubled = probe('duplicated_batch', ss * 2, tt * 2, yy * 2)
    relation('batch_mean', '合批结果等于逐样本算术均值', [batch, e, b, d, c],
             lambda x, *rows: (x, [sum(col) / len(rows) for col in zip(*rows)]))
    relation('repeat_invariance', '整批复制保持两项不变', [batch, doubled],
             lambda x, y: (y, x))

    xs = [[1, 2, -1, 0, 1.5], [-0.5, 2.5, -1, 0, 2], [1, 0, 0, 0, -2]]
    xt = [[-1, 0, 2, 1, 0.5], [1, -1, 0, 2, 0], [0, 1, 2, -1, 2]]
    labels = [4, 0, 2]
    cold = probe('cold_mixed', xs, xt, labels, 0.625)
    perms = [[(2 * j + i) % 5 for j in range(5)] for i in range(3)]

    def move(rows, offsets):
        return [[r[j] + offset for j in p]
                for r, p, offset in zip(rows, perms, offsets)]

    moved = probe('shift_permute', move(xs, [32, -16, 8]), move(xt, [-24, 12, 20]),
                  [p.index(k) for p, k in zip(perms, labels)], 0.625)
    relation('row_symmetry', '逐行独立平移并同步重排类别与标签', [cold, moved],
             lambda x, y: (y, x))
    probe('fractional_f32', xs, xt, labels, 1.7, torch.float32)

    labels = [99, 0, 43, 43]
    xs = [[3.7 * math.cos(0.23 * j + 1.2 * i) for j in range(100)] for i in range(4)]
    xt = [[4.1 * math.sin(0.37 * j - 0.8 * i) for j in range(100)] for i in range(4)]
    for i, k in enumerate(labels):
        xs[i][k] = [12, -1, 5, 17][i]
        xt[i][k] = [4, 21, 13, -3][i]
    probe('c100_f32', xs, xt, labels, 4.0, torch.float32)
    probe('equal_logits', xs, xs, labels, 2.3, torch.float32)

    high_s = one('student_extreme', [s[0], 1000.0, s[2]], t)
    high_t = one('teacher_extreme', s, [t[0], 1200.0, t[2]])
    relation('target_exclusion', '极端目标logit下条件KL保持不变', [a, high_s, high_t],
             lambda x, y, z: ((y[1], z[1]), (x[1], x[1])))
    one('non_target_tail', [-900.0, s[1], s[2]], t)
    return results
