import torch


def verify(subject):
    rows = []
    def put(key, status, detail):
        rows.append(dict(check=key, status=status, detail=detail))

    threads = torch.get_num_threads()
    try:
        if threads > 1:
            torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.set_rng_state(torch.Generator(device='cpu').manual_seed(9173).get_state())
            _probe(subject, put)
    except Exception as exc:
        put('probe_error', 'inconclusive', f'已记录{len(rows)}项，剩余观测不可用，{str(exc)[:80]}')
    finally:
        if threads > 1:
            torch.set_num_threads(threads)
    return rows


def _probe(subject, put):
    cfg = dict(seq_len=96, pred_len=96, label_len=48, d_model=32,
               d_ff=64, dropout=0.1, e_layers=2, n_heads=2)
    unavailable = (OSError, ImportError, MemoryError, TimeoutError)
    try:
        model = subject(cfg)
        model.eval()
    except Exception as exc:
        status = 'inconclusive' if isinstance(exc, unavailable) else 'failed'
        put('factory', status, f'指定配置构造或切换eval失败，0次前向，{str(exc)[:75]}')
        return

    good, bad, missing = [], [], []
    tol = 6e-5
    def run(tag, x):
        nonlocal tol
        shape = (x.size(0), 96, x.size(2))
        label = f'{tag}{shape}'
        try:
            y = model.forward(x.contiguous().clone())
        except Exception as exc:
            errors = missing if isinstance(exc, unavailable) else bad
            errors.append(f'{label}前向异常，{str(exc)[:65]}')
            return None
        if not torch.is_tensor(y):
            reason = '未返回张量'
        elif tuple(y.shape) != shape:
            reason = f'实际形状{tuple(y.shape)}'
        elif not y.is_floating_point() or y.device.type != 'cpu':
            reason = f'输出类型或设备错误，{y.dtype}，{y.device.type}'
        else:
            v = y.double().clone()
            invalid = int((~torch.isfinite(v)).sum())
            if not invalid:
                tol = max(tol, 4 * torch.finfo(y.dtype).eps)
                good.append(shape[2])
                return v
            reason = f'{invalid}个非有限值'
        bad.append(label + reason)
        return None

    def pack(tag, *xs):
        z = run(tag, torch.cat(xs, dim=0))
        return [None] * len(xs) if z is None else z.split([x.size(0) for x in xs])

    rng = torch.Generator(device='cpu').manual_seed(43819)
    # 每条历史是同一组精确可表示数值的不同排列，均值为零，方差相同。
    h = torch.rand((12, 96, 3), generator=rng, device='cpu').argsort(1).float()
    h = (h - 47.5) / 8
    i = torch.arange(12, device='cpu', dtype=torch.float32).view(4, 1, 3)
    t = torch.arange(96, device='cpu', dtype=torch.float32).view(1, 96, 1)
    x = (3*h[:4] + 12*torch.sin((i+3)*t/30+i)).round()/4
    x = x * (1 + (i % 4)/2) + i - 6
    a, c = (1 + (5*i) % 7)/2, (7*i) % 13 - 6
    a[0], c[0] = 1, 0
    a[0, 0, 1], c[0, 0, 1] = 3, 7
    ax = a*x + c
    idx = torch.tensor([[2,0,1],[1,0,2],[2,1,0],[1,2,0]], device='cpu')[:, None].expand_as(x)
    order = [2, 0, 3, 1]
    changed = x.clone()
    changed[1] = -2*x[3].flip(0) + 10
    early, late = x.clone(), x.clone()
    early[:, :48, 1] = x[:, :48, 1].flip(1)
    late[:, 48:, 1] = x[:, 48:, 1].flip(1)
    y = run('base', x)
    context = run('context', changed)
    reordered, perm, shifted, affine, large, large_affine, front, back = pack(
        'transform', x[order], x.gather(2, idx), x+c, ax, 32*x, 32*ax, early, late)
    u, v = h[:, :, :1], h[:, :, :2]
    w = u.roll(29, 1)
    one, neg, alt, neg_alt = pack('single', u, -u, w, -w)
    va = torch.cat((v[:, :, :1].flip(1), v[:, :, 1:]), dim=2)
    two, pa, pb, pab = pack('pair', v, va, va.flip(1), v.flip(1))
    three, aa, bb = pack('triple', h, v[:, :, [0,1,0]], v[:, :, [0,1,1]])
    ids = ([0]*6, [1,0,1,0,0,1], [2,0,1,0,2,1])
    copies = pack('six', *(z[:, :, j] for z, j in zip((u,v,x), ids)))
    z = torch.zeros_like(x[:2])
    z[0, :, 1], z[0, :, 2] = x[0, :, 1], h[0, :, 2]/65536
    d = c[:2].clone()
    d[0, 0, 0], d[0, 0, 2] = -5, 0
    flat, flat_shift = run('flat', z), run('flat_shift', z+d)
    again = run('repeat', x)
    total = len(good) + len(bad) + len(missing)
    status = 'failed' if bad else ('inconclusive' if missing else 'passed')
    detail = f'{len(good)}/{total}次形状、CPU浮点及有限性合格，N={sorted(set(good))}'
    put('output_contract', status, detail + ('，' + (bad+missing)[0] if bad or missing else ''))
    if not good:
        return

    stable = independent = True
    def ready(key, values):
        n = sum(v is None for v in values)
        if not n and stable:
            return True
        reason = f'{n}/{len(values)}组有效输出缺失' if n else f'{len(values)}组输出缺少可靠的重复性基准'
        put(key, 'inconclusive', reason)
        return False

    def error(p, q):
        return (p-q).abs() / (1 + torch.maximum(p.abs(), q.abs()))

    def test(key, desc, values, pair=None, signal=False):
        if not ready(key, values):
            return False
        p, q = pair() if pair else values
        e = float(error(p, q).max())
        if signal:
            ok = independent and e > 8*tol
            s = 'passed' if ok else 'inconclusive'
            why = '观察到响应' if ok else ('批次独立性未确认' if not independent else '响应不足，可能为退化权重')
            put(key, s, f'{desc}，e={e:.3g}，阈值={8*tol:.2g}，{why}')
        else:
            s = 'passed' if e <= tol else ('failed' if e > 5*tol else 'inconclusive')
            put(key, s, f'{desc}，e={e:.3g}，通过≤{tol:.2g}，失败>{5*tol:.2g}')
        return s == 'passed'

    stable = test('eval_repeat', '改变N后相同输入应复现', (y, again))
    keep = [0, 2, 3]
    iso = test('batch_isolation', '替换一个样本不应影响其余样本', (y, context), lambda: (y[keep], context[keep]))
    regroup = test('batch_repack', '重排并扩充批次应保留原预测', (y, reordered), lambda: (y[order], reordered))
    independent = iso and regroup
    test('variate_permutation', '各样本独立置换变量应同步置换输出', (y, perm), lambda: (y.gather(2, idx), perm))
    test('translation', '逐样本逐变量平移应原量恢复', (y, shifted), lambda: (y+c, shifted))
    test('flat_translation', '常量列平移且近常量列不变', (flat, flat_shift), lambda: (flat+d, flat_shift))
    test('equal_tokens', '同一上下文中的相同历史应预测相同', (aa, bb),
         lambda: (torch.cat((aa[:,:,0],bb[:,:,1])), torch.cat((aa[:,:,2],bb[:,:,2]))))
    # 每个键复制相同次数时，逐查询Softmax分母及每组分子同比例增加。
    for n, (base, dup, j) in enumerate(zip((one,two,y), copies, ids), 1):
        test(f'replicate_{n}', f'N={n}等重复制到6列应保留预测', (base, dup), lambda: (base[:,:,j], dup))

    if ready('positive_affine', (y, affine, large, large_affine)):
        lo = error(affine, a*y+c)
        hi = error(large_affine/32, a*(large/32)+c)
        persistent = float(torch.where(hi >= lo/4, torch.minimum(lo, hi), 0.).max())
        peak = max(float(lo.max()), float(hi.max()))
        s = 'passed' if peak <= max(4e-4, 5*tol) else ('failed' if persistent > max(.003, 12*tol) else 'inconclusive')
        put('positive_affine', s, f'逐列正仿射恢复，原尺度e={float(lo.max()):.3g}，32倍尺度e={float(hi.max()):.3g}，同位置持续偏差={persistent:.3g}')

    test('early_order', '仅反转前48步的本列响应', (y, front), lambda: (y[:,:,1], front[:,:,1]), True)
    test('late_order', '仅反转后48步的本列响应', (y, back), lambda: (y[:,:,1], back[:,:,1]), True)
    for j in (0, 2):
        test(f'peer_{j}', f'只改变中间列顺序时第{j+1}列响应', (front, back), lambda: (front[:,:,j], back[:,:,j]), True)
    test('multiplicity', '保持两条历史不变并改变副本比例', (aa, bb), lambda: (aa[:,:,:2], bb[:,:,:2]), True)
    test('mixed_response', '两列分别反转产生的非加性交互', (two, pa, pb, pab), lambda: (two+pab, pa+pb), True)
    test('univariate_curve', '等方差单变量对称输入的输出和差异', (one, neg, alt, neg_alt), lambda: (one+neg, alt+neg_alt), True)
    test('horizon_response', '不同输入的预测差随未来坐标变化', (three,), lambda: (three[1:]-three[:-1], three[1:,:1]-three[:-1,:1]), True)

    # 若末端是仿射投影，逐token LayerNorm使中心化输出秩至多31。一般MLP无此限制。
    if ready('affine_head_span', (one, two, three)):
        m = torch.cat([q.transpose(1,2).reshape(-1,96) for q in (one,two,three)])
        sv = torch.linalg.svdvals(m-m.mean(0))
        cutoff = tol * max(1., float(sv[0]))
        rank = int((sv > cutoff).sum())
        compatible = independent and 0 < rank <= 31
        reason = '与共享仿射投影相容' if compatible else '退化、批次依赖或非线性投影均需保留可能性'
        put('affine_head_span', 'passed' if compatible else 'inconclusive', f'等统计量中心化秩={rank}，s32={float(sv[31]):.3g}，截断={cutoff:.3g}，{reason}')
