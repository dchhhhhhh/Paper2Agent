import torch

P, F, U = 'passed', 'failed', 'inconclusive'


def _error(e):
    msg = ' '.join(str(e).split())[:95] or '调用异常，无附加说明'
    unavailable = isinstance(e, (MemoryError, OSError, NotImplementedError))
    return (U if unavailable or 'out of memory' in msg.lower() else F), msg


def _strength(delta, scale, terms=1):
    d = delta.abs().flatten(-3)
    s = scale.abs().flatten(-3)
    peak = d.amax(-1) / (5e-5 * terms + 1e-4 * s.amax(-1))
    mean = d.mean(-1) / (1e-5 * terms + 5e-5 * s.mean(-1))
    return torch.maximum(peak, mean)


def verify(subject):
    rows = []

    def add(name, status, detail):
        rows.append({'check': name, 'status': status, 'detail': detail})

    cfg = dict(C=1, C_s=8, C_t=32, H=16, W=24, N_s=4, N_t=3,
               T=10, groups=4, kernels=[3, 5, 7, 11])
    threads = torch.get_num_threads()
    try:
        if threads > 1:
            torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator(device='cpu').manual_seed(4107).get_state())
            stage = 'factory'
            try:
                model = subject(cfg)
                stage = 'eval'
                model.eval()
            except Exception as e:
                state, msg = _error(e)
                add('construction', state, f'固定配置，{stage} 未完成，{msg}')
                return rows
            with torch.no_grad():
                _probe(model, add)
    except Exception as e:
        add('probe_execution', U, f'已记录 {len(rows)} 项，剩余观测不可用，{_error(e)[1]}')
    finally:
        if threads > 1:
            torch.set_num_threads(threads)
    return rows


def _probe(model, add):
    issues, sizes = [], []

    def run(tag, x):
        sizes.append(len(x))
        prefix = f'{tag} B={len(x)} '
        try:
            y = model(x.clone(memory_format=torch.preserve_format))
        except Exception as e:
            state, msg = _error(e)
            issues.append((state, prefix + '前向异常 ' + msg))
            return None
        if not torch.is_tensor(y):
            msg = '返回值不是张量'
        elif tuple(y.shape) != tuple(x.shape):
            msg = f'预测形状 {tuple(y.shape)}，要求 {tuple(x.shape)}'
        elif y.dtype != torch.float32 or y.device.type != 'cpu':
            msg = f'得到 {y.dtype} {y.device}，要求 CPU float32'
        else:
            y = y.to_dense().double()
            bad = int((~torch.isfinite(y)).sum())
            if bad == 0:
                return y
            msg = f'非有限元素 {bad}/{y.numel()}'
        issues.append((F, prefix + msg))
        return None

    def report():
        good = len(sizes) - len(issues)
        state = F if any(s == F for s, _ in issues) else (U if issues else P)
        why = next((m for s, m in issues if s == state), '形状匹配，CPU float32 且全部有限')
        add('output_contract', state, f'{good}/{len(sizes)} 批有效，B={sorted(set(sizes))}，{why}')
        add('hidden_structure', U, f'{good} 批终值，0 个中间观测，无法确认式(2)–(4)的内部算子及两类捷径')

    def take(v, i):
        return None if v is None else v[i]

    def agree(name, pairs, why):
        valid = [(a, b) for a, b in pairs if a is not None and b is not None]
        if not valid:
            add(name, U, f'0/{len(pairs)} 对可比较，缺少有效预测')
            return False
        ds = [(a - b, torch.maximum(a.abs(), b.abs())) for a, b in valid]
        ratio = max(float(_strength(d, s).max()) for d, s in ds)
        peak = max(float(d.abs().max()) for d, _ in ds)
        state = F if ratio >= 8 else (P if ratio <= 1 and len(valid) == len(pairs) else U)
        reason = '显著超差' if state == F else ('容差内' if state == P else '临界或缺测')
        add(name, state, f'{why}，{len(valid)}/{len(pairs)} 对，最大差={peak:.3g}，容差比={ratio:.3g}，{reason}')
        return state == P

    g = torch.Generator(device='cpu').manual_seed(7261)
    clips = torch.rand((3, 10, 1, 16, 24), generator=g, dtype=torch.float32, device='cpu')
    a, b, c = clips.unbind(0)
    a.mul_(0.12)
    b.zero_()
    for t in range(10):
        r, col = (2 + 3*t) % 13, (1 + 5*t) % 20
        a[t, 0, r:r+3, col:col+4] = 0.7 + 0.03*t
        a[t, 0, (14-t) % 16, (21-2*t) % 24] = 1
    x = clips[:2]
    y = run('base', x)
    single = [run(f'single{i}', clips[i:i+1]) for i in range(3)]
    triple = run('triple', clips)
    if y is None:
        report()
        add('relations', U, '基准批无有效预测，无法构造数值对照')
        return
    reverse = run('reverse', x.flip(0))
    cycle = run('cycle', clips[[2, 0, 1]])
    dup = run('duplicate', clips[[0, 2, 0]])
    layout = run('layout', x.transpose(-1, -2).contiguous().transpose(-1, -2))
    kept = []

    def edit(tag, slot, video):
        z = x.clone()
        z[slot] = video
        v = run(tag, z)
        kept.append((take(v, 1-slot), y[1-slot]))
        return take(v, slot)

    edit('replace0', 0, c)
    edit('replace1', 1, c)
    changed = []
    for t in range(10):
        v = a.clone()
        v[t] = c[t]
        changed.append(edit(f'frame{t}', 0, v))
    v = a.clone()
    v[[2, 7]] = c[[2, 7]]
    both = edit('joint', 0, v)
    v = a.clone()
    v[[2, 7]] = a[[7, 2]]
    swapped = edit('time_swap', 0, v)
    points, pulses = [(3, 17), (12, 5)], []
    for j, (r, col) in enumerate(points):
        v = b.clone()
        v[5, 0, r, col] = 1
        pulses.append(edit(f'pulse{j}', 1, v))
    replay = run('replay', x)
    report()
    if not agree('eval_repeat', [(replay, y)], '穿插其他输入后重放相同视频'):
        add('relations', U, '基准重放未通过，无法将差异归因于输入变化')
        return
    agree('batch_permutation', [(reverse, y.flip(0)), (cycle, take(triple, [2, 0, 1]))], '批次置换后预测应同步置换')
    agree('duplicate_samples', [(take(dup, 0), take(dup, 2))], '同批相同视频应有相同预测')
    pairs = [(take(triple, i), take(single[i], 0)) for i in range(3)]
    pairs += [(y[i], take(single[i], 0)) for i in range(2)]
    agree('batch_partition', pairs, '合批与逐样本预测应一致')
    agree('input_layout', [(layout, y)], '相同数值改变空间存储步长')
    if not agree('sample_isolation', kept, '只改变另一视频，当前预测应不变'):
        add('influence', U, f'{len(kept)} 组干预未确认样本隔离，依赖归因不可靠')
        return

    def witness(name, delta, scale, desc, terms=1):
        score = float(_strength(delta, scale, terms).max())
        result = '观察到显著响应' if score >= 8 else '响应不足以判定依赖'
        add(name, P if score >= 8 else U, f'{desc}，最大差={float(delta.abs().max()):.3g}，容差比={score:.3g}，{result}')

    bank = torch.stack(changed)
    strength = _strength(bank-y[0], torch.maximum(bank.abs(), y[0].abs()))
    fan = int((strength >= 8).sum(0).max())
    off = strength.clone().fill_diagonal_(0)
    links = int((off >= 8).sum())
    add('cross_time_witness', P if links else U, f'逐帧替换，异时显著响应 {links}/90，单个预测最多响应 {fan} 个输入时刻，最大异时容差比={float(off.max()):.3g}')
    held = [t for t in range(10) if t not in (2, 7)]
    witness('order_context', swapped[held]-y[0, held], torch.maximum(swapped[held].abs(), y[0, held].abs()), '交换第2、7号输入帧后其余时刻的预测变化')
    mix = both - bank[2] - bank[7] + y[0]
    witness('temporal_interaction', mix, both.abs()+bank[2].abs()+bank[7].abs()+y[0].abs(), '双帧联合替换相对两次单帧替换之和的残差', 4)
    p, q = pulses
    witness('spatial_position', p-q, torch.maximum(p.abs(), q.abs()), '同一时刻等强脉冲改变空间位置')
    d = torch.stack(pulses) - y[1]
    s = torch.maximum(torch.stack(pulses).abs(), y[1].abs())
    for j, (r, col) in enumerate(points):
        d[j, :, :, r, col] = 0
        s[j, :, :, r, col] = 0
    witness('spatial_spread', d, s, '脉冲所在坐标以外的预测响应')
