import torch

P, F, U = 'passed', 'failed', 'inconclusive'


def _error(exc):
    msg = ' '.join(str(exc).split())[:100] or '异常未提供说明'
    unavailable = isinstance(exc, (ImportError, OSError, MemoryError, NotImplementedError))
    unavailable |= 'out of memory' in msg.lower()
    return (U if unavailable else F), msg


def verify(subject):
    rows = []

    def add(check, status, detail):
        rows.append({'check': check, 'status': status, 'detail': detail})
        return status

    threads = torch.get_num_threads()
    try:
        if threads > 1:
            torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            seed = torch.Generator(device='cpu').manual_seed(73129)
            torch.random.set_rng_state(seed.get_state())
            _probe(subject, add)
    except Exception as exc:
        add('probe_error', U, '验证过程未完成，' + _error(exc)[1])
    finally:
        if threads > 1:
            torch.set_num_threads(threads)
    return rows


def _probe(subject, add):
    cfg = dict(C=1, C_s=8, C_t=32, H=16, N_s=4, N_t=3, T=10,
               W=24, groups=4, kernels=[3, 5, 7, 11])
    try:
        model = subject(cfg)
        model.eval()
    except Exception as exc:
        status, msg = _error(exc)
        add('factory', status, '固定配置构造或切换推理模式失败，' + msg)
        return

    g = torch.Generator(device='cpu').manual_seed(3917)
    a = 0.4 * torch.rand((10, 1, 16, 24), generator=g, dtype=torch.float32, device='cpu')
    z = torch.zeros_like(a)
    b, pulse = z.clone(), z.clone()
    for t in range(10):
        a[t, 0, t:t+4, 2*t:2*t+4] += 0.55
        b[t, 0, 15-t, 23-2*t] = 1
    pulse[1, 0, 5, 9] = 1
    both = a.clone()
    both[[0, 9]] = 1 - a[[0, 9]]
    cases = {'a': [a], 'b': [b], 'z': [z], 'ab': [a, b], 'ba': [b, a],
             'abz': [a, b, z], 'zab': [z, a, b], 'a1z': [a, torch.ones_like(a), z],
             'aba': [a, b, a], 'layout': [a, b], 'pulse': [pulse],
             'reverse': [a.flip(0)], 'joint': [both]}
    times = [f't{i}' for i in range(10)]
    for i, key in enumerate(times):
        v = a.clone()
        v[i] = 1 - v[i]
        cases[key] = [v]
    cases.update(again=[a], again2=[a, b], again3=[a, b, z])

    y, bad, missing = {}, [], []
    for key, clips in cases.items():
        x = torch.stack(clips)
        shape = tuple(x.shape)
        if key == 'layout':
            x = x.transpose(-1, -2).contiguous().transpose(-1, -2)
        try:
            pred = model(x)
        except Exception as exc:
            status, msg = _error(exc)
            dest = missing if status == U or key == 'layout' else bad
            dest.append(f'{key} B={len(clips)} 前向异常，{msg}')
            continue
        try:
            if not torch.is_tensor(pred):
                bad.append(f'{key} 未返回张量')
                continue
            if tuple(pred.shape) != shape or pred.dtype != torch.float32 or pred.device.type != 'cpu':
                bad.append(f'{key} 得到 {tuple(pred.shape)} {pred.dtype} {pred.device}，要求 {shape} CPU float32')
                continue
            value = pred.to_dense().double().clone()
            nbad = int((~torch.isfinite(value)).sum())
            if nbad:
                bad.append(f'{key} 非有限元素 {nbad}/{value.numel()}')
            else:
                y[key] = value
        except Exception as exc:
            missing.append(f'{key} 输出无法数值化，' + _error(exc)[1])

    count = f'{len(y)}/{len(cases)} 次输出有效'
    if bad or missing:
        add('output_contract', F if bad else U, count + '，' + (bad or missing)[0])
    else:
        peak = max(float(v.abs().max()) for v in y.values())
        add('output_contract', P, f'{count}，B=1,2,3 形状及 CPU float32 正确，最大绝对值={peak:.4g}')

    def ready(name, keys):
        absent = [k for k in keys if k not in y]
        if absent:
            add(name, U, f'缺少 {len(absent)} 个有效输出，首项为 {absent[0]}')
        return not absent

    def rms(v):
        return v.square().mean(dim=(-3, -2, -1)).sqrt()

    def equal(name, why, keys, align, eps=4e-6):
        keys = keys.split()
        if not ready(name, keys):
            return U
        u, v = align(*(y[k] for k in keys))
        d = (u - v).abs()
        mag = torch.maximum(u.abs(), v.abs())
        tol = eps * (1 + mag + rms(mag)[..., None, None, None])
        q = float((d / tol).max())
        status = P if q <= 1 else F if q > 8 else U
        reason = {P: '容差内', F: '显著超差', U: '处于数值灰区'}[status]
        return add(name, status, f'{why}，最大差={float(d.max()):.3g}，最大差容比={q:.3g}，{reason}')

    single = equal('repeat', '同一视频间隔重放', 'a again', lambda u, v: (u, v))
    multi = equal('batch_repeat', '同批间隔重放', 'ab abz again2 again3',
                  lambda u, v, r, s: (torch.cat((u, v)), torch.cat((r, s))))
    if multi == P:
        equal('batch_permute', '交换两样本及循环置换三样本', 'ab ba abz zab',
              lambda u, v, r, s: (torch.cat((v, s)), torch.cat((u.flip(0), r[[2, 0, 1]]))))
        equal('batch_isolation', '替换同批其他视频后比较未改样本', 'abz a1z aba',
              lambda u, v, w: (torch.cat((u[[0, 2]], u[:2])), torch.cat((v[[0, 2]], w[:2]))))
        equal('duplicate', '同批首尾相同视频', 'aba', lambda v: (v[0], v[2]))
        equal('layout', '相同数值不同空间步长', 'ab layout', lambda u, v: (u, v), 5e-5)
    else:
        add('batch_relations', U, '批量重放未通过，无法隔离样本间影响')
    if single == P and multi == P:
        equal('batch_split', 'B=2,3 与逐条推理比较', 'a b z ab abz',
              lambda a, b, z, u, v: (torch.cat((u, v)), torch.cat((a, b, a, b, z))), 5e-5)
    else:
        add('batch_split', U, '重放结果不足以判断批量拆分一致性')
    if single != P:
        add('responses', U, '单样本重放未通过，无法归因输入扰动的效果')
        return

    def budget(u, v):
        return 5e-5 * (1 + rms(u) + rms(v))

    def witness(name, why, score):
        q = float(score)
        reason = '观察到响应' if q > 1 else '响应不足，无法判定结构'
        add(name, P if q > 1 else U, f'{why}，信号容差比={q:.3g}，{reason}')

    base = y['a']
    if ready('temporal_fanin', times):
        variants = torch.cat([y[k] for k in times])
        delta = rms(variants - base)
        links = delta > budget(variants, base)
        fanin = links.sum(0)
        n = int((fanin >= 2).sum())
        why = '存在多输入帧响应' if n else '未辨识出多帧依赖'
        add('temporal_fanin', P if n else U,
            f'{why}，多源输出帧={n}/10，响应对={int(links.sum())}/100，最大RMS差={float(delta.max()):.3g}')
    if ready('temporal_joint', ['joint', 't0', 't9']):
        u, v, w = y['joint'], y['t0'], y['t9']
        mixed = rms((u - v) - (w - base))
        witness('temporal_joint', '首尾帧联合扰动的非加性', (mixed / (budget(u, v) + budget(w, base))).max())
    if ready('time_order', ['reverse']):
        rev = y['reverse']
        flipped = base.flip(1)
        q1 = (rms(rev - base) / budget(rev, base)).max()
        q2 = (rms(rev - flipped) / budget(rev, flipped)).max()
        witness('time_order', '逆序预测同时区别于原预测及其逆序', torch.minimum(q1, q2))
    if ready('spatial_spread', ['pulse', 'z']):
        p, zero = y['pulse'], y['z']
        diff = p - zero
        diff[..., 3:8, 7:12] = 0
        witness('spatial_spread', '单像素脉冲在中心5×5以外的响应', (rms(diff) / budget(p, zero)).max())
