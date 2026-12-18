import torch


def verify(subject):
    rows = []

    def emit(name, status, detail):
        rows.append({'check': name, 'status': status, 'detail': detail})

    threads = torch.get_num_threads()
    try:
        if threads > 1:
            torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.default_generator.manual_seed(271828)
            _probe(subject, emit)
    except Exception as exc:
        emit('execution', 'inconclusive', f'已完成{len(rows)}项，后续观测不可用，{str(exc)[:90]}')
    finally:
        if threads > 1:
            torch.set_num_threads(threads)
    return rows


def _probe(subject, emit):
    ok, fail, inc = 'passed', 'failed', 'inconclusive'
    cfg = dict(C=1, C_s=8, C_t=32, H=16, N_s=4, N_t=3, T=10,
               W=24, groups=4, kernels=[3, 5, 7, 11])

    def problem(exc):
        msg = ' '.join(str(exc).split())[:100] or '调用异常，未返回结果'
        unavailable = isinstance(exc, (MemoryError, OSError, ImportError, NotImplementedError))
        unavailable |= any(s in msg.lower() for s in ('out of memory', 'allocate memory',
                          'not available', 'unavailable', 'not implemented', 'timed out'))
        return (inc if unavailable else fail), msg

    try:
        model = subject(cfg)
        model.eval()
    except Exception as exc:
        state, msg = problem(exc)
        emit('factory', state, f'固定配置构造或切换eval失败，0组预测，{msg}')
        return

    g = torch.Generator(device='cpu').manual_seed(314159)
    a, b = torch.rand((2, 10, 1, 16, 24), generator=g, device='cpu',
                      dtype=torch.float32).chunk(2)
    a = 0.06 * a
    z = torch.zeros_like(a)
    for t in range(10):
        f = a[0, t, 0]
        f[2+t:5+t, 1+2*t:3+2*t] = 0.91
        f[4+t, 3+2*t:5+2*t] = 0.57
    u = z.clone()
    u[0, 0, 0, 2:6, 17:19] = 0.83
    u[0, 0, 0, 5, 19:22] = 0.46
    v = u.flip(1)
    clips = {'a': a, 'b': b, 'z': z}
    out, errors, calls = {}, {fail: [], inc: []}, []

    def take(tag, x, optional=False):
        shape = tuple(x.shape)
        calls.append(shape[0])
        label = f'{tag}, B={shape[0]}'
        try:
            y = model(x.clone())
        except Exception as exc:
            state, msg = problem(exc)
            errors[inc if optional else state].append(f'{label}前向异常，{msg}')
            return
        if not torch.is_tensor(y):
            errors[fail].append(f'{label}未返回单个张量')
        elif tuple(y.shape) != shape or y.device.type != 'cpu' or y.dtype != torch.float32:
            errors[fail].append(f'{label}期望{shape} CPU float32，得到{tuple(y.shape)} {y.device} {y.dtype}')
        else:
            try:
                p = y.to_dense().double()
                bad = int((~torch.isfinite(p)).sum())
                if bad:
                    errors[fail].append(f'{label}有{bad}/{p.numel()}个非有限值')
                else:
                    out[tag] = p
            except Exception as exc:
                errors[inc].append(f'{label}无法读取预测值，{str(exc)[:60]}')

    for name in ('a', 'b', 'z', 'ab', 'ba', 'az', 'zb', 'aba', 'azb', 'baz', 'aza'):
        take(name, torch.cat([clips[c] for c in name]))
    if out:
        for i in range(10):
            take(str(i), a + u.roll(i, 1))
        take('joint', a + u + v)
        take('first', u)
        take('last', v)
        take('moved', u.roll((9, -15), (-2, -1)))
        ab = torch.cat([a, b])
        take('strided', ab.transpose(-1, -2).contiguous().transpose(-1, -2), True)
        take('again', a)
        take('zero2', z)
        take('pulse2', a + u)
    state = fail if errors[fail] else inc if errors[inc] else ok
    reason = (errors[fail] or errors[inc] or ['各批次形状正确，均为有限CPU float32'])[0]
    emit('output_contract', state, f'{len(out)}/{len(calls)}组有效，B={sorted(set(calls))}，{reason}')
    if not out:
        emit('relations', inc, '有效预测0组，无法比较输出关系')
        return

    def same(key, pairs, factor=1.0):
        stats = []
        for l, i, r, j in pairs:
            if l not in out or r not in out:
                continue
            x, y = out[l][i], out[r][j]
            d = (x-y).abs()
            amp = torch.maximum(x.abs(), y.abs())
            tol = factor * (3e-6 + 2e-5*amp + 3e-6*amp.amax((-3, -2, -1), keepdim=True))
            stats.append((float((d/tol).max()), float(d.max()), f'{l}[{i}]与{r}[{j}]'))
        if not stats:
            emit(key, inc, f'可比较0/{len(pairs)}对，缺少有效预测')
            return inc
        ratio, peak, pair = max(stats)
        state = fail if ratio > 8 else ok if ratio <= 1 and len(stats) == len(pairs) else inc
        why = '超出容差8倍' if state == fail else '容差内' if state == ok else '临界偏差或观测不全'
        emit(key, state, f'{len(stats)}/{len(pairs)}对，{pair}最大差{peak:.3g}，最大容差比{ratio:.3g}，{why}')
        return state

    stable = same('eval_repeat', [('a', 0, 'again', 0), ('z', 0, 'zero2', 0), ('0', 0, 'pulse2', 0)])
    same('batch_permute', [('ab', i, 'ba', 1-i) for i in range(2)] +
         [('azb', i, 'baz', (i+1) % 3) for i in range(3)])
    same('peer_isolation', [('ab', 0, 'az', 0), ('ab', 1, 'zb', 1), ('aba', 0, 'aza', 0),
         ('aba', 2, 'aza', 2), ('azb', 0, 'aza', 0), ('azb', 1, 'aza', 1)])
    same('duplicate_clips', [('aba', 0, 'aba', 2), ('aza', 0, 'aza', 2)])
    same('batch_split', [(s, i, c, 0) for s in ('ab', 'ba', 'azb', 'aba')
                         for i, c in enumerate(s)], 10.0)
    same('storage_layout', [('ab', i, 'strided', i) for i in range(2)], 10.0)

    def rms(x):
        return x.square().mean((-3, -2, -1)).sqrt()

    def ready(key, tags):
        n = sum(t in out for t in tags)
        if n == len(tags) and stable == ok:
            return True
        emit(key, inc, f'有效预测{n}/{len(tags)}组，重复性{stable}，无法可靠归因')
        return False

    def witness(key, found, detail):
        emit(key, ok if found else inc, detail + ('，检出响应' if found else '，证据不足，权重未知'))

    tags = list('0123456789')
    if ready('temporal_map', ['a'] + tags):
        p = torch.cat([out[t] for t in tags])
        delta = p - out['a']
        strength = rms(delta)
        floor = 2e-5 + 1e-4*torch.maximum(rms(p), rms(out['a']))
        hit = strength > floor
        cross = hit.clone().fill_diagonal_(False)
        src = int(cross.any(1).sum())
        dst = int((hit.sum(0) >= 2).sum())
        peak = float(strength.clone().fill_diagonal_(0).max())
        witness('temporal_map', src == dst == 10, f'跨槽{int(cross.sum())}/90，跨槽源{src}/10，多源目标{dst}/10，峰值RMS={peak:.3g}')
        far = rms(delta[..., 10:, :9])
        remote = (far > floor).fill_diagonal_(False)
        witness('remote_response', bool(remote.any()), f'右上扰动后左下跨槽响应{int(remote.sum())}/90，峰值RMS={float(far.fill_diagonal_(0).max()):.3g}')

    def contrast(key, names, desc, middle=False, center=False):
        if not ready(key, names):
            return
        vals = [out[n][0, 1:-1] if middle else out[n][0] for n in names]
        d = sum(c*x for c, x in zip((1, -1, -1, 1), vals))
        if center:
            d = d - d.mean((-2, -1), keepdim=True)
        mag = rms(d)
        threshold = sum(1e-5 + 5e-5*rms(x) for x in vals)
        count = int((mag > threshold).sum())
        witness(key, count > 0, f'{desc}，显著帧{count}/{mag.numel()}，峰值RMS={float(mag.max()):.3g}')

    contrast('slot_order', ['first', 'last'], '同一图案移至首帧或末帧，比较中间输出', True)
    contrast('joint_effect', ['joint', '0', '9', 'a'], '首末帧联合扰动的混合差分，比较中间输出', True)
    contrast('spatial_pattern', ['first', 'moved'], '同图案换位置，逐输出帧去除空间均值', center=True)
    emit('internal_structure', inc, f'仅有{len(out)}组末端预测，无法直接辨认编码共享、分支、层数、跳接或转置卷积')
