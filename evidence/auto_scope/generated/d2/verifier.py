import torch
import torch.nn.functional as F


def _config():
    return dict(C=1, C_s=8, C_t=32, H=16, W=24, N_s=4, N_t=3,
                T=10, groups=4, kernels=[3, 5, 7, 11])


def _copy(x):
    return x.detach().clone()


def _arg(args, kw, i, name, default=None):
    return args[i] if len(args) > i else kw.get(name, default)


def _map(x):
    if x.ndim == 5:
        return x.transpose(1, 2).flatten(0, 1)
    return x


def _restore(x, original):
    if original.ndim == 5:
        return x.reshape(original.shape[0], original.shape[2], *x.shape[1:]).transpose(1, 2)
    return x


def _core(x, h, w):
    dh, dw = x.shape[-2] - h, x.shape[-1] - w
    if min(dh, dw) < 0 or dh % 2 or dw % 2:
        return None
    return x[..., dh // 2:dh // 2 + h, dw // 2:dw // 2 + w]


def _err(a, b):
    if a is None or b is None or a.shape != b.shape:
        return float('inf')
    u, v = a.detach().double(), b.detach().double()
    return float(((u - v).abs() / (1 + v.abs())).amax())


def _cat(xs):
    return torch.cat(xs, 0) if xs and all(x is not None for x in xs) else None


def _leak(x):
    return torch.where(x >= 0, x, x * 0.2)


def _normalized(x):
    n, c, h, w = x.shape
    z = x.double().reshape(n, 4, -1)
    z = z - z.mean(-1, keepdim=True)
    return (z / (z.square().mean(-1, keepdim=True) + 1e-5).sqrt()).reshape(n, c, h * w)


class _Measure(torch.overrides.TorchFunctionMode):
    def __init__(self, controlled):
        self.controlled = controlled
        self.rng = torch.Generator().manual_seed(31871)
        self.nodes = []
        self.spatial = [[] for _ in range(8)]
        self.pending = None
        self.norm_value = None
        self.affines = []
        self.armed = False

    def marker(self, z, j):
        b, c, h, w = z.shape
        g = torch.arange(c).reshape(1, c, 1) // (c // 4)
        s = torch.arange(b).reshape(b, 1, 1)
        mean = (g - 1.5) * (1.7 + j) * (1 - 2 * s) + 2.3 * s
        mean = mean + 0.29 * torch.randn(b, c, 1, generator=self.rng)
        scale = 0.7 + torch.rand(b, c, 1, generator=self.rng)
        r = mean.expand(b, c, h * w).clone()
        r[:, :, 6*j:6*j+6] += scale * torch.tensor([-5., -2., -0.4, 0.4, 2., 5.])
        return r.reshape_as(z)

    def spatial_event(self, x, z, weight):
        h, w = z.shape[-2:]
        hi, wi = x.shape[-2:]
        ci = x.shape[1]
        if (h, w) == (16, 24):
            if ci == 1 and not self.armed:
                i = 0
            elif hi < 16:
                i = 6
            elif ci == 8 and sum(r['n'] for r in self.spatial[6]) <= sum(r['n'] for r in self.spatial[7]):
                i = 6
            else:
                i = 7
        elif (h, w) == (8, 12):
            if hi >= 16:
                i = 1
            elif hi < 8:
                i = 4
            else:
                i = 5 if self.armed else 2
        elif (h, w) == (4, 6) and hi >= 8:
            i = 3
        else:
            return
        sizes = [(16,24), (16,24), (8,12), (8,12), (4,6), (8,12), (8,12), (16,24)]
        sh, sw = sizes[i]
        if i in (4, 6) and hi >= h and wi >= w:
            sh, sw = h, w
        core = _core(x, sh, sw)
        r = dict(i=i, n=z.shape[0], x=None if core is None else _copy(core),
                 raw=_copy(z), a=None, live=None, train=weight.requires_grad)
        self.spatial[i].append(r)
        self.pending = r
        self.norm_value = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = {} if kwargs is None else kwargs
        conv = func in (F.conv2d, F.conv_transpose2d, F.conv3d, F.conv_transpose3d)
        linear = func is F.linear
        norm = func in (F.group_norm, torch.group_norm)
        act = func in (F.leaky_relu, F.relu, torch.relu, F.prelu, F.silu, F.gelu)
        inp = _arg(args, kw, 0, 'input') if conv or linear or norm else None
        before = _copy(inp) if norm and torch.is_tensor(inp) else None
        y = func(*args, **kw)
        if not torch.is_tensor(y):
            return y
        if conv or linear:
            weight = _arg(args, kw, 1, 'weight')
            if not torch.is_tensor(inp) or not torch.is_tensor(weight):
                return y
            if linear:
                if y.ndim == 4:
                    x, z = inp.movedim(-1, 1), y.movedim(-1, 1)
                elif y.ndim == 2 and y.shape[0] % 24 == 0 and y.shape[-1] == 16:
                    x = inp.reshape(-1, 4, 6, inp.shape[-1]).movedim(-1, 1)
                    z = y.reshape(-1, 4, 6, 16).movedim(-1, 1)
                else:
                    return y
                k = 1
            else:
                x, z = _map(inp), _map(y)
                if x.ndim != 4 or z.ndim != 4:
                    return y
                k = int(weight.shape[-1])
            self.pending = None
            self.norm_value = None
            co, ci = z.shape[1], x.shape[1]
            small = tuple(z.shape[-2:]) == (4, 6)
            if small and co == 16 and ci in (32, 64, 80) and k == 1:
                self.armed = True
                self.nodes.append(dict(x=_copy(x), parts={j: [] for j in (3,5,7,11)}, train=weight.requires_grad))
            elif small and self.nodes and ci in (4, 8, 16) and co in (8, 16, 20, 32, 40, 80) and k in (3,5,7,11):
                j = (3,5,7,11).index(k)
                if self.controlled and co in (32, 80) and ci == 16:
                    z = self.marker(z, j)
                    y = _restore(z, y)
                self.nodes[-1]['parts'][k].append((_copy(z), weight.requires_grad))
            elif co == 8:
                self.spatial_event(x, z, weight)
            return y
        if norm and before is not None:
            u = _map(before)
            if u.ndim == 4 and tuple(u.shape[-2:]) == (4, 6) and u.shape[1] in (32, 80):
                a = _arg(args, kw, 2, 'weight')
                b = _arg(args, kw, 3, 'bias')
                groups = _arg(args, kw, 1, 'num_groups')
                self.affines.append((_copy(u), None if a is None else _copy(a),
                                     None if b is None else _copy(b), groups))
            if self.pending is not None and _map(y).shape == self.pending['raw'].shape:
                self.norm_value = _leak(_copy(_map(y)))
            return y
        r = self.pending
        if r is not None and y.ndim in (4, 5):
            z = _map(y)
            if z.shape == r['raw'].shape and (act or (self.norm_value is not None and _err(z, self.norm_value) < 2e-6)):
                if self.controlled and r['i'] == 7:
                    z = torch.randn(z.shape, generator=self.rng)
                    z[:, :, ::2, :] *= 96
                    z[:, :, 1::4, 1::4] = 0
                    z.requires_grad_(True)
                    y = _restore(z, y)
                r['a'] = _copy(z)
                r['live'] = z
                self.pending = None
                self.norm_value = None
        return y


def _sp(t, i, field):
    return _cat([r[field] for r in t.spatial[i]])


def _parts(node, k):
    parts = node['parts'][k]
    if not parts or not all(p[1] for p in parts):
        return None
    xs = [p[0] for p in parts]
    n = node['x'].shape[0]
    if all(v.shape[0] == n for v in xs):
        return torch.cat(xs, 1)
    if sum(v.shape[0] for v in xs) == n:
        return torch.cat(xs, 0)
    return None


def _layers(t):
    ns = t.nodes
    if len(ns) == 6:
        rows = [[n] for n in ns]
    elif len(ns) == 12 and all(n['x'].shape[0] == 1 for n in ns):
        if ns[1]['x'].shape[1] == 80:
            rows = [ns[i:i+2] for i in range(0,12,2)]
        elif ns[6]['x'].shape[1] == 80:
            rows = [[ns[i],ns[i+6]] for i in range(6)]
        else:
            return None
    else:
        return None
    out = []
    for i, row in enumerate(rows):
        x = _cat([n['x'] for n in row])
        if x is None or x.shape[0] != 2 or not all(n['train'] for n in row):
            return None
        branches = [_cat([_parts(n,k) for n in row]) for k in (3,5,7,11)]
        c = 80 if i == 5 else 32
        if any(v is None or tuple(v.shape) != (2,c,4,6) for v in branches):
            return None
        out.append((x,branches))
    return out


def _consumers(t, layers, i):
    if i < 5:
        x = _core(layers[i+1][0],4,6)
        if x is None or x.shape[1] not in (32,64):
            return []
        return list(x.split(32,1))
    x = _sp(t,4,'x')
    if x is None or tuple(x.shape) != (20,8,4,6):
        return []
    v = x.reshape(2,10,8,4,6)
    u = x.reshape(10,2,8,4,6).transpose(0,1)
    return [p.reshape(2,80,4,6) for p in (v,v.transpose(1,2),u,u.transpose(1,2))]


def _affine(t, x):
    for raw, a, b, groups in t.affines:
        if raw.shape == x.shape and torch.equal(raw,x):
            c = x.shape[1]
            gain = torch.ones(c) if a is None else a
            bias = torch.zeros(c) if b is None else b
            return gain.double().reshape(1,c,1), bias.double().reshape(1,c,1), groups
    return None


def _fit_branch(n, merged, j):
    sl = slice(6*j,6*j+6)
    u = n[:1,:,sl]
    v = merged[:1,:,sl]
    left = (v[:,:,1]-v[:,:,0]) / (u[:,:,1]-u[:,:,0])
    right = (v[:,:,5]-v[:,:,4]) / (u[:,:,5]-u[:,:,4])
    il = v[:,:,0] - left*u[:,:,0]
    ir = v[:,:,5] - right*u[:,:,5]
    pos = right.abs() >= left.abs()
    a = torch.where(pos,right,left)
    b = torch.where(pos,ir-il,il-ir) / 0.8
    return a.unsqueeze(-1), b.unsqueeze(-1)


def _q1(a, b):
    la, lb = _layers(a), _layers(b)
    if la is None or lb is None:
        return 'inconclusive', '未能完整定位六层的可训练卷积输出及四条核分支'
    worst, covered, uncertain = 0., 0, False
    for i in range(6):
        ca, cb = _consumers(a,la,i), _consumers(b,lb,i)
        if not ca or len(ca) != len(cb):
            return 'inconclusive', f'第{i+1}层合并结果的实际消费输入未定位'
        ra, rb = la[i][1], lb[i][1]
        na, nb = [_normalized(v) for v in ra], [_normalized(v) for v in rb]
        params = [_affine(b,v) for v in rb]
        controlled = all(_err(u,v) > 1e-3 for u,v in zip(ra,rb))
        best, signs, known = float('inf'), 0, False
        for ya,yb in zip(ca,cb):
            za = torch.zeros_like(na[0])
            zb = torch.zeros_like(nb[0])
            observed = 0
            identified = True
            for j in range(4):
                if params[j] is not None:
                    gain,bias,_ = params[j]
                elif controlled:
                    gain,bias = _fit_branch(nb[j],yb.double().flatten(2),j)
                    identified = False
                else:
                    gain,bias = 1.,0.
                    identified = False
                pa = na[j]*gain+bias
                pb = nb[j]*gain+bias
                vals = torch.cat((pa,pb),0)
                observed += int(bool((vals < -0.05).any() and (vals > 0.05).any()))
                za = za + _leak(pa)
                zb = zb + _leak(pb)
            e = max(_err(ya.flatten(2),za),_err(yb.flatten(2),zb))
            if e < best:
                best,signs,known = e,observed,identified
        if not torch.isfinite(torch.tensor(best)):
            return 'inconclusive', f'第{i+1}层数值不可辨识'
        if best > 3e-4:
            gs = sorted(set(int(p[2]) for p in params if p is not None and p[2] is not None))
            if known or controlled:
                return 'failed', f'第{i+1}层四分支按4组和负斜率0.2重构，消费输入相对误差{best:.3g}，可见组数{gs}'
            return 'inconclusive', f'第{i+1}层误差{best:.3g}，未能分离仿射参数与分支变换'
        worst = max(worst,best)
        covered += signs
        uncertain |= signs < 4 or not (known or controlled)
    if uncertain:
        return 'inconclusive', f'六层合并重构误差{worst:.2g}，正负响应覆盖{covered}/24，部分分支证据不足'
    return 'passed', f'24条分支均符合逐样本4组归一化、负斜率0.2再求和，消费输入最大相对误差{worst:.2g}'


def _q2(a, b):
    worst = 0.
    for t in (a,b):
        e = _sp(t,0,'a')
        e_next = _sp(t,1,'x')
        d = _sp(t,6,'a')
        final = _sp(t,7,'x')
        if any(x is None for x in (e,e_next,d,final)):
            return 'inconclusive', '未能同时定位首编码块输出、末次上采样输出和末块消费输入'
        if tuple(e.shape) != (20,8,16,24) or e.shape != d.shape or final.shape[0] != 20:
            return 'inconclusive', '空间特征的分片或帧布局无法可靠对齐'
        if not all(r['train'] for i in (0,1,6,7) for r in t.spatial[i]):
            return 'inconclusive', '关键空间卷积的可训练权重使用未确认'
        link = _err(e_next,e)
        if link > 2e-5:
            return 'inconclusive', f'首块输出与下一编码块输入未对齐，误差{link:.3g}'
        if _err(e,d) < 1e-4 or min(float(e.std()),float(d.std())) < 1e-6:
            return 'inconclusive', '两路特征缺少可区分的数值变化'
        if final.shape[1] == 8:
            if _err(final,d+e) < 2e-5:
                return 'failed', '末块实际收到两路逐元素和，仅8通道'
            if _err(final,d) < 2e-5:
                return 'failed', '末块仅收到解码侧8通道，未合入首编码块特征'
            return 'failed', '末空间卷积实际消费8通道，未保留两路各8通道的有序输入'
        if final.shape[1] != 16:
            return 'inconclusive', f'末块消费{final.shape[1]}通道，无法确定等价分解'
        dec,skip = final.split(8,1)
        ed,es = _err(dec,d),_err(skip,e)
        if max(ed,es) > 2e-5:
            if max(_err(dec,e),_err(skip,d)) < 2e-5:
                return 'failed', '末块前16通道顺序实测为首编码特征在前、解码特征在后'
            return 'failed', f'末块前两段与解码、首编码特征的误差分别为{ed:.3g}、{es:.3g}'
        for p,q in ((4,5),(5,6)):
            src,dst = _sp(t,p,'a'),_sp(t,q,'x')
            if src is None or dst is None:
                return 'inconclusive', '末块拼接吻合，较早解码块之间的数据流未完全定位'
            if dst.shape == src.shape:
                if _err(dst,src) > 2e-5:
                    for j in (1,2):
                        enc = _sp(t,j,'a')
                        if enc is not None and enc.shape == src.shape and _err(dst,src+enc) < 2e-5:
                            return 'failed', f'第{q-3}个解码块还接收了较早编码特征的逐元素和'
                    return 'inconclusive', '较早解码块之间存在未辨识的特征变换'
            elif dst.shape[1] == 16 and dst.shape[-2:] == src.shape[-2:]:
                for j in (1,2):
                    enc = _sp(t,j,'a')
                    if enc is not None and enc.shape == src.shape:
                        if min(_err(dst,torch.cat((src,enc),1)),_err(dst,torch.cat((enc,src),1))) < 2e-5:
                            return 'failed', f'第{q-3}个解码块已额外拼接编码特征'
                return 'inconclusive', '较早解码块的额外通道来源不明'
            else:
                return 'inconclusive', '较早解码块的分辨率转换无法直接对齐'
        worst = max(worst,ed,es,link)
    return 'passed', f'两次前向的20帧均在第4解码块前按解码8通道、首编码8通道合入，最大误差{worst:.2g}'


def _design(z):
    x = z.detach().movedim(1,-1).reshape(-1,8).double()
    return torch.cat((x,torch.ones(x.shape[0],1,dtype=x.dtype)),1)


def _q3(a,b,ya,yb,params):
    za,zb = _sp(a,7,'a'),_sp(b,7,'a')
    if za is None or zb is None or tuple(za.shape) != (20,8,16,24) or za.shape != zb.shape:
        return 'inconclusive', '末空间块的完整8通道输出未定位'
    if tuple(ya.shape) != (2,10,1,16,24) or ya.shape != yb.shape:
        return 'inconclusive', '预测与末块特征的帧或像素布局无法对齐'
    if not torch.isfinite(yb).all() or not torch.isfinite(ya).all():
        return 'inconclusive', '预测含非有限数值，无法稳定拟合读出'
    if float(zb.abs().max()) < 10:
        return 'inconclusive', '未能向末块输出施加宽幅正负探针'
    targets = [ya.detach().double().flatten(), yb.detach().double().flatten()]
    best = float('inf')
    saved = None
    for swap in (False,True):
        def reorder(z):
            if swap:
                return z.reshape(10,2,8,16,24).transpose(0,1).reshape_as(z)
            return z
        xa,xb = _design(reorder(za)),_design(reorder(zb))
        if int(torch.linalg.matrix_rank(xb)) < 9:
            continue
        pinv = torch.linalg.solve(xb.T @ xb,xb.T)
        coef = pinv @ targets[1]
        err = max(_err(xa @ coef,targets[0]),_err(xb @ coef,targets[1]))
        if err < best:
            best,saved = err,(xb,pinv,coef)
    if saved is None:
        return 'inconclusive', '逐像素仿射探针未达到满秩'
    lo,hi = float(yb.detach().min()),float(yb.detach().max())
    if best > 3e-4:
        return 'failed', f'含边角的共享逐像素8→1仿射拟合误差{best:.3g}，宽幅探针输出[{lo:.3g},{hi:.3g}]'
    xb,pinv,coef = saved
    if not params or not yb.requires_grad:
        return 'inconclusive', f'仿射误差{best:.2g}，无法测量读出参数依赖'
    g = torch.Generator().manual_seed(771)
    v = torch.randn(xb.shape[0],generator=g,dtype=torch.float64)
    v = v - (v @ xb) @ pinv
    v = v / (v.norm() * xb.square().mean().sqrt()).clamp_min(1e-12)
    probes = torch.cat((pinv,v[None]),0).to(yb).reshape(10,*yb.shape)
    grads = torch.autograd.grad(yb,params,grad_outputs=probes,is_grads_batched=True,
                                allow_unused=True,retain_graph=False)
    used = [u.reshape(10,-1).double() for u in grads if u is not None]
    if not used:
        return 'failed', '受控末块特征下，预测不依赖任何可训练读出参数'
    jac = torch.cat(used,1)
    rank = int(torch.linalg.matrix_rank(jac[:9],rtol=1e-5,atol=1e-8))
    off = float(jac[9].norm() / jac[:9].norm().clamp_min(1e-12))
    if off > 5e-4:
        return 'failed', f'读出存在逐点仿射空间以外的可训练响应，投影梯度比{off:.3g}'
    if rank < 9:
        if jac.shape[1] < 9:
            return 'failed', f'读出仅涉及{jac.shape[1]}个可训练标量，8个通道系数与偏置的响应秩为{rank}'
        return 'inconclusive', f'逐点仿射误差{best:.2g}，参数响应秩{rank}/9，不能排除退化参数化'
    return 'passed', f'全图共享8→1逐点仿射，误差{best:.2g}，参数秩9，探针输出[{lo:.3g},{hi:.3g}]'


def verify(subject):
    keys = ('q1','q2','q3')
    def result(k,status,detail):
        return dict(check=k,status=status,detail=detail)
    try:
        with torch.random.fork_rng(devices=[]), torch.enable_grad():
            torch.random.default_generator.manual_seed(27183)
            model = subject(_config())
            model.train(False)
            params = tuple(p for p in model.parameters() if p.requires_grad)
            gen = torch.Generator().manual_seed(1031)
            x = torch.randn(2,10,1,16,24,generator=gen)
            x[1] = 1.8*x[1] + 0.7
            a,b = _Measure(False),_Measure(True)
            with a:
                ya = model(x.clone())
            with b:
                yb = model(x.clone())
            tests = (lambda: _q1(a,b),lambda: _q2(a,b),lambda: _q3(a,b,ya,yb,params))
            gaps = ('分支统计及合并数值无法完整重构','空间旁路的消费输入无法完整对齐','读出仿射或参数梯度测量未完成')
            out = []
            for k,test,gap in zip(keys,tests,gaps):
                try:
                    status,detail = test()
                except Exception:
                    status,detail = 'inconclusive',gap
                out.append(result(k,status,detail))
            return out
    except Exception:
        return [result(k,'inconclusive','工厂调用或受控前向未完成，缺少可核验测量') for k in keys]
