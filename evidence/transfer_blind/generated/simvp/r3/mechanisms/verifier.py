import torch, math
from torch import nn

def verify(subject):
    out = []
    def add(k, ok, d):
        out.append(dict(check=k, status='inconclusive' if ok is None else 'passed' if ok else 'failed', detail=str(d)))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.no_grad():
            torch.default_generator.manual_seed(7319)
            _audit(subject, add)
    except Exception as e:
        add('probe_error', None, '内部观测未完成 '+str(e)[:110])
    finally:
        torch.set_num_threads(threads)
    return out

def _audit(factory, add):
    K = [3,5,7,11]
    cfg = dict(C=1,C_s=8,C_t=32,H=16,N_s=4,N_t=3,T=10,W=24,groups=4,kernels=K.copy())
    v = torch.rand(2,10,1,16,24)
    def gap(a,b):
        return float((a.double()-b.double()).abs().max()/(1+b.double().abs().max())) if a.shape==b.shape else math.inf
    try:
        net = factory(cfg)
        if not isinstance(net,nn.Module): return add('factory',False,'未返回 nn.Module')
        net.train(False)
        altered = v.clone(); altered[1] = torch.rand_like(v[1])
        ys = []
        for u in (v[:1],v,altered,v):
            y = net(u.clone())
            if not torch.is_tensor(y): return add('forward',False,'输出不是张量')
            if y.shape!=u.shape or y.device.type!='cpu' or y.dtype!=torch.float32 or not torch.isfinite(y).all():
                return add('forward',False,f'期望 {tuple(u.shape)} CPU float32，实得 {tuple(y.shape)} {y.device} {y.dtype}，有限={bool(torch.isfinite(y).all())}')
            ys.append(y.clone())
    except Exception as e:
        return add('forward',False,'固定配置或合法输入调用异常 '+str(e)[:110])
    add('forward',True,f'B=1,2，输出 {tuple(ys[1].shape)} CPU float32，最大绝对值 {ys[1].abs().max():.4g}')
    d,r = gap(ys[1][0],ys[2][0]),gap(ys[1],ys[3])
    add('batch',d<2e-4 if r<1e-6 else None,f'仅替换样本1，样本0相对变化 {d:.3g}，重复误差 {r:.3g}')
    Conv,Up = nn.Conv2d,nn.ConvTranspose2d
    def run(x,fix=None):
        M,A,B,H,handles = [],[],[],[],[]
        def hook(m,args,z):
            if not torch.is_tensor(z) or z.ndim!=4: return
            i = len(M); change = fix is not None and i in fix
            if change: z = fix[i].clone()
            M.append(m); A.append(args[0] if args and torch.is_tensor(args[0]) else None)
            B.append(z.detach().clone()); H.append(z)
            if change or isinstance(m,(Conv,Up)): return z.clone()
        try:
            for m in net.modules(): handles.append(m.register_forward_hook(hook))
            return net(x.clone()),A,B,H,M
        finally:
            for h in handles: h.remove()
    def grad(loss,src):
        try: return torch.autograd.grad(loss,src,allow_unused=True,retain_graph=True)
        except (RuntimeError,ValueError): return ()
    def live(g): return g is not None and bool(torch.isfinite(g).all()) and float(g.abs().max())>1e-12
    x = v[:1].clone().requires_grad_(); target = torch.rand_like(x)
    def loss(y): return (y.double()-target).square().sum()/10
    with torch.enable_grad():
        y,A,B,H,M = run(x)
        C = [i for i,m in enumerate(M) if isinstance(m,(Conv,Up)) and A[i] is not None]
        ids = [i for i in C if H[i].requires_grad]
        G = dict(zip([-1]+ids,grad(loss(y),[x]+[H[i] for i in ids])))
    if gap(y,ys[0])>2e-4: return add('trace',None,f'钩子或梯度模式改变输出，误差 {gap(y,ys[0]):.3g}')
    if live(G.get(-1)):
        g = G[-1]; direction = g/g.norm(); pred = float(g.norm())
        fd = [float((loss(net(x+h*direction))-loss(net(x-h*direction)))/(2*h)) for h in (.004,.002)]
        scale = max(abs(fd[1]),pred,1e-5); stable = abs(fd[0]-fd[1])<.025*scale+2e-4
        add('mse_vjp',abs(fd[1]-pred)<.06*scale+5e-4 if stable else None,f'合成逐帧平方和均值，反传 {pred:.5g}，中心差分 {fd[0]:.5g}/{fd[1]:.5g}，稳定={stable}')
    else: add('mse_vjp',None,'输入梯度缺失或为零，无法选择有效方向')
    def conv_error(i):
        m = M[i]; a = A[i].double(); n = a.size(0); g = m.groups
        w = m.weight.detach().double().reshape(g,m.weight.size(0)//g,-1)
        args = (m.kernel_size,m.dilation,m.padding,m.stride)
        if isinstance(m,Up):
            t = torch.einsum('ngis,gik->ngks',a.reshape(n,g,a.size(1)//g,-1),w)
            z = nn.functional.fold(t.flatten(1,2),B[i].shape[-2:],*args)
        else:
            t = nn.functional.unfold(a,*args)
            z = torch.einsum('gok,ngks->ngos',w,t.reshape(n,g,-1,t.size(-1))).reshape_as(B[i])
        if m.bias is not None: z = z+m.bias.detach().double()[None,:,None,None]
        return gap(z,B[i])
    err = {i:conv_error(i) for i in C if type(M[i]) in (Conv,Up) and M[i].padding_mode=='zeros' and not isinstance(M[i].padding,str)}
    mx = max(err.values(),default=0.)
    add('conv_math',mx<2e-4 if err else None,f'展开乘积或折叠累加复算 {len(err)}/{len(C)} 次卷积，最大相对误差 {mx:.3g}')
    T = [i for i in C if A[i].size(0)==1 and isinstance(M[i],Conv)]
    E = [i for i in C if A[i].size(0)==10 and i<min(T,default=0)]
    D = [i for i in C if A[i].size(0)==10 and i>max(T,default=len(M))]
    if not E or not T or not D: return add('boundaries',None,f'可定位的编码、时间、解码卷积数 {len(E)}/{len(T)}/{len(D)}，边界不完整')
    perm = torch.tensor([0,7,2,3,4,5,6,1,8,9]); xp = x[:,perm].clone(); xp[:,3] = torch.rand_like(xp[:,3])
    _,_,bp,_,_ = run(xp); keep = torch.arange(10)!=3
    if torch.equal(A[E[0]],x[0]) and all(B[i].shape==bp[i].shape for i in E):
        d = max(gap(bp[i][keep],B[i][perm][keep]) for i in E)
        signal = max(gap(bp[i][3],B[i][3]) for i in E)
        add('frame_local',d<2e-4 if signal>1e-6 and r<1e-6 else None,f'{len(E)} 层交换帧并改动另一帧，未改帧误差 {d:.3g}，改动响应 {signal:.3g}')
    else: add('frame_local',None,'无法确认逐帧折叠顺序')
    Norm = (nn.GroupNorm,nn.LayerNorm,nn.BatchNorm2d)
    def spatial(name,seq,end,decoder):
        es = []; bad = []; widths = [B[i].size(1) for i in seq]
        for i,j in zip(seq,seq[1:]+[end]):
            ns = [k for k in range(i+1,j) if isinstance(M[k],Norm)]
            ls = [k for k in range(i+1,j) if isinstance(M[k],(nn.LeakyReLU,nn.ReLU))]
            if not ns or not ls:
                z = B[ns[-1] if ns else i]
                if j<len(M) and A[j] is not None and torch.equal(A[j],z) and z.std()>1e-4: bad.append('原值直通')
                if not ns and ls and isinstance(M[ls[0]],nn.LeakyReLU):
                    if gap(B[ls[0]],torch.where(z>=0,z,z*M[ls[0]].negative_slope))<1e-6 and z.std()>1e-4: bad.append('卷积直接激活')
                continue
            n,l = ns[0],ls[0]; m = M[n]
            if n>l or isinstance(m,nn.BatchNorm2d) or isinstance(M[l],nn.ReLU): bad.append('顺序、批归一化或零负斜率'); continue
            if decoder and isinstance(m,nn.LayerNorm): continue
            u = A[n].double(); gn = isinstance(m,nn.GroupNorm)
            if not torch.equal(A[n],B[i]) and not torch.equal(A[n],B[i].movedim(1,-1)): continue
            t = u.reshape(u.size(0),m.num_groups,-1) if gn else u.reshape(-1,math.prod(m.normalized_shape))
            t = t-t.mean(-1,keepdim=True); z = (t/(t.square().mean(-1,keepdim=True)+m.eps).sqrt()).reshape_as(u)
            shape = (1,-1,1,1) if gn else m.normalized_shape
            if m.weight is not None: z = z*m.weight.double().reshape(shape)
            if m.bias is not None: z = z+m.bias.double().reshape(shape)
            e = gap(z,B[n]); z = B[n] if B[n].shape==B[l].shape else B[n].movedim(-1,1)
            if z.shape!=B[l].shape: continue
            slope = M[l].negative_slope
            if slope==0 and z.min()<0: bad.append('负半轴被截断')
            es.append(max(e,gap(torch.where(z>=0,z,z*slope),B[l])))
        full = len(es)==len(seq)>0 and all(isinstance(M[i],Up if decoder else Conv) for i in seq)
        ok = False if bad or max(es,default=0)>3e-4 else (len(seq)==4 and widths[:3]==[8]*3 if full else None)
        add(name,ok,f'宽度 {widths}，复算 {len(es)} 块，最大误差 {max(es,default=0):.3g}，异常 {bad[:2]}，完整定位={full}')
    spatial('encoder',E,T[0],False)
    readout = len(D)>1 and B[D[-1]].size(1)==1 and not any(isinstance(m,Norm) for m in M[D[-1]+1:])
    spatial('decoder',D[:-1] if readout else D,D[-1] if readout else len(M),True)
    P = [i for i,j in zip(T,T[1:]) if M[i].kernel_size==(1,1) and M[j].kernel_size!=(1,1)]
    if not P: return add('translator',None,f'{len(T)} 次时间卷积，无法定位瓶颈')
    Q = P[1:]+[D[0]]
    blocks = [[i for i in T if p<i<q and M[i].kernel_size!=(1,1)] for p,q in zip(P,Q)]
    branches = sum(blocks,[]); sizes = [sorted(M[i].kernel_size for i in b) for b in blocks]
    expected = [(k,k) for k in K]; scales = all(s==expected for s in sizes)
    fixed = {p:torch.randn_like(B[p]).requires_grad_() for p in P}
    with torch.enable_grad():
        w,a,b,h,_ = run(x,fixed); src = list(fixed.values())
        edges = [grad((a[q]*torch.randn_like(a[q])).sum(),src) for q in Q]
        spatial_g = grad(loss(w),[x,src[-1]])
    path = all(len(row)==len(P) and live(row[j]) for j,row in enumerate(edges))
    widths = [A[p].size(1) for p in P]; grid = A[P[0]].shape[-2:]
    depth = len(P)==6 and widths[0]==80 and widths[1:3]==[32,32] and all(A[p].shape[-2:]==grid for p in P)
    add('temporal_depth',depth if path and scales else None,f'瓶颈 {len(P)} 个，输入宽度 {widths}，逐级依赖={path}，网格 {tuple(grid)}')
    common = all(a[i].shape==b[p].shape and gap(a[i],b[p])<2e-5 for p,bs in zip(P,blocks) for i in bs)
    different = any(a[i].shape==a[bs[0]].shape and gap(a[i].flatten().sort().values,a[bs[0]].flatten().sort().values)>1e-4 for bs in blocks for i in bs)
    add('parallel_scales',False if different or (path and common and not scales and all(len(bs)==4 for bs in blocks)) else True if common and scales else None,f'同一瓶颈标记={common}，四核匹配 {sum(s==expected for s in sizes)}/{len(P)}，分支输入分布不同={different}')
    dense = [i for i in branches if i in err and err[i]<2e-4 and int((M[i].weight.abs().flatten(2).amax(2)>1e-7).sum(1).max())>A[i].size(1)//4]
    groups = [M[i].groups for i in branches]
    add('group_support',False if dense else True if groups and all(g==4 for g in groups) and all(i in err for i in branches) else None,f'分组数 {sorted(set(groups))}，实测超过四分之一输入支持的卷积 {len(dense)}/{len(groups)}')
    silent = [i for i in branches if not live(G.get(i))]
    delta = gap(y,run(x,{i:torch.randn_like(B[i]) for i in silent})[0]) if silent else 0.
    disconnected = any(i in G and G[i] is None and any(live(G.get(j)) for j in bs) for bs in blocks for i in bs)
    add('branch_use',True if branches and not silent else False if disconnected and delta<1e-7 else None,f'预测损失有梯度的分支 {len(branches)-len(silent)}/{len(branches)}，替换无信号分支后输出变化 {delta:.3g}')
    u = A[P[0]]; e = next((i for i in range(P[0]-1,E[-1]-1,-1) if B[i].shape==(10,8,*grid)),None)
    t = next((i for i in range(D[0]-1,branches[-1]-1,-1) if B[i].shape==(1,80,*grid)),None)
    if e is not None and t is not None and u.shape==(1,80,*grid) and A[D[0]].shape==B[e].shape:
        z = torch.randn_like(u); z[0,:,0,0] = torch.arange(80)/8
        def mark(z): return run(x,{e:z.reshape_as(B[e]),t:z})[1]
        a0,a1 = mark(torch.zeros_like(z)),mark(z); ref = z.reshape(80,-1)
        forward,back = [(a1[i]-a0[i]).reshape(80,-1) for i in (P[0],D[0])]
        idx = (forward[:,0,None]-ref[None,:,0]).abs().argmin(1)
        pe = gap(forward,ref[idx]); de = gap(back[idx],ref); unique = idx.unique().numel()
        pure = gap(back.flatten().sort().values,ref.flatten().sort().values)<2e-5
        add('time_layout',unique==80 and de<2e-5 if pe<2e-5 and pure else None,f'标记匹配 {unique}/80，合并误差 {pe:.3g}，逆映射误差 {de:.3g}，出口纯重排={pure}')
        support = (M[P[0]].weight.abs().flatten(2).amax(2)>1e-7).sum(1).max().item()
        add('time_mixing',True if pe<2e-5 and unique==80 and support>8 and P[0] in err and err[P[0]]<2e-4 else None,f'首投影单输出最多连接 {support} 个通道，每帧仅8个')
    else: add('time_layout',None,f'入口 {tuple(u.shape)}，可定位编解码标记端点={e is not None}/{t is not None}')
    sf = dict(fixed)
    if t is not None: sf[t] = b[t]
    ds = gap(w,run(xp,sf)[0]); sg = len(spatial_g)==2 and live(spatial_g[1])
    add('spatial_skip',True if ds>2e-5 and sg else False if ds<1e-7 and sg and spatial_g[0] is None and path and live(G.get(-1)) else None,f'固定时间瓶颈及可见出口，换帧响应 {ds:.3g}，末级到预测有梯度={sg}')
    if len(P)==6 and path:
        f = dict(fixed)
        for p in P[:2]: f[p] = -fixed[p]
        a2 = run(x,f)[1]; dt = max(gap(a[q],a2[q]) for q in Q[2:])
        bypass = [edges[j][i] for j in range(2,6) for i in range(min(3,j))]
        links = sum(live(g) for g in bypass)
        add('temporal_skip',True if links and dt>2e-5 else False if all(g is None for g in bypass) and dt<1e-7 else None,f'切断逐级传播，跨层梯度边 {links}，改变前两级后解码入口响应 {dt:.3g}')
    else: add('temporal_skip',None,f'辨认 {len(P)} 级，逐级依赖完整={path}')
