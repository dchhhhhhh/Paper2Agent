import torch, math

def verify(subject):
    nn, rows = torch.nn, []
    def put(k, ok, msg):
        rows.append(dict(check=k, status='inconclusive' if ok is None else 'passed' if ok else 'failed', detail=msg))
    def err(a, b):
        if a.shape != b.shape: return math.inf
        d = (a.detach()-b.detach()).abs()/(1+b.detach().abs())
        return float(d.nan_to_num(nan=math.inf).max())
    def test(k, d, msg, tol=5e-5, hard=True):
        ok = True if d <= tol else False if hard and d > 3*tol else None
        put(k, ok, f'{msg}，最大缩放误差={d:.3g}，容差={tol:.2g}' + ('，证据不足' if ok is None else ''))
    def dense(m, h, d):
        ps = list(m.parameters())
        w = next(p for p in ps if p.ndim >= 2 and p.shape[:2] == (d,h.shape[-1]) and p.numel() == d*h.shape[-1])
        b = next((p.detach() for p in ps if p.shape == (d,)), 0.)
        return h @ w.detach().reshape(d,-1).T + b
    def attention(z, target, proj=None, probe=False):
        layouts = [z.reshape(2,3,3,2,16).unbind(2)]
        if proj is None and not probe:
            layouts += [z.reshape(2,3,2,3,16).unbind(3), z.reshape(2,3,3,16,2).transpose(3,4).unbind(2)]
        best = math.inf
        for parts in layouts:
            orders = [(0,1)] if proj is not None else [(i,j) for i in range(3) for j in range(3) if i != j]
            for i,j in orders:
                q,k,v = (parts[t].transpose(1,2) for t in (i,j,3-i-j))
                s = (q @ k.transpose(-1,-2))/math.sqrt(q.shape[-1])
                w = (s-s.amax(-1,True)).exp()
                r = ((w/w.sum(-1,True)) @ v).transpose(1,2)
                u = r.flatten(2)
                if proj is not None: e = err(target,dense(proj,u,32))
                elif probe: e = err(target.sort(-1).values,u.sort(-1).values)
                else: e = min(err(target,u),err(target,r.transpose(2,3).flatten(2)))
                best = min(best,e)
        return best
    threads, stage = torch.get_num_threads(), 'factory'
    try:
        with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
            if threads > 1: torch.set_num_threads(1)
            torch.default_generator.manual_seed(1729)
            cfg = dict(d_ff=64,d_model=32,dropout=.1,e_layers=2,label_len=48,n_heads=2,pred_len=96,seq_len=96)
            net = subject(cfg)
            if not isinstance(net,nn.Module):
                put('factory',False,'工厂未返回 torch.nn.Module'); return rows
            net.eval()
            t = torch.arange(96.).reshape(1,96,1); j = torch.arange(6.).reshape(2,1,3)
            x = (torch.randn(2,96,3)+torch.sin(t*(.07+.041*j)))*(3+j)+3*j-8
            x[:,0,:] += 12
            a,c = 1.2+.4*j, 9-3*j
            r = x.clone(); r[0,:48,0] = r[0,:48,0].flip(0)
            b = x.clone(); b[1] = torch.randn_like(b[1])*6+11
            perm = [2,0,1]; ys = []
            probes = [x,x,x[:,:,perm],a*x+c,b,r,x[:,:,:1],x.repeat(1,1,2),torch.ones_like(x)*3]
            with torch.no_grad():
                for i,u in enumerate(probes):
                    stage = 'forward'+str(i); v = net(u.contiguous().clone())
                    if not torch.is_tensor(v) or v.shape != u.shape or not v.is_floating_point() or v.device.type != 'cpu' or not torch.isfinite(v).all():
                        desc = f'{tuple(v.shape)} {v.dtype} 非有限数={int((~torch.isfinite(v)).sum())}' if torch.is_tensor(v) else '非张量'
                        put(stage,False,f'要求 CPU 浮点 {tuple(u.shape)}，实测 {desc}'); return rows
                    ys.append(v.detach().clone())
            put('contract',True,'同一实例完成9次前向，N=1,3,6，含常量序列，形状及有限性正确')
            y = ys[0]
            test('repeat',err(ys[1],y),'eval 重复前向')
            test('permutation',err(ys[2],y[:,:,perm]),'变量置换等变')
            test('affine',err(ys[3],a*y+c),'逐样本逐变量正尺度和平移',8e-4)
            test('batch',err(ys[4][0],y[0]),'替换第二个样本后的第一项')
            test('replication',err(ys[7],y.repeat(1,1,2)),'完整复制变量集合后的注意力不变性')
            for k,sl in [('early',slice(0,1)),('interaction',slice(1,3))]:
                d = float((ys[5][0,:,sl]-y[0,:,sl]).abs().max())
                put(k,True if d>1e-4 else None,f'仅倒序第一列前48步，所测预测最大变化={d:.3g}' + ('，可能存在退化权重' if d<=1e-4 else ''))
            stage = 'trace'
            def trace(inp, edits=None):
                B,_,N = inp.shape; events=[]; handles=[]; edits=edits or {}
                def token(v):
                    if not torch.is_tensor(v): return None
                    if v.ndim==2 and v.shape[0]==B*N: return v.reshape(B,N,-1)
                    if v.ndim!=3: return None
                    if v.shape[:2]==(B,N): return v
                    if v.shape[:2]==(N,B): return v.transpose(0,1)
                    if v.shape[0]==B and v.shape[2]==N: return v.transpose(1,2)
                def hook(m,args,kw,out):
                    u = token(args[0] if args else next(iter(kw.values()),None))
                    raw = out[0] if isinstance(out,tuple) else out; v = token(raw)
                    if u is None or v is None: return
                    i = len(events)
                    if i in edits:
                        raw = torch.empty_like(raw,memory_format=torch.contiguous_format)
                        v = token(raw); v.copy_(edits[i])
                    events.append((m,u.detach().clone(),v.detach().clone()))
                    if i in edits: return (raw,)+out[1:] if isinstance(out,tuple) else raw
                try:
                    for m in net.modules():
                        if isinstance(m,(nn.Linear,nn.Conv1d,nn.LayerNorm,nn.MultiheadAttention)):
                            handles.append(m.register_forward_hook(hook,with_kwargs=True))
                    out = net(inp.contiguous().clone().requires_grad_(True))
                    return out,events
                finally:
                    for h in handles: h.remove()
            def signature(E):
                return ['A' if isinstance(m,nn.MultiheadAttention) else 'L' if isinstance(m,nn.LayerNorm) else (u.shape[-1],v.shape[-1]) for m,u,v in E]
            out,E = trace(x); S = signature(E)
            if not S:
                put('trace',None,'可辨识的张量运算为0，无法定位内部边界'); return rows
            test('trace_agreement',err(out,y),f'带钩子前向与公开输出，记录{len(E)}次运算',1e-4,False)
            mu = x.mean(1,True); scales = [x.std(1,unbiased=f,keepdim=True) for f in (False,True)]
            stem = isinstance(S[0],tuple) and S[0][0]==96
            read = isinstance(S[-1],tuple) and S[-1][1]==96
            if stem:
                m,h,v = E[0]; dz = [err(h,((x-mu)/s).transpose(1,2)) for s in scales]
                test('history',min(dz),'逐列96步标准化及转置，兼容两种方差除数',8e-4)
                test('embedding',err(v,dense(m,h,v.shape[-1])),f'逐 token 共享历史投影 96→{v.shape[-1]}')
            else: put('history',None,f'首个可见运算为{S[0]}，未定位完整历史入口')
            att = {}; edits = {}; square = (32,32)
            for i,k in enumerate(S):
                if i<=max(att,default=-1): continue
                if k=='A': att[i]=i
                elif S[i:i+2]==[(32,96),square]: att[i+1]=i
                elif S[i:i+4]==[square]*4: att[i+3]=i
            ff = [i for i in range(len(S)-2) if S[i]=='L' and i+1 not in att.values() and isinstance(S[i+1],tuple) and S[i+1][0]==32 and S[i+2]==(S[i+1][1],32)]
            if att:
                first = min(att.values()); _,single = trace(x[:,:,:1]); _,early = trace(r)
                if signature(single)==S==signature(early):
                    h = E[first][1]
                    d = max(err(single[first][1],h[:,:1]),err(early[first][1][:,1:],h[:,1:]))
                    test('token_local',d,'注意力前同列单独嵌入及未改列独立性')
                    q = err(early[first][1][0,0],h[0,0])
                    put('token_order',True if q>1e-5 else None,f'保持统计量和后48步，首个 token 变化={q:.3g}')
                else: put('token_local',None,'改变变量数后执行路径不同，无法配对')
            else: put('attention',None,f'{len(S)}次运算中未定位可重建的 QKV 边界')
            z = torch.tensor([[.2,-.45,.85],[-.65,.35,.9]])[:,:,None].repeat(1,1,96)
            z[1,:,0] += torch.tensor([2.,-1.,3.])
            for end,start in att.items():
                if end>start: edits.update(zip(range(start,end),z.chunk(end-start,-1)))
            for i in ff:
                u = E[i][2]; v = torch.randn(32)
                edits[i] = torch.stack([u[1,2],u[1,2],u[0,0],0*v,v,2*v]).reshape(2,3,32)
            marker = torch.rand(3,96); marker[0].zero_(); marker[1].fill_(1)
            marker = torch.stack([marker,marker.flip(0)])
            if read: edits[len(S)-1] = marker
            stage = 'intervention'; yc,C = trace(x,edits)
            if signature(C)!=S:
                put('intervention',None,f'干预前后事件数 {len(E)}/{len(C)}，边界无法配对'); return rows
            stage = 'attention_probe'
            for n,(end,start) in enumerate(att.items(),1):
                k = str(n); m = E[start][0]
                if start==end:
                    d = max(attention(dense(m,T[start][1],96),T[end][2],m) for T in (E,C)); p=d
                else:
                    qkv = torch.cat([dense(E[i][0],E[start][1],E[i][2].shape[-1]) for i in range(start,end)],-1)
                    d = attention(qkv,E[end][1]); p = attention(z,C[end][1],probe=True)
                test('attention'+k,max(d,p),f'双头逐查询 softmax(QKᵀ/4)V，原始={d:.2g}，复核={p:.2g}',8e-5,start==end or p>2.4e-4)
                i = end+1
                if S[i:i+1]==['L']:
                    test('att_residual'+k,max(err(T[i][1],T[start][1]+T[end][2]) for T in (E,C)),'注意力残差进入后置归一化')
                elif i<len(E):
                    d = err(E[i][1],E[start][1]+E[end][2])
                    put('att_residual'+k,False if d<1e-6 and i+1<len(E) and S[i]==(32,64) else None,f'未见归一化边界，下一运算与原始残差和误差={d:.3g}')
            stage = 'norm_probe'; ln = []
            for i,(m,h,v) in enumerate(E):
                if S[i]!='L' or h.shape[-1]!=32: continue
                ps = [p.detach().flatten() for p in m.parameters()]
                if any(p.numel()!=32 for p in ps): continue
                g = ps[0] if ps else 1.; b0 = ps[1] if len(ps)>1 else 0.
                u = h-h.mean(-1,True); var = u.square().mean(-1,True)
                den = (u*g).square().sum(-1,True)/(v-b0).square().sum(-1,True).clamp_min(1e-12)
                eps = (den-var).median().clamp_min(0)
                ln.append(err(v,u*g/(var+eps).clamp_min(1e-12).sqrt()+b0))
            if ln: test('feature_norm',max(ln),f'{len(ln)}次逐 token 32维归一化，分别拟合公共稳定项',2e-4)
            else: put('feature_norm',None,'可独立复核的归一化为0次')
            stage = 'ffn_probe'
            if not ff: put('ffn',None,'未定位归一化后成对的升维和降维运算')
            for n,i in enumerate(ff,1):
                k=str(n); width=S[i+1][1]; f=C[i+2][2]
                d=err(f[0],E[i+2][2][[1,1,0],[2,2,0]])
                curve=float((f[1,0]+f[1,2]-2*f[1,1]).abs().max())
                same=max(err(T[i+1][2],T[i+2][1]) for T in (E,C))
                put('ff_width'+k,width==64,f'实际执行 32→{width}→32')
                test('ff_shared'+k,d,'复制及跨样本重排相同 token 后的 FFN 输出')
                linear = same<1e-7 and float(C[i+1][2].min())<-.1 and float(C[i+1][2].max())>.1
                put('ff_curve'+k,True if curve>2e-5 else False if linear else None,f'等距三点二阶差={curve:.3g}，两投影间恒等误差={same:.3g}')
                if S[i+3:i+4]==['L']:
                    d=max(max(err(T[i+1][1],T[i][2]),err(T[i+3][1],T[i][2]+T[i+2][2])) for T in (E,C))
                    test('ff_residual'+k,d,'归一化输出进入 FFN，残差和进入第二次归一化')
                else: put('ff_residual'+k,None,'未定位第二个归一化边界')
            full=[i for i in ff if i-1 in att and S[i+3:i+4]==['L']]
            linked = len(full)==len(att)==len(ff) and bool(full)
            if linked:
                links=[(i+3,att[j-1]) for i,j in zip(full,full[1:])]
                if links: test('recurrence',max(err(T[a][2],T[b][1]) for a,b in links for T in (E,C)),'前块输出进入后块注意力')
                linked = stem and read and att[full[0]-1]==1 and all(b==a+1 for a,b in links) and all(t=='L' for t in S[full[-1]+4:-1])
                if linked:
                    d=max(err(E[0][2],E[1][1]),err(E[-2][2],E[-1][1]))
                    linked = d<1e-4
            put('depth',len(full)==2 if linked else None,f'完整块={len(full)}，注意力={len(att)}，FFN={len(ff)}，首尾及层间边界可定位={bool(linked)}')
            stage='readout_probe'
            if not read:
                put('readout',None,f'末个可见运算为{S[-1]}，未定位96维读出'); return rows
            m,h,v=E[-1]; pred=dense(m,h,96).transpose(1,2)
            ds=[max(err(out,mu+s*pred),err(yc,mu+s*marker.transpose(1,2))) for s in scales]
            s=scales[ds.index(min(ds))]; recovered=((yc.detach()-mu)/s).transpose(1,2)
            tie=err(recovered[0],recovered[1].flip(0)); flat=err(recovered[0,:2],marker[0,:2])
            test('readout',min(ds),f'共享投影、时间转置、零/一/随机读出及尺度恢复，重复标记误差={tie:.2g}',8e-4,tie>.0024 or flat<8e-4 or err(out,mu+s*pred)<8e-4)
            stage='mse_probe'
            w=next((p for p in m.parameters() if p.ndim>=2 and p.shape[:2]==(96,h.shape[-1]) and p.requires_grad),None)
            target=x.roll(17,1); loss=(out-target).square().mean()
            grad=torch.autograd.grad(loss,w,allow_unused=True)[0] if w is not None and loss.requires_grad else None
            if grad is None or min(ds)>8e-4:
                put('mse_gradient',None,f'合成 MSE={float(loss.detach()):.4g}，读出梯度不可用或尺度路径未确认')
            else:
                dy=(2*(out.detach()-target)*s/out.numel()).transpose(1,2).reshape(-1,96)
                ref=dy.T @ h.reshape(6,-1)
                test('mse_gradient',err(grad.reshape_as(ref),ref),'逐元素平均 MSE 对读出权重的解析梯度',2e-4)
    except Exception as exc:
        put(stage,False if stage=='factory' or stage.startswith('forward') else None,'该阶段未完成，'+str(exc)[:120])
    finally:
        if threads>1: torch.set_num_threads(threads)
    return rows
