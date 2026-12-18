import torch

N = torch.nn
F = N.functional
C, D = N.Conv2d, N.ConvTranspose2d
GN, LN, LR = N.GroupNorm, N.LayerNorm, N.LeakyReLU

def verify(subject):
    results = []
    def add(name, ok, detail):
        status = 'inconclusive' if ok is None else ('passed' if ok else 'failed')
        results.append(dict(check=name, status=status, detail=str(detail)[:240]))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
            torch.default_generator.manual_seed(73129)
            audit(subject, add)
    except Exception as exc:
        add('observation', None, 'Probe unavailable after %d checks: %s' % (len(results), str(exc)[:140]))
    finally:
        torch.set_num_threads(threads)
    return results

def gap(u, v):
    if u.shape != v.shape: return float('inf')
    u, v = u.detach().double(), v.detach().double()
    return float((u-v).abs().max()) / max(1., float(v.abs().max()))

def audit(subject, add):
    cfg = dict(C=1, C_s=8, C_t=32, H=16, W=24, T=10, N_s=4, N_t=3,
               groups=4, kernels=[3,5,7,11])
    x = torch.rand(2,10,1,16,24)
    for k in range(20): x.reshape(20,16,24)[k,(3*k+1)%16,(7*k+2)%24] += 1
    xp = x.clone(); xp[0,[2,7]] = x[0,[7,2]]
    try:
        net = subject(cfg)
        if not isinstance(net, N.Module): return add('factory', False, 'Expected one torch.nn.Module')
        net.eval()
        with torch.no_grad():
            ys = [net(t.clone()) for t in (x, x[:1], xp)]
        for z,t in zip(ys,(x,x[:1],xp)):
            if not isinstance(z,torch.Tensor): return add('forward',False,'Non-tensor prediction for B=%d'%len(t))
            if z.shape != t.shape or z.dtype != torch.float32 or z.device.type != 'cpu' or not torch.isfinite(z).all():
                return add('forward',False,f'B={len(t)}, shape={tuple(z.shape)}, dtype={z.dtype}, device={z.device}, finite={bool(torch.isfinite(z).all())}')
    except Exception as exc:
        return add('forward',False,'Factory/eval/public forward failed: '+str(exc)[:160])
    add('forward',True,'B=1,2 finite CPU float32 predictions, TCHW=(10,1,16,24)')
    e, f = gap(ys[0][1],ys[2][1]), gap(ys[0][:1],ys[1])
    add('sample_isolation',e<2e-5 and f<5e-4,f'Other-sample swap error={e:.3g}, singleton error={f:.3g}')
    kinds = (C,D,GN,LN,LR,N.ReLU,N.GELU,N.SiLU,N.BatchNorm2d,N.Upsample)
    def trace(t, edits=None):
        m,a,o,handles = [],[],[],[]
        def capture(layer,args,z):
            if not isinstance(z,torch.Tensor) or not args or not isinstance(args[0],torch.Tensor): return
            if not isinstance(layer,kinds) and not (z.ndim==4 and z.shape[:2]==(2,80)): return
            i=len(m); m.append(layer); a.append(args[0]); o.append(z)
            return edits[i](z) if edits and i in edits else z.clone()
        try:
            for layer in net.modules(): handles.append(layer.register_forward_hook(capture))
            y=net(t.clone())
            return m,a,o,y
        finally:
            for h in handles: h.remove()
    x.requires_grad_(); m,a,o,y=trace(x)
    if gap(y,ys[0])>2e-5: return add('trace',None,'Hooks or replay changed prediction by %.3g'%gap(y,ys[0]))
    conv=[i for i,v in enumerate(m) if isinstance(v,(C,D)) and a[i].ndim==4]
    temporal=[i for i in conv if a[i].shape[0]==2]
    add('trace',True if conv else None,f'{len(conv)} convolution calls, {len(temporal)} at batch width 2, replay error={gap(y,ys[0]):.2g}')
    target=torch.rand_like(y)
    def loss(v): return (v.double()-target.double()).square().sum()/20
    L=loss(y); ids=[i for i in conv if o[i].requires_grad]; g={}; dx=None
    if L.requires_grad:
        gs=torch.autograd.grad(L,[x]+[o[i] for i in ids],allow_unused=True,retain_graph=True)
        dx=gs[0]; g=dict(zip(ids,gs[1:]))
    def live(i): return g.get(i) is not None and float(g[i].abs().max())>1e-12
    if dx is not None and torch.isfinite(dx).all() and dx.abs().max()>1e-10:
        v=dx/dx.abs().max(); slope=float((dx.double()*v).sum())
        with torch.no_grad():
            fd=[float((loss(net(x+h*v))-loss(net(x-h*v)))/(2*h)) for h in (1e-3,3e-4)]
        er=min(abs(slope-b) for b in fd)/max(abs(slope),1e-8)
        add('mse_direction',True if er<.04 else None,f'External frame-sum MSE={float(L.detach()):.5g}, VJP={slope:.5g}, FD={fd[0]:.5g},{fd[1]:.5g}, rel={er:.3g}')
    else: add('mse_direction',None,'External MSE=%.5g, no usable input gradient'%float(L.detach()))
    # Independent block-matrix convolution and its transpose, including local loss VJPs.
    errs,ders,up=[],[],[]
    for i in conv:
        b=m[i]
        if b.padding_mode!='zeros' or isinstance(b.padding,str): continue
        u=a[i].detach().double().requires_grad_(); n=len(u); groups=b.groups
        w=b.weight.detach().double().reshape(groups,b.weight.shape[0]//groups,-1)
        kw=dict(kernel_size=b.kernel_size,stride=b.stride,padding=b.padding,dilation=b.dilation)
        try:
            if isinstance(b,D):
                q=w.transpose(1,2)@u.reshape(n,groups,w.shape[1],-1)
                r=F.fold(q.flatten(1,2),o[i].shape[-2:],**kw)
            else:
                q=F.unfold(u,**kw); r=(w@q.reshape(n,groups,w.shape[2],-1)).reshape_as(o[i])
            if b.bias is not None: r=r+b.bias.detach().double()[None,:,None,None]
            errs.append(gap(o[i],r))
            if isinstance(b,D) and any(s>1 for s in b.stride): up.append(errs[-1])
            if live(i) and a[i].requires_grad:
                actual=torch.autograd.grad(o[i],a[i],g[i],retain_graph=True,allow_unused=True)[0]
                ref=torch.autograd.grad(r,u,g[i].double())[0]
                if actual is not None: ders.append(gap(actual,ref))
        except (RuntimeError,ValueError): continue
    for name,values in [('linear_equations',errs),('local_loss_vjp',ders),('upsampling_adjoint',up)]:
        add(name,max(values)<8e-5 if values else None,f'{len(values)} comparable calls, max scaled error={max(values,default=0):.3g}' if values else '0 compatible observable calls')
    if not temporal: return add('translator',None,'No exposed 2-sample spatial convolution boundary')
    enc=[i for i in conv if i<temporal[0] and len(a[i])==20]
    dec=[i for i in conv if i>temporal[-1] and len(a[i])==20]
    if dec and isinstance(m[dec[-1]],C) and o[dec[-1]].shape[1]==1 and (dec[-1]+1==len(m) or not isinstance(m[dec[-1]+1],(GN,LN))): dec=dec[:-1]
    for name,seq in [('encoder',enc),('decoder',dec)]:
        ne=[]; bad=0; widths=[o[i].shape[1] for i in seq]
        for i in seq:
            j=i+1
            if j>=len(m): continue
            if isinstance(m[j],N.BatchNorm2d) and gap(a[j],o[i])<1e-6: bad+=1
            if not isinstance(m[j],(GN,LN)) or j+1>=len(m): continue
            b=m[j]; u=a[j].detach().double()
            if gap(u,o[i])>1e-5 and gap(u,o[i].permute(0,2,3,1))>1e-5: continue
            if isinstance(b,LN) and name=='decoder': continue
            q=u.reshape(len(u),b.num_groups,-1) if isinstance(b,GN) else u.reshape(-1,b.normalized_shape.numel() if isinstance(b.normalized_shape,torch.Size) else int(torch.tensor(b.normalized_shape).prod()))
            r=((q-q.mean(-1,keepdim=True))/torch.sqrt(q.var(-1,unbiased=False,keepdim=True)+b.eps)).reshape_as(u)
            for p,mul in ((b.weight,True),(b.bias,False)):
                if p is not None:
                    h=p.detach().double().reshape(1,-1,1,1) if isinstance(b,GN) else p.detach().double()
                    r=r*h if mul else r+h
            act=m[j+1]
            if isinstance(act,LR):
                ne.append(max(gap(o[j],r),gap(o[j+1],torch.where(r>=0,r,r*act.negative_slope))))
                if act.negative_slope==0 and r.min() < -1e-4: bad+=1
            elif isinstance(act,(N.ReLU,N.GELU,N.SiLU)) and r.min() < -1e-4: bad+=1
        ok=False if bad or max(ne,default=0)>1e-4 else (True if len(ne)==len(seq)==4 and widths[:3]==[8]*3 else None)
        if len(seq)==len(ne)==4 and widths[:3]!=[8]*3 and all(live(i) for i in seq): ok=False
        add(name+'_blocks',ok,f'Widths={widths}, verified norm/LeakyReLU chains={len(ne)}, incompatible ops={bad}, max error={max(ne,default=0):.3g}')
    if enc:
        with torch.no_grad():
            _,_,sw,_=trace(xp); t=x.detach().clone(); t[0,3]=torch.rand_like(t[0,3]); _,_,one,_=trace(t)
        e=max(gap(o[i].sort(0).values,sw[i].sort(0).values) for i in enc)
        leak=max(float((o[i].detach()-one[i]).abs().flatten(1).amax(1).topk(2).values[1]) for i in enc)
        add('frame_locality',e<5e-5 and leak<1e-4,f'{len(enc)} stages, permutation multiset error={e:.3g}, second changed row={leak:.3g}')
    if dec:
        def disturb(z):
            q=torch.zeros_like(z); q[0]=torch.randn_like(q[0]); return z+q
        with torch.no_grad(): dy=(trace(x,{dec[0]:disturb})[-1]-ys[0]).abs().reshape(20,-1).amax(1)
        count=int((dy>2e-5).sum()); add('decoder_locality',count==1 if count else None,f'One decoder row disturbed, {count} prediction frames changed, peak={float(dy.max()):.3g}')
    p=[i for i,j in zip(temporal,temporal[1:]) if m[i].kernel_size==(1,1) and m[j].kernel_size!=(1,1)]
    if not p: return add('inception',None,f'{len(temporal)} temporal convolutions, no identifiable pointwise-to-branch boundary')
    branches=[[j for j in temporal if i<j<end and m[j].kernel_size!=(1,1)] for i,end in zip(p,p[1:]+[len(m)])]
    flat=[j for group in branches for j in group]; widths=[a[i].shape[1] for i in p]
    shared=all(group and all(gap(a[j],o[i])<2e-5 for j in group) for i,group in zip(p,branches))
    ks=[sorted(m[j].kernel_size for j in group) for group in branches]
    scales=all(k==[(3,3),(5,5),(7,7),(11,11)] for k in ks)
    active=sum(live(i) for i in flat); complete=shared and active==len(flat) and all(live(i) for i in p)
    tail=[i for i in range(flat[-1],dec[0] if dec else len(m)) if o[i].ndim==4 and o[i].shape[:2]==(2,80)] if flat else []
    depth=len(p)==6 and widths[0]==80 and widths[1:3]==[32,32]
    add('translator_depth',depth if complete and tail and scales else None,f'{len(p)} executed bottlenecks, input widths={widths}, exposed 80-channel exit={bool(tail)}')
    add('branch_scales',scales if complete and all(len(k)==4 for k in ks) else None,f'{len(ks)} stages, {sum(k==[(3,3),(5,5),(7,7),(11,11)] for k in ks)} match four configured scales, branch counts={[len(k) for k in ks]}')
    missing=[i for i in flat if not live(i)]
    if missing and active:
        with torch.no_grad(): influence=gap(trace(x,{i:lambda z:z+torch.randn_like(z) for i in missing})[-1],ys[0])
    else: influence=None
    add('branch_use',True if flat and not missing else (False if influence==0 and all(g.get(i) is None for i in missing) else None),f'{active}/{len(flat)} nonzero loss VJPs, inactive-branch intervention error={influence}')
    def pulse(z):
        q=torch.zeros_like(z); q[0,0,0,0]=1; return q
    def tags(z): return torch.arange(z.numel(),dtype=z.dtype).reshape_as(z)/z.numel()
    edits={i:pulse for i in p}; entry=enc[-1]+2 if enc else -1
    tagged=0<=entry<len(m) and isinstance(m[entry],LR)
    if tagged: edits[entry]=tags
    if tail: edits[tail[-1]]=tags
    with torch.no_grad(): _,aa,oo,_=trace(x,edits)
    def packing(u,v):
        if u.shape[:2]!=(20,8) or v.shape[:2]!=(2,80) or u.shape[2:]!=v.shape[2:]: return None
        return min(gap(q.reshape_as(v).sort(1).values,v.sort(1).values) for q in (u.reshape(2,10,*u.shape[1:]),u.reshape(10,2,*u.shape[1:]).transpose(0,1)))
    for name,e in [('time_fold',packing(tags(o[entry]),aa[p[0]]) if tagged else None),('time_restore',packing(aa[dec[0]],tags(o[tail[-1]])) if dec and tail else None)]:
        add(name,True if e is not None and e<1e-6 else None,f'Per-sample 80-channel marker error={e}, allowing channel permutations')
    observed=0; cross=0; matched=0; serial=False
    for i,group in zip(p,branches):
        for j in group:
            if gap(aa[j],pulse(o[i]))>1e-6:
                for h in group:
                    if h>=j or not a[j].requires_grad or not o[h].requires_grad: continue
                    t=torch.autograd.grad(a[j].square().sum(),o[h],allow_unused=True,retain_graph=True)[0]
                    if t is not None and t.abs().max()>1e-9: serial=True
                continue
            matched+=1; d=(oo[j][0]-oo[j][1]).abs().flatten(1).amax(1)
            if d.max()>1e-7:
                observed+=1; cross+=int(int((d>1e-6).sum())>len(d)//4)
    add('parallel_input',False if serial else (True if shared and matched==len(flat) and flat else None),f'{matched}/{len(flat)} read controlled bottleneck pulses, interbranch dependency={serial}')
    add('group_isolation',False if cross else (True if observed==len(flat) and observed else None),f'{observed} nonzero impulse responses, {cross} spread beyond a quarter of output channels')
    if widths[0]==80 and m[p[0]].groups==1:
        w=m[p[0]].weight.detach().flatten(1); support=int((w.abs()>1e-7).sum(1).max())
        r=torch.einsum('oi,bihw->bohw',w,aa[p[0]])
        if m[p[0]].bias is not None: r=r+m[p[0]].bias.detach()[None,:,None,None]
        e=gap(oo[p[0]],r); add('joint_projection',e<5e-5 if support>8 and r.shape==oo[p[0]].shape else None,f'Max input support={support}/80, marker projection error={e:.3g}')
    def bypass(name,src,bar,sinks):
        if not src or not sinks: return add(name,None,'0 identifiable source or destination tensors')
        change={i:lambda z:z+.3*torch.randn_like(z) for i in src}
        change[bar]=lambda z:o[bar].detach().clone().requires_grad_()
        _,u,v,yc=trace(x,change)
        reach=gap(v[bar],o[bar]); response=max(gap(u[j],a[j]) for j in sinks); out=gap(yc,y)
        disconnected=False
        if yc.requires_grad and all(v[i].requires_grad and live(i) for i in src):
            disconnected=all(t is None for t in torch.autograd.grad(yc.sum(),[v[i] for i in src],allow_unused=True))
        ok=True if response>1e-5 and out>1e-6 else (False if reach>1e-4 and response==0 and out==0 and disconnected else None)
        add(name,ok,f'Clamped deep path, pre-clamp change={reach:.3g}, decoder input={response:.3g}, prediction={out:.3g}, disconnected={disconnected}')
    bypass('spatial_skip',enc[:3],p[0],dec)
    if len(p)==6: bypass('temporal_skip',p[:2],p[2],p[3:]+dec[:1])
    else: add('temporal_skip',None,f'{len(p)} bottlenecks, cannot locate both three-stage sides reliably')
