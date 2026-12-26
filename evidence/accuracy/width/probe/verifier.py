import math
import torch

nn, F = torch.nn, torch.nn.functional

def verify(subject, config):
    results = []
    phase = 'setup'
    def report(key, ok, msg):
        status = 'inconclusive' if ok is None else ('passed' if ok else 'failed')
        results.append(dict(check=key, status=status, detail=str(msg)[:220]))
    def error(a, b):
        if a.shape != b.shape: return math.inf
        e = ((a.detach().double()-b.detach().double()).abs()/(1+b.detach().double().abs())).amax().item()
        return e if math.isfinite(e) else math.inf
    def check(key, e, msg, reject=True, clear=True, tol=8e-5):
        ok = True if e <= tol and clear else False if e > 5*tol and reject else None
        report(key, ok, f'{msg}, err={e:.3g}' + (', ambiguous or weak signal' if ok is None else ''))
    def audit():
        nonlocal phase
        T,S,D,H,M,L = (config[k] for k in ('seq_len','pred_len','d_model','n_heads','d_ff','e_layers'))
        B,N,d = 3,5,D//H
        phase = 'factory'
        net = subject(config)
        if not isinstance(net, nn.Module):
            report('factory', False, 'factory did not return a torch module'); return
        net.cpu().eval()
        i = torch.arange(B*N, dtype=torch.float32).reshape(B,1,N)
        x = torch.randn(B,T,N)*(1.5+i/6) + (i-7)*0.8
        a, c = 0.75+i/12, 2.7*torch.cos(i+0.3)
        p = torch.tensor([3,0,4,2,1])
        other = x.clone(); other[1:] = 3*torch.randn_like(other[1:])
        dup = x[:,:,:3].clone(); dup[:,:,1] = dup[:,:,0]
        probes = [x,x.clone(),x[:,:,p],x+c,x*a+c,other,dup,x[:,:,:1],x[:,:,:1].expand(-1,-1,N)]
        ys = []
        with torch.no_grad():
            for j,t in enumerate(probes):
                phase = 'forward'+str(j)
                y = net(t.contiguous().clone())
                if not torch.is_tensor(y) or not y.is_floating_point():
                    report('contract',False,f'probe {j}: expected floating tensor'); return
                if y.device.type!='cpu' or y.shape!=(B,S,t.shape[2]) or not torch.isfinite(y).all():
                    report('contract',False,f'probe {j}: shape={tuple(y.shape)}, device={y.device}, finite={bool(torch.isfinite(y).all())}'); return
                ys.append(y.detach().clone())
        phase = 'observations'
        y,again,perm,shift,scale,batch,twins,single,repeated = ys
        report('contract',True,f'{len(ys)} finite CPU predictions, B={B}, S={S}, N=1,3,5')
        check('repeat',error(again,y),'same input and weights in eval')
        check('permutation',error(perm,y[:,:,p]),'permuted variates')
        check('batch',error(batch[:1],y[:1]),'other samples replaced')
        check('shift',error(shift,y+c),'independent history offsets',tol=3e-4)
        check('scale',error(scale,y*a+c),'positive per-series affine change',tol=2e-3)
        check('duplicates',max(error(twins[:,:,0],twins[:,:,1]),error(repeated,single.expand_as(repeated))),'equal histories and repeated singleton')
        n, tape = N, []
        def rows(t):
            if not torch.is_tensor(t): return None
            t = t.detach().double().clone()
            if t.ndim==2 and t.shape[0]==B*n: return t.reshape(B,n,-1)
            if t.ndim!=3: return None
            if t.shape[:2]==(B,n): return t
            if t.shape[:2]==(n,B): return t.transpose(0,1)
            if t.shape[0]==B and t.shape[2]==n: return t.transpose(1,2)
        def linear(u,w,b):
            return u @ w.detach().double().reshape(w.shape[0],-1).T + (0 if b is None else b.detach().double())
        class Trace(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                kw = kwargs or {}; z = func(*args,**kw)
                if func not in (F.linear,F.conv1d,F.layer_norm,torch.layer_norm,F.multi_head_attention_forward): return z
                def arg(k,name,default=None): return args[k] if len(args)>k else kw.get(name,default)
                mha = func==F.multi_head_attention_forward
                raw = z[0] if mha else z
                inp = arg(0,'query' if mha else 'input')
                u,v = rows(inp),rows(raw)
                if u is None or v is None: return z
                aux = None
                if mha:
                    w = arg(5,'in_proj_weight')
                    if w is None or w.shape!=(3*D,D): return z
                    ref = linear(u,w,arg(6,'in_proj_bias'))
                    aux = (arg(11,'out_proj_weight'),arg(12,'out_proj_bias'))
                    kind = 'a'
                elif func in (F.layer_norm,torch.layer_norm):
                    q = u-u.mean(-1,True)
                    ref = q/(q.square().mean(-1,True)+arg(4,'eps',1e-5)).sqrt()
                    w,b = arg(2,'weight'),arg(3,'bias')
                    if w is not None: ref = ref*rows(torch.ones_like(inp)*w)
                    if b is not None: ref = ref+rows(torch.ones_like(inp)*b)
                    kind = 'n'
                else:
                    w,b = arg(1,'weight'),arg(2,'bias')
                    if w is None or w.ndim not in (2,3) or w.numel()!=u.shape[-1]*v.shape[-1]: return z
                    if w.ndim==3 and w.shape[-1]!=1: return z
                    ref,aux,kind = linear(u,w,b),(w,b),'l'
                tape.append((kind,u,v,ref,aux,raw,inp))
                return z
        def trace(t):
            nonlocal n,tape
            n,tape = t.shape[-1],[]
            with Trace(): z = net(t.contiguous().clone().requires_grad_(True))
            return z,tape
        phase = 'trace'
        one,small = trace(x[:,:,:1]); pred,r = trace(x)
        replay = max(error(pred,y),error(one,single))
        check('trace_replay',replay,'instrumented versus ordinary eval',reject=False)
        if replay>4e-4 or not r:
            report('mechanisms',None,f'{len(r)} observable operations, replay error {replay:.3g}'); return
        def sig(e): return (e[1].shape[-1],e[2].shape[-1]) if e[0]=='l' else e[0]
        shapes = list(map(sig,r)); tags = ''.join(e[0] for e in r)
        dense = [error(e[2],e[3]) for e in r if e[0]=='l']
        if dense: check('dense',max(dense),f'{len(dense)} executed shared affine maps')
        else: report('dense',None,'0 exposed dense maps')
        X,Y = x.double().transpose(1,2),y.double().transpose(1,2)
        mu = X.mean(-1,True); xc = X-mu
        stds = [(xc.square().sum(-1,True)/(T-k)).sqrt() for k in (0,1)]
        sigma, normalized = stds[0],False
        if r[0][0]=='l' and r[0][1].shape==X.shape:
            z = r[0][1]; sh = (xc*z).sum(-1,True)/z.square().sum(-1,True).clamp_min(1e-15)
            se = min(error(sh,s) for s in stds)
            ze = error(z,xc/sh.clamp_min(1e-12)); e = max(se,ze)
            normalized = e<8e-4 and bool((sh>0).all())
            if normalized: sigma = sh
            bad = min(error(z,X),error(z,xc))<1e-4 or (ze<1e-4 and se>0.02)
            check('history',e,f'per-series centering={ze:.2g}, std={se:.2g}',bad,tol=8e-4)
        else: report('history',None,'normalized history boundary unavailable')
        end = r[-1]; direct = end[0]=='l' and end[2].shape==Y.shape
        if direct:
            R = end[3]; e = error(Y,mu+sigma*R)
            missing = min(error(Y,R),error(Y,mu+R),error(Y,sigma*R))<2e-4
            check('restore',e,'projection followed by history scale and mean',missing,normalized and R.abs().max().item()>1e-4,tol=3e-4)
            if normalized and e<3e-4 and pred.requires_grad and end[5].requires_grad and end[6].requires_grad:
                target = torch.randn_like(pred)
                grads = torch.autograd.grad((pred-target).square().mean(),(end[5],end[6]),allow_unused=True)
                if all(g is not None for g in grads):
                    g = 2*(rows(pred)-rows(target))*sigma
                    w = end[4][0].detach().double().reshape(S,-1)
                    ge = max(error(rows(grads[0])*pred.numel(),g),error(rows(grads[1])*pred.numel(),g@w))
                    check('mse_vjp',ge,'element-mean MSE derivatives at projection output and input',tol=4e-4)
                else: report('mse_vjp',None,'projection gradient disconnected')
            else: report('mse_vjp',None,'direct differentiable restoration not established')
        else: report('restore',None,'final normalized forecast unavailable')
        spans = []; k = 0
        while k<len(r):
            length = 1 if shapes[k]=='a' else 2 if shapes[k:k+2]==[(D,3*D),(D,D)] else 4 if shapes[k:k+4]==[(D,D)]*4 else 0
            if length: spans.append((k,k+length-1))
            k += max(1,length)
        def attention(log,i,j):
            kind,u,v,qkv,aux = log[i][:5]; m = u.shape[1]
            if kind=='a': packs = [qkv.chunk(3,-1)]
            elif j-i==1: packs = [qkv.chunk(3,-1),qkv.reshape(B,m,H,3,d).unbind(-2),qkv.reshape(B,m,H,d,3).unbind(-1)]
            else: packs = [tuple(e[3] for e in log[i:i+3])]
            if kind!='a': packs = [(t[a],t[b],t[3-a-b]) for t in packs for a in range(3) for b in range(3) if a!=b]
            q,k,vv = [torch.stack(t).reshape(-1,B,m,H,d).transpose(2,3) for t in zip(*packs)]
            s = q@k.transpose(-1,-2)/math.sqrt(d)
            mask = torch.ones(m,m,dtype=torch.bool).triu(1)
            probs = [s.softmax(-1),(s/math.sqrt(H)).softmax(-1),s.softmax(-2),s.masked_fill(mask,-math.inf).softmax(-1),
                     (s.sum(2,True)/math.sqrt(H)).softmax(-1).expand_as(s),(s*math.sqrt(d)).softmax(-1),torch.ones_like(s)/m]
            o = (torch.stack(probs)@vv).transpose(-2,-3).reshape(len(probs),-1,B,m,D)
            actual = v if kind=='a' else log[j][1]
            if kind=='a': o = linear(o,*aux)
            return ((o-actual).abs()/(1+actual.abs())).flatten(2).amax(2)
        full = bool(spans) and spans[0][0]==1 and shapes[0]==(T,D) and shapes[-1]==(D,S)
        local = []; links = []
        for b,(i,j) in enumerate(spans):
            phase = 'block'+str(b+1); key = str(b+1)
            stop = spans[b+1][0] if b+1<len(spans) else len(r)-1
            scores = attention(r,i,j); best = scores[0]
            singleton = list(map(sig,small))==shapes
            if singleton: best = torch.maximum(best,attention(small,i,j)[0])
            e,wrong = best.min().item(),scores[1:].min().item()
            same = max([error(t[1],r[i][1]) for t in r[i:j]] or [0])
            check('attention'+key,max(e,same),f'{H} heads of {d}, alternative={wrong:.2g}, singleton={singleton}',r[i][0]=='a' or wrong<8e-5,wrong>4e-4)
            if b==0 and i==1: links.append(error(r[i][1],r[0][3]))
            if tags[j+1:j+5]!='nlln' or j+4>=stop:
                full = False
                pre = i>0 and r[i-1][0]=='n' and j+1<len(r) and r[j+1][0]=='n'
                if pre and error(r[i][1],r[i-1][2])<8e-5 and error(r[j+1][1],r[i-1][1]+r[j][2])<8e-5:
                    check('residual'+key,error(r[j+1][1],r[i][1]+r[j][2]),'observed pre-normalized attention path')
                else: report('residual'+key,None,f'cannot isolate two post-norm branches, {stop-j-1} intervening ops')
                report('ffn'+key,None,'FFN boundaries not isolated'); continue
            u,f,g,h = r[j+1:j+5]; start,branch = r[i][1],r[j][2]
            widths = (f[2].shape[-1],g[1].shape[-1])
            check('width'+key,float(max(abs(w-M) for w in widths)),f'FFN hidden widths {widths}, required {M}')
            q = f[3]; actual = g[1]
            acts = [q.relu(),q*(1+torch.erf(q/math.sqrt(2)))/2,q*torch.sigmoid(q),q.tanh(),q.sigmoid(),F.gelu(q,approximate='tanh'),F.leaky_relu(q),F.elu(q)]
            ae = min(error(actual,t) for t in acts); identity = error(actual,q)
            fe = max(error(f[1],u[2]),error(f[2],q),error(g[2],g[3]),ae)
            signed = q.min().item() < -0.1 and q.max().item() > 0.1
            check('ffn'+key,fe,f'tokenwise nonlinear map, identity gap={identity:.2g}',signed and identity<8e-5,identity>4e-4 and signed)
            ne = max(error(u[2],u[3]),error(h[2],h[3]))
            check('norm'+key,ne,'two independent feature-axis LayerNorm references')
            re = max(error(u[1],start+branch),error(h[1],u[2]+g[3]))
            gap = min(error(u[1],branch),error(u[1],start),error(h[1],g[3]),error(h[1],u[2]),error(h[1],start+g[3]))
            check('residual'+key,re,f'two post-add inputs, competing gap={gap:.2g}',gap<8e-5 or ae<8e-5,gap>4e-4)
            local.append((j+1,j+4,key)); tail = r[j+5:stop]
            if all(t[0]=='n' for t in tail):
                prev = h[2]
                for t in tail: links.append(error(t[1],prev)); prev = t[2]
                links.append(error(r[stop][1],prev))
            else: full = False
        phase = 'connectivity'
        chain = max(links or [math.inf])
        if full and chain<8e-5:
            report('depth',len(spans)==L,f'{len(spans)} linked executed blocks, required {L}, link error={chain:.2g}')
        else: report('depth',None,f'{len(spans)} attention spans, incomplete path or link error={chain:.2g}')
        if not spans: report('attention',None,'no identifiable executed QKV and output boundary')
        phase = 'intervention'
        handles,forced = [],set()
        def intervene(module,args,out):
            k = len(tape)-1
            if 0<=k<len(r) and r[k][0]=='n' and out.shape==r[k][5].shape:
                t = r[k][5].detach().clone(); t[(0,)*t.ndim] += 2.5
                forced.add(k); return t
        try:
            for module in net.modules():
                if isinstance(module,nn.LayerNorm): handles.append(module.register_forward_hook(intervene))
            if handles: changed,alt = trace(x)
        finally:
            for handle in handles: handle.remove()
        if not forced or list(map(sig,alt))!=shapes:
            report('intervention',None,f'{len(forced)} controlled normalization outputs, no aligned replay'); return
        def locality(name,a,b):
            delta = (a-b).abs().flatten(0,1); own = delta[0].max().item()
            check(name,delta[1:].max().item(),f'one token perturbed, own response={own:.2g}',True,own>4e-4)
        for i,j,key in local:
            if i in forced: locality('ffn_local'+key,alt[j][1],r[j][1])
        if len(r)-2 in forced and direct:
            locality('projection_local',rows(changed),Y)
            if normalized: check('projection_probe',error(rows(changed),mu+sigma*alt[-1][3]),'perturbed final token, independent affine reconstruction',reject=False,tol=3e-4)
    threads = torch.get_num_threads()
    try:
        if threads>2: torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
            torch.default_generator.manual_seed(73191)
            audit()
    except Exception as exc:
        report('exception_'+phase,False if phase=='factory' or phase.startswith('forward') else None,f'{phase}: {str(exc)[:150]}')
    finally:
        if threads>2: torch.set_num_threads(threads)
    return results
