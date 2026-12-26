import math
import torch as t

F = t.nn.functional
PASS, FAIL, INC = 'passed', 'failed', 'inconclusive'

def err(x, y):
    if x.shape != y.shape: return math.inf
    r = float(((x-y).abs().max() / (1+y.abs().max())).detach())
    return r if math.isfinite(r) else math.inf

def linear(x, w, b):
    return x @ w.transpose(0, 1) + (0 if b is None else b)

def trace(net, x, edits=None):
    B, _, N = x.shape
    events, handles, hits = [], [], set()
    def canon(z):
        z = z.detach().clone()
        if z.ndim == 2 and z.shape[0] == B*N: return z.reshape(B,N,-1)
        if z.ndim != 3: return None
        if z.shape[:2] == (B,N): return z
        if z.shape[:2] == (N,B): return z.transpose(0,1)
        if z.shape[::2] == (B,N): return z.transpose(1,2)
    class Tape(t.overrides.TorchFunctionMode):
        def __torch_function__(self, fn, types, args=(), kwargs=None):
            kw = kwargs or {}
            y = fn(*args, **kw)
            if fn not in (F.linear, F.conv1d, F.layer_norm, t.layer_norm, F.multi_head_attention_forward): return y
            def arg(i, name, default=None): return args[i] if len(args)>i else kw.get(name,default)
            u = canon(arg(0,'input'))
            if fn == F.multi_head_attention_forward:
                if len(args)<13 or args[5] is None or u is None: return y
                if any(err(u,canon(a))>1e-6 for a in args[1:3]): return y
                kind, v, w, b, aux, raw = 'M', canon(y[0]), args[5], args[6], args[11:13], y[0]
            else:
                norm = fn in (F.layer_norm,t.layer_norm)
                j = 2 if norm else 1
                w, b = arg(j,'weight'), arg(j+1,'bias')
                if fn == F.conv1d:
                    if w.shape[-1]!=1 or arg(6,'groups',1)!=1: return y
                    w = w[:,:,0]
                kind, v, aux, raw = ('N' if norm else 'P'), canon(y), arg(4,'eps',1e-5), y
            if u is not None and v is not None: events.append((kind,u,v,w,b,aux,raw))
            return y
    def intervene(m, args, y):
        j = len(events)-1
        if j not in edits or j in hits: return None
        z = edits[j]
        if isinstance(m,t.nn.Conv1d): z = z.transpose(1,2)
        elif y.ndim==3 and y.shape[:2]==(N,B): z = z.transpose(0,1)
        if y.numel()==z.numel():
            hits.add(j)
            return z.reshape_as(y).to(y)
    try:
        if edits:
            for m in net.modules():
                if isinstance(m,(t.nn.Linear,t.nn.Conv1d)): handles.append(m.register_forward_hook(intervene))
        with Tape(): y = net(x)
        return y, events, hits
    finally:
        for h in handles: h.remove()

@t.no_grad()
def attention(a, single, D, h):
    d = D//h
    fused = len(a)==1 and a[0][0]=='M'
    def projections(seq):
        parts = seq if fused else seq[:-1]
        if not parts or any(e[1].shape[-1]!=D for e in parts): return None
        if any(err(e[1],parts[0][1])>3e-5 for e in parts): return None
        p = t.cat([linear(e[1],e[3],e[4]) for e in parts],-1)
        return p if p.shape[-1]==3*h*d else None
    p = projections(a)
    if p is None: return INC, 'QKV projections unresolved'
    B,N,_ = p.shape
    p1 = projections(single) if single and len(single)==len(a) else None
    dims = {'q':3,'h':h,'d':d}
    scores = {}
    for order in (['qhd'] if fused else ['qhd','hqd','hdq','qdh','dqh','dhq']):
        def unpack(r):
            n = r.shape[1]
            # [B,n,3D] -> [B,n,axes...] -> [3,B,h,n,d]
            z = r.reshape(B,n,*(dims[c] for c in order))
            return z.permute(2+order.index('q'),0,2+order.index('h'),1,2+order.index('d'))
        z = unpack(p)
        z1 = unpack(p1) if p1 is not None else None
        if z.shape!=(3,B,h,N,d): continue
        for i,j,k in ([(0,1,2)] if fused else [(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)]):
            q,key,v = z[i],z[j],z[k]
            dot = q @ key.transpose(-1,-2)
            if dot.shape!=(B,h,N,N): continue
            s = dot/math.sqrt(d)
            mask = t.ones(N,N,dtype=t.bool).triu(1)
            forms = {'key':s.softmax(-1),'sqrtD':(dot/math.sqrt(D)).softmax(-1),
                     'axis':s.softmax(-2),'head':s.softmax(1),'unscaled':dot.softmax(-1),
                     'joint':(dot.sum(1,keepdim=True)/math.sqrt(D)).softmax(-1),
                     'causal':s.masked_fill(mask,-math.inf).softmax(-1),'uniform':t.ones_like(s)/N}
            for flip in ([False] if fused else [False,True]):
                def compare(o,e):
                    n = o.shape[2]
                    if o.shape!=(B,h,n,d): return math.inf
                    if fused:
                        joined = o.transpose(1,2).reshape(B,n,D)
                        return err(linear(joined,*e[5]),e[2])
                    if e[1].shape!=(B,n,D): return math.inf
                    observed = e[1].reshape(B,n,d,h).permute(0,3,1,2) if flip else e[1].reshape(B,n,h,d).permute(0,2,1,3)
                    return err(o,observed)
                one = compare(z1[k],single[-1]) if z1 is not None else 0.
                for name,w in forms.items():
                    r = max(one,compare(w@v,a[-1]))
                    scores[name] = min(scores.get(name,math.inf),r)
    good = scores.pop('key',math.inf)
    bad = min(scores,key=scores.get)
    alt = scores[bad]
    status = PASS if good<3e-5 and alt>2e-4 else FAIL if good>2e-4 and alt<3e-5 else INC
    return status, f'h={h}, d={d}, N={N}, key={good:.3g}, {bad}={alt:.3g}, singleton={p1 is not None}'

def verify(subject, config):
    out = []
    def put(name,status,detail): out.append(dict(check=name,status=status,detail=detail))
    def test(name,r,why,tol=3e-5,evidence=True):
        state = PASS if r<=tol else FAIL if evidence and r>6*tol else INC
        put(name,state,f'{why}, error={r:.3g}')
    old = t.get_num_threads()
    phase = 'factory'
    try:
        t.set_num_threads(1)
        with t.random.fork_rng(devices=[]), t.inference_mode(False), t.enable_grad():
            t.default_generator.manual_seed(7319)
            T,S,D,W,h,L = (config[k] for k in ('seq_len','pred_len','d_model','d_ff','n_heads','e_layers'))
            net = subject(config)
            if not isinstance(net,t.nn.Module):
                put('factory',FAIL,'factory did not return a torch module')
                return out
            net.cpu().eval()
            B,N = 2,3
            phase = 'contract'
            a = t.arange(B*N,dtype=t.float32).reshape(B,1,N)
            x = t.randn(B,T,N)*(2+a*.7)+a*1.9-4
            change = x.clone()
            change[0,:,2] = x[0,:,0]
            shift,scale = (a-2)*1.3, .7+a*.31
            v = t.randn_like(x)
            c = x-x.mean(1,True)
            v = v-v.mean(1,True)-c*(c*v).sum(1,True)/c.square().sum(1,True)
            step = .002
            inputs = [x,x.clone(),x[:,:,[2,0,1]],x+shift,x*scale+shift,change,t.cat((x,x[:,:,:2]),2),x[:,:,:1],x+step*v,x-step*v]
            ys = []
            for z in inputs:
                y = net(z.clone())
                if not t.is_tensor(y) or not y.is_floating_point() or y.shape!=(B,S,z.shape[2]) or not t.isfinite(y).all():
                    put('contract',FAIL,f'N={z.shape[2]}, expected finite floating [B,{S},N], got {tuple(y.shape) if t.is_tensor(y) else "non-tensor"}')
                    return out
                ys.append(y.detach().clone())
            y = ys[0]
            put('contract',PASS,f'{len(ys)} finite forwards, N=1,3,5, D={D}, FF={W}')
            test('repeat',err(ys[1],y),'fixed eval weights')
            test('permutation',err(ys[2],y[:,:,[2,0,1]]),'variable permutation')
            test('isolation',max(err(ys[5][1],y[1]),err(ys[5][0,:,0],ys[5][0,:,2])),'batch isolation and equal histories')
            test('translation',err(ys[3],y+shift),'independent history offsets',1e-4)
            test('scale',err(ys[4],y*scale+shift),'positive affine transformation',1e-3,False)
            phase = 'trace'
            xg = x.clone().requires_grad_()
            yg,ops,_ = trace(net,xg)
            _,small,_ = trace(net,inputs[7].clone())
            _,changed,_ = trace(net,change.clone())
            if err(yg,y)>5e-5 or not ops:
                put('trace',INC,f'{len(ops)} events, replay error={err(yg,y):.3g}')
                return out
            try:
                dy = (ys[-2]-ys[-1])/(2*step)
                target = y-dy
                live = [e[6] for e in ops if e[6].requires_grad]
                g = t.autograd.grad((yg-target).square().mean(),[xg]+live,allow_unused=True)
                active = sum(q is not None and bool(t.isfinite(q).all()) and bool(q.abs().max()>0) for q in g[1:])
                put('participation',PASS if active==len(ops) else INC,f'{active}/{len(ops)} traced outputs have nonzero MSE derivatives')
                ref = float(2*dy.square().mean())
                curvature = float((ys[-2]+ys[-1]-2*y).norm()/(ys[-2]-ys[-1]).norm().clamp_min(1e-8))
                if g[0] is None or ref<1e-8: put('mse_gradient',INC,f'tangent signal={ref:.3g}, unavailable or degenerate')
                else:
                    actual = float((g[0]*v).sum())
                    test('mse_gradient',abs(actual-ref)/ref,f'VJP={actual:.4g}, central={ref:.4g}, curvature={curvature:.2g}',.015,curvature<.04)
            except Exception as ex: put('mse_gradient',INC,'derivative unavailable '+str(ex)[:80])
            phase = 'mechanisms'
            with t.no_grad():
                E,P = ops[0],ops[-1]
                dense = [e for e in ops if e[0]=='P' and e[3].ndim==2 and e[3].shape==(e[2].shape[-1],e[1].shape[-1])]
                if dense: test('shared_affines',max(err(linear(e[1],e[3],e[4]),e[2]) for e in dense),f'{len(dense)} executed tokenwise maps')
                if E[0]==P[0]=='P' and E[1].shape==(B,N,T) and P[2].shape==(B,N,S):
                    mu = x.mean(1,True)
                    history = []
                    for correction in (0,1):
                        sd = (c.square().sum(1,True)/(T-correction)).sqrt()
                        history.append(max(err(E[1],(c/sd).transpose(1,2)),err(y,mu+sd*P[2].transpose(1,2))))
                    test('history',min(history),f'joint normalize/restore, population={history[0]:.3g}, sample={history[1]:.3g}',5e-4)
                    if changed and changed[0][2].shape==E[2].shape:
                        u = changed[0][2]
                        test('embedding_locality',max(err(u[:,:2],E[2][:,:2]),err(u[0,0],u[0,2])),'one changed history and duplicate token')
                else: put('history',INC,f'{len(ops)} events, normalization boundaries unresolved')
                ids = [i for i,e in enumerate(ops) if e[0]=='N' and e[1].shape==(B,N,D)]
                perm = t.randperm(B*N*W)
                def scramble(z): return z.reshape(-1)[perm].reshape(B,N,W)
                edits = {i:scramble(e[2]) for i,e in enumerate(ops) if e[0]=='P' and e[1].shape[-1]==D and e[2].shape==(B,N,W)}
                try: _,trial,hits = trace(net,x.clone(),edits)
                except Exception: trial,hits = [],set()
                def norm(e,u):
                    r = u-u.mean(-1,True)
                    r = r/(r.square().mean(-1,True)+e[5]).sqrt()
                    if e[3] is not None: r = r*e[3]
                    if e[4] is not None: r = r+e[4]
                    return max(err(e[1],u),err(e[2],r))
                start,H,done = 1,E[2],0
                for layer in range(L):
                    tag = str(layer+1)
                    if len(ids)<2*layer+2:
                        put('block'+tag,INC,f'{len(ids)} observable feature normalizations')
                        break
                    i,j = ids[2*layer:2*layer+2]
                    A,G = ops[start:i],ops[i+1:j]
                    U,V = ops[i],ops[j]
                    if not A or not G:
                        pre = not A and bool(G) and err(U[1],H)<3e-5 and err(G[0][1],U[2])<3e-5 and err(V[1],H+G[-1][2])<3e-5
                        put('order'+tag,FAIL if pre else INC,f'branch counts={len(A)},{len(G)}, pre-norm match={pre}')
                        break
                    try:
                        one = small[start:i] if len(small)==len(ops) else []
                        put('attention'+tag,*attention(A,one,D,h))
                    except Exception as ex: put('attention'+tag,INC,'layout unresolved '+str(ex)[:70])
                    if len(G)==2 and all(e[0]=='P' for e in G) and G[0][2].shape==G[1][1].shape:
                        p,q = G[0][2],G[1][1]
                        width = p.shape[-1]
                        if width!=W: put('ffn'+tag,FAIL,f'executed expansion={width}, configured={W}')
                        else:
                            known = min(err(fn(p),q) for fn in (F.relu,F.gelu,F.silu,t.tanh,t.sigmoid))
                            r = err(trial[i+2][1],scramble(q)) if i+1 in hits and len(trial)==len(ops) else math.inf
                            centered = p-p.mean()
                            slope = (centered*(q-q.mean())).sum()/centered.square().sum().clamp_min(1e-12)
                            bend = err(q,q.mean()+slope*centered)
                            varied = bool(p.min()<-.2 and p.max()>.2)
                            state = FAIL if r<3e-5 and bend<1e-6 and varied else PASS if min(r,known)<3e-5 and bend>1e-4 else INC
                            if math.isfinite(r) and r>2e-4 and known>2e-4: state = FAIL
                            put('ffn'+tag,state,f'width={width}, shuffle={r:.3g}, activation={known:.3g}, nonlinearity={bend:.3g}')
                    else: put('ffn'+tag,INC,f'{len(G)} branch events, affine boundaries unresolved')
                    links = max(err(H,A[0][1]),err(U[2],G[0][1]))
                    residual = max(norm(U,H+A[-1][2]),norm(V,U[2]+G[-1][2]))
                    test('postnorm'+tag,max(links,residual),f'links={links:.3g}, two residual feature norms={residual:.3g}',5e-5,links<3e-5)
                    start,H,done = j+1,V[2],done+1
                while start<len(ops)-1 and ops[start][0]=='N':
                    if norm(ops[start],H)>5e-5: break
                    H,start = ops[start][2],start+1
                direct = start==len(ops)-1 and P[0]=='P' and err(H,P[1])<5e-5
                state = PASS if direct and done==L else FAIL if direct and 0<done<L else INC
                put('depth_projection',state,f'{done}/{L} blocks linked, final projection input match={direct}')
    except Exception as ex:
        put(phase+'_error',FAIL if phase in ('factory','contract') else INC,phase+' unavailable '+str(ex)[:110])
    finally:
        t.set_num_threads(old)
    return out or [dict(check='observation',status=INC,detail='No usable observations')]
