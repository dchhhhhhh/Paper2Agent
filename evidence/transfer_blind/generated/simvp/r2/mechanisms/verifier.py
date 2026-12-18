import math, torch
from torch import nn
F = nn.functional
C,D,G,L,A = F.conv2d,F.conv_transpose2d,F.group_norm,F.layer_norm,F.leaky_relu

def peak(x):
    return float(x.detach().abs().max()) if x is not None and x.numel() else 0.
def gap(a,b):
    if a.shape != b.shape: return math.inf
    v = peak(a-b)/(1+peak(b))
    return v if math.isfinite(v) else math.inf

class Trace(torch.overrides.TorchFunctionMode):
    def __init__(self,fix):
        self.fix,self.f,self.x,self.y,self.arg,self.blocks = fix,[],[],[],[],[]
    def mark(self,m,args,y):
        if torch.is_tensor(y) and y.ndim==4 and y.shape[0]==2:
            self.blocks.append((len(self.f),y.detach().clone()))
    def __torch_function__(self,f,types,args=(),kwargs=None):
        kw = kwargs or {}
        if f not in (C,D,G,L,A,F.batch_norm,F.relu,F.gelu,F.silu,F.interpolate):
            return f(*args,**kw)
        get = lambda j,n,d=None: args[j] if j<len(args) else kw.get(n,d)
        x = get(0,'input')
        if f in (A,F.relu,F.silu): x=x.detach().clone()
        y = f(*args,**kw)
        i = len(self.f)
        if i in self.fix: y=self.fix[i].detach().clone().requires_grad_(True)
        self.f.append(f); self.x.append(x); self.y.append(y); self.arg.append(get)
        return y.clone()

def reference(t,i):
    f,x,y,a = t.f[i],t.x[i].detach().double(),t.y[i],t.arg[i]
    if f==A:
        return gap(y,torch.where(x>=0,x,x*a(1,'negative_slope',.01)))
    if f in (G,L):
        n = a(1,'num_groups' if f==G else 'normalized_shape')
        size = x.numel()//(x.shape[0]*n) if f==G else math.prod(n)
        u=x.reshape(-1,size); u=u-u.mean(1,keepdim=True)
        v=(u/torch.sqrt(u.square().mean(1,keepdim=True)+a(4,'eps',1e-5))).reshape_as(x)
        w,b=a(2,'weight'),a(3,'bias')
        def affine(q): return q.detach().double().reshape(1,-1,1,1) if f==G else q.detach().double()
        if w is not None: v=v*affine(w)
        if b is not None: v=v+affine(b)
    else:
        w=a(1,'weight').detach().double(); b=a(2,'bias'); k=w.shape[-2:]
        s,p,g,d=a(3,'stride',1),a(4,'padding',0),a(6,'groups',1),a(5 if f==C else 7,'dilation',1)
        if p=='valid': p=0
        if p=='same':
            ds=(d,d) if isinstance(d,int) else d
            p=tuple((r-1)*h//2 for r,h in zip(k,ds))
            if any((r-1)*h%2 for r,h in zip(k,ds)): return None
        n,ci=x.shape[:2]; co=y.shape[1]
        if f==C:
            u=F.unfold(x,k,d,p,s).reshape(n,g,-1,y.shape[-2]*y.shape[-1])
            v=(w.reshape(g,co//g,-1)@u).reshape_as(y)
        else:
            u=w.reshape(g,ci//g,-1).transpose(1,2)@x.reshape(n,g,ci//g,-1)
            v=F.fold(u.reshape(n,-1,u.shape[-1]),y.shape[-2:],k,d,p,s)
        if b is not None: v=v+b.detach().double().reshape(1,-1,1,1)
    return gap(y,v)

def verify(subject):
    rows=[]; old=torch.get_num_threads()
    def check(name,ok,detail):
        rows.append(dict(check=name,status='inconclusive' if ok is None else ('passed' if ok else 'failed'),detail=str(detail)))
    def run():
        cfg=dict(C=1,C_s=8,C_t=32,H=16,N_s=4,N_t=3,T=10,W=24,groups=4,kernels=[3,5,7,11])
        x=torch.rand(2,10,1,16,24,dtype=torch.float32,device='cpu')
        x[1,:9]=x[0,1:].clone(); x.requires_grad_()
        try:
            m=subject(cfg)
            if not isinstance(m,nn.Module): return check('factory',False,'Factory did not return nn.Module')
            m.train(False); base=[]
            with torch.no_grad():
                for n in (1,2):
                    z=m(x[:n].detach().clone())
                    if not torch.is_tensor(z): return check('public',False,f'B={n}, non-tensor output')
                    if z.shape!=x[:n].shape or z.dtype!=torch.float32 or z.device.type!='cpu' or not torch.isfinite(z).all():
                        return check('public',False,f'B={n}, shape={tuple(z.shape)}, {z.dtype}, {z.device}, finite={bool(torch.isfinite(z).all())}')
                    base.append(z.clone())
        except Exception as e: return check('public',False,'Fixed-config factory/eval forward failed: '+str(e)[:120])
        check('public',True,f'B=1,2 finite CPU float32, shape={tuple(base[1].shape)}, max={peak(base[1]):.4g}')
        b=gap(base[0],base[1][:1]); check('batch_independence',b<5e-4,f'Same sequence alone vs paired, relative max={b:.3g}')
        def trace(u,fix=None):
            t=Trace(fix or {}); handles=[]
            try:
                for mod in m.modules(): handles.append(mod.register_forward_hook(t.mark))
                with t: z=m(u)
                return t,z
            finally:
                for h in handles: h.remove()
        t,y=trace(x); drift=gap(y,base[1])
        if drift>5e-4: return check('trace',None,f'Instrumented forward changed output by {drift:.3g}')
        def vjp(z,src):
            return torch.autograd.grad(z,src,torch.randn_like(z),allow_unused=True,retain_graph=True)
        try:
            target=torch.rand_like(y)
            def loss(z): return (z.double()-target).square().sum()/20
            gx=torch.autograd.grad(loss(y),x,allow_unused=True,retain_graph=True)[0]
            v=gx.detach() if peak(gx)>0 else torch.randn_like(x); v=v/v.norm()
            ad=float((gx*v).sum()) if gx is not None else 0.
            with torch.no_grad(): fd=[float((loss(m(x+h*v))-loss(m(x-h*v)))/(2*h)) for h in (.012,.003)]
            scale=max(abs(ad),abs(fd[1]),.01); err=abs(ad-fd[1])/scale; stable=abs(fd[1]-fd[0])/scale
            ok=None if gx is None or scale==.01 else (True if err<.06 else False if err>.2 and stable<.025 else None)
            check('mse_derivative',ok,f'External frame-sum mean, AD={ad:.5g}, FD={fd[0]:.5g},{fd[1]:.5g}, relative gap={err:.3g}')
        except Exception as e: check('mse_derivative',None,'Input derivative unavailable: '+str(e)[:80])
        f,X,Y=t.f,t.x,t.y; conv=[i for i,q in enumerate(f) if q in (C,D) and X[i].ndim==4]
        errors=[]; skipped=0
        for i,q in enumerate(f):
            if q not in (C,D,G,L,A): continue
            try:
                e=reference(t,i)
                if e is not None: errors.append((e,i))
                else: skipped+=1
            except Exception: skipped+=1
        worst,at=max(errors,default=(0.,-1))
        check('operator_equations',worst<3e-4 if errors else None,f'Unfold/fold, centered variance and piecewise activation, checked={len(errors)}, unavailable={skipped}, max={worst:.3g} at op {at}')
        temporal=[i for i in conv if X[i].shape[0]==2 and f[i]==C]
        kernel=lambda i: tuple(t.arg[i](1,'weight').shape[-2:])
        P=[i for i,j in zip(temporal,temporal[1:]) if kernel(i)==(1,1) and kernel(j)!=(1,1)]
        if not P: return check('translator',None,f'Observed {len(conv)} convolutions, no identifiable batch-preserving bottleneck sequence')
        K=[[j for j in temporal if p<j<end and kernel(j)!=(1,1)] for p,end in zip(P,P[1:]+[len(f)])]
        B=[j for ks in K for j in ks]; n=len(P)
        enc=[i for i in conv if i<P[0] and X[i].shape[0]==20]
        dec=[i for i in conv if i>B[-1] and X[i].shape[0]==20]
        stages=[]
        for name,seq in [('encoder',enc),('decoder',dec)]:
            blocks=[i for i in seq if i+2<len(f) and f[i+1] in (G,L) and f[i+2]==A and gap(Y[i],X[i+1])<2e-5 and gap(Y[i+1],X[i+2])<2e-5]
            stages.append(blocks); bad=any(i+2<len(f) and gap(Y[i],X[i+1])<2e-5 and (f[i+1]==F.batch_norm or (f[i+1] in (G,L) and f[i+2] in (F.relu,F.gelu,F.silu))) for i in seq[:4])
            bad |= any(t.arg[i+2](1,'negative_slope',.01)==0 and float(X[i+2].min())<0 for i in blocks)
            trans=sum(f[i]==D for i in blocks); visible=len(blocks)==4 and (name=='encoder' or trans>0)
            ok=False if bad or len(blocks)>4 else (True if visible else None)
            check(name+'_blocks',ok,f'Conv→norm→LeakyReLU={len(blocks)}, transposed={trans}, explicit incompatible norm/activation={bad}')
        E,R=stages; u=X[P[0]]
        if E and gap(X[E[0]],x.flatten(0,1))<1e-5 and Y[E[-1]+2].shape[1]==8:
            z=Y[E[-1]+2].reshape(2,10,8,*Y[E[-1]+2].shape[-2:])
            eq=gap(z[0,1:],z[1,:9]); signal=peak(z[0,1:]-z[0,:9])
            check('shared_frames',eq<1e-4 if signal>1e-6 else None,f'9 repeated frames shifted across samples, discrepancy={eq:.3g}, contrast={signal:.3g}')
            if u.shape==(2,80,*z.shape[-2:]):
                probe=torch.randn_like(u[:1,:1]); planes=lambda a:(a.reshape_as(u)*probe).sum((-2,-1)).sort(1).values
                e=gap(planes(z),planes(u)); check('time_packing',e<2e-4 if signal>1e-6 else None,f'80 spatial signatures up to channel permutation, gap={e:.3g}')
            else: check('time_packing',None,f'Encoder {tuple(z.shape)}, first observed projection {tuple(u.shape)}, direct reshape unavailable')
        else: check('shared_frames',None,f'Cannot align frame ordering, observed encoder blocks={len(E)}')
        if dec and X[dec[0]].shape[1]==8 and u.shape[1]==80 and X[dec[0]].numel()==u.numel():
            candidates=[a for j,a in t.blocks if B[-1]<j<=dec[0] and a.shape==u.shape]
            sig=torch.randn_like(u[:1,:1]); signature=lambda a:(a.reshape_as(u)*sig).sum((-2,-1)).sort(1).values
            e=min((gap(signature(a),signature(X[dec[0]])) for a in candidates),default=math.inf)
            check('time_unpacking',True if e<2e-4 else None,f'Candidate 80-channel exits={len(candidates)}, best decoder signature gap={e:.3g}')
        try:
            g=vjp(Y[P[0]][0],[x])[0]; h=g.abs().flatten(2).amax(2); active=int((h[0]>1e-8).sum())
            check('time_mixing',False if peak(h[1])>1e-5 else True if active>1 else None,f'First projection VJP touches {active}/10 frames, other-sample max={peak(h[1]):.3g}')
            if dec:
                g=vjp(y[0,0],[X[dec[0]]])[0]; count=int((g.abs().flatten(1).amax(1)>1e-7).sum())
                check('decoder_frame_locality',count==1 if count else None,f'One output frame touches {count}/20 decoder input rows')
        except Exception as e: check('local_vjp',None,'Local derivative unavailable: '+str(e)[:75])
        fix={p:torch.randn_like(Y[p]) for p in P}
        for i,p in enumerate(P):
            a=fix[p]; a[0]=a[1].clone(); a[0,(i%4)*a.shape[1]//4,a.shape[2]//2,a.shape[3]//2]+=1
        r,ry=trace(x,fix)
        if r.f!=f or not torch.isfinite(ry).all(): return check('interventions',None,'Execution sequence changed or intervention was nonfinite')
        shared=max(gap(r.x[j],r.y[p]) for p,ks in zip(P,K) for j in ks)
        scales=[sorted(kernel(j) for j in ks) for ks in K]; expected=[(k,k) for k in (3,5,7,11)]
        multi=all(s==expected for s in scales); clear=all(len(s)>=2 for s in scales) and shared<1e-5
        check('parallel_scales',multi if clear else None,f'{sum(s==expected for s in scales)}/{n} complete kernel sets, controlled shared-input gap={shared:.3g}')
        fans=[]; groups=[]
        for j in B:
            a=r.y[j]; fans.append(float(((a[0]-a[1]).abs().flatten(1).amax(1)>2e-6).sum())/a.shape[1]); groups.append(r.arg[j](6,'groups',1))
        ok=False if shared<1e-5 and max(fans)>.25001 else True if shared<1e-5 and min(fans)>0 and all(g==4 for g in groups) else None
        check('group_sparsity',ok,f'Paired bottleneck impulses, {len(B)} branches, groups={sorted(set(groups))}, responding output fraction={min(fans):.3g}..{max(fans):.3g}')
        widths=[X[p].shape[1] for p in P]; witnesses=[any(Bs[-1]<j<=end and a.shape[1]==32 for j,a in t.blocks) or X[end].shape[1]==32 for Bs,end in zip(K,P[1:])]
        check('translator_width',True if widths[0]==80 and witnesses and all(witnesses) else None,f'Projection input widths={widths}, observed 32-channel intermediate stages={sum(witnesses)}/{n-1}')
        src=[r.y[i] for i in P+B]+[r.y[enc[0]] if enc else x]
        sinks=[r.x[p] for p in P[1:]]+[ry]
        J=[vjp(z,src) for z in sinks]; main=[peak(row[i]) for i,row in enumerate(J)]
        live=min(main)>1e-10
        check('serial_depth',n==6 if clear and live else None,f'Independent bottleneck cuts, serial stages={n}, minimum next-stage VJP={min(main):.3g}, expected 3+3')
        dead=[j for i,ks in enumerate(K) for j in ks if J[i][n+B.index(j)] is None]
        active=sum(peak(J[i][n+B.index(j)])>1e-10 for i,ks in enumerate(K) for j in ks)
        delta=0.
        if dead: delta=gap(trace(x,{j:torch.randn_like(Y[j]) for j in dead})[1],y)
        ok=True if active==len(B) and live else False if dead and delta<1e-7 and live else None
        check('branch_influence',ok,f'Local VJP active={active}/{len(B)}, disconnected={len(dead)}, replacing disconnected branches changed output by {delta:.3g}')
        if enc:
            alt=dict(fix); alt[enc[0]]=torch.randn_like(Y[enc[0]])
            _,sy=trace(x,alt); ds=gap(sy,ry); gs=J[-1][-1]
            ok=True if ds>1e-6 and peak(gs)>1e-10 else False if live and gs is None and ds<1e-7 else None
            check('spatial_skip',ok,f'All temporal projections fixed, encoder intervention delta={ds:.3g}, bypass VJP={peak(gs):.3g}, disconnected={gs is None}')
        if n==6:
            alt=dict(fix)
            for p in P[:2]: alt[p]=torch.randn_like(Y[p])
            q,qy=trace(x,alt); dt=max([gap(q.x[p],r.x[p]) for p in P[3:]]+[gap(qy,ry)])
            paths=[J[j-1][i] for j in range(3,7) for i in range(min(3,j-1))]
            gt=max(map(peak,paths)); absent=all(g is None for g in paths)
            ok=True if gt>1e-10 and dt>1e-6 else False if live and absent and dt<1e-7 else None
            check('temporal_skip',ok,f'Deep projections fixed, shallow intervention delta={dt:.3g}, nonadjacent VJP={gt:.3g}, disconnected={absent}')
        else: check('temporal_skip',None,f'Cannot align the 3+3 split with {n} observed stages')
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]),torch.inference_mode(False),torch.enable_grad():
            torch.random.set_rng_state(torch.Generator(device='cpu').manual_seed(41729).get_state()); run()
    except Exception as e: check('probe_availability',None,f'Completed {len(rows)} checks, further observation unavailable: '+str(e)[:110])
    finally: torch.set_num_threads(old)
    return rows
