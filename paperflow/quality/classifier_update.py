"""One preconditioned update of a fixed classifier, chosen only within training data."""
from __future__ import annotations

import hashlib
import numpy as np
import torch
from torch.nn import functional as F

from ..training import check

GRID = (0.,.0625,.125,.25,.5,1.,2.)
SEED = 20261227


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def separate(labels,*,classes=100,count=500,fit=400):
    check(0<fit<count and labels.dtype==np.int64 and labels.shape==(classes*count,)
          and labels.min()==0 and labels.max()==classes-1
          and np.all(np.bincount(labels)==count),"Expected balanced training labels")
    g = np.random.default_rng(SEED)
    ids = np.stack([g.permutation(np.flatnonzero(labels==c)) for c in range(classes)])
    a,b = (np.sort(part.reshape(-1)).astype("<i8") for part in (ids[:,:fit],ids[:,fit:]))
    check(np.array_equal(np.sort(np.r_[a,b]),np.arange(len(labels))),"Training partitions overlap")
    return a,b


def formula(student,teacher,y,temp,alpha,beta):
    """An analytic alternative to the generated two KL divergences and their backward pass."""
    rows = torch.arange(len(y))
    off = ~F.one_hot(y,student.shape[1]).bool()
    def probs(logits):
        centered = logits/temp
        target = centered[rows,y]
        others = centered[off].view(len(y),-1)
        # Binary odds of the labelled class against all other classes.
        odds = target-torch.logsumexp(others,dim=1)
        return torch.stack((F.logsigmoid(odds),F.logsigmoid(-odds)),1),others.log_softmax(1)
    bp,lp = probs(student)
    bq,lq = probs(teacher)
    binary = (bq.exp()*(bq-bp)).sum(1).mean()*temp**2
    other = (lq.exp()*(lq-lp)).sum(1).mean()*temp**2
    ce = student.softmax(dim=1)
    ce[rows,y] -= 1
    g = ce.clone()
    target_grad = alpha*temp*(bp[:,0].exp()-bq[:,0].exp())
    g[rows,y] += target_grad
    non_target = beta*temp*(lp.exp()-lq.exp())-target_grad[:,None]*lp.exp()
    g[off] += non_target.reshape(-1)
    return binary,other,ce,g


def derivatives(fn,student,teacher,y,cfg):
    check(student.dtype==teacher.dtype==torch.double and student.shape==teacher.shape and
          student.ndim==2 and y.shape==(len(student),) and y.dtype==torch.long,
          "Expected double scores and one label per image")
    t,a,b = (cfg[k] for k in ("temperature","alpha","beta"))
    check(t>0 and torch.isfinite(student).all() and torch.isfinite(teacher).all(),"Invalid scores")
    z = student.detach().requires_grad_(True)
    x0,x1 = fn(z,teacher.detach(),y,t)
    loss = F.cross_entropy(z,y)+a*x0+b*x1
    measured, = torch.autograd.grad(loss,z)
    p,q,ce,reference = formula(student.detach(),teacher.detach(),y,t,a,b)
    diff = max(abs(float(x0.detach()-p)),abs(float(x1.detach()-q)))
    gradient = measured*len(z)
    error = float((gradient-reference).abs().max())
    check(diff<1.e-10 and error<1.e-10 and torch.isfinite(gradient).all(),
          "DKD component or derivative disagrees with generated loss")
    return ce,gradient,diff,error


def design(x):
    check(x.ndim==2 and x.dtype==torch.double and torch.isfinite(x).all(),"Invalid features")
    return torch.cat([x,torch.ones_like(x[:,:1])],1)


def direction(x,gradient):
    n = len(x)
    check(gradient.ndim==2 and len(gradient)==n and n>0 and gradient.dtype==x.dtype==torch.double
          and torch.isfinite(gradient).all(),"Unexpected classification gradient")
    X = design(x)
    reg = .01*float(x.square().mean())
    check(np.isfinite(reg) and reg>0,"Degenerate classifier features")
    gram = X.T@X/n
    gram.diagonal()[:-1].add_(reg)
    rhs = -(X.T@gradient)/n
    # Compare a Cholesky solve against LU. Do not use the fitted direction if they differ.
    step = torch.cholesky_solve(rhs,torch.linalg.cholesky(gram))
    independent = torch.linalg.solve(gram,rhs)
    residual = float((gram@step-rhs).abs().max())
    difference = float((independent-step).abs().max())
    check(torch.allclose(step,independent,atol=1.e-10,rtol=1.e-8) and residual<1.e-10,
          "Classifier solve is not stable")
    step -= step.mean(1,keepdim=True)
    response = X@step
    magnitude = float(response.square().mean().sqrt())
    check(np.isfinite(magnitude) and magnitude>1.e-14,"No effective classification direction")
    step /= magnitude
    check(abs(float((X@step).square().mean())-1)<1.e-10 and step.sum(1).abs().max()<1.e-8,
          "Normalized score direction is inconsistent")
    meta = dict(lambda_value=reg,equation_error=residual,solve_gap=difference,
                original_rms=magnitude,direction=digest(step.numpy()))
    return step,meta


def adjusted(base,step,size):
    check(size in GRID and base.shape==step.shape and base.dtype==torch.float and step.dtype==torch.double,
          "Unexpected feature adjustment")
    return base.clone() if size==0 else (base.double()+step*size).float()


@torch.no_grad()
def choose(base,step,features,y):
    check(features.dtype==base.dtype==torch.float and y.shape==(len(features),) and len(y)>0
          and features.shape[1]+1==base.shape[0],"Invalid choice inputs")
    candidates = []
    for amount in GRID:
        new = adjusted(base,step,amount)
        weight,bias = new[:-1].T.contiguous(),new[-1].contiguous()
        logits = torch.cat([F.linear(x,weight,bias) for x in features.split(64)])
        check(torch.isfinite(logits).all(),"Invalid adjusted scores")
        cls = logits.argmax(1)
        candidates.append(dict(size=amount,correct=int((cls==y).sum()),n=len(y),
                               predicted=digest(cls.numpy().astype(np.uint8))))
    winner = min(candidates,key=lambda x:(-x["correct"],x["size"]))
    return adjusted(base,step,winner["size"]),dict(trials=candidates,selected=winner)
