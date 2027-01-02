"""Refit one data set of bench.py with 150 and 3,000 L-BFGS iterations and record convergence.
Usage, from the repository root: python convergence.py PROBLEM POINTS SPLIT   (example: cars 6 0)"""
import sys,os,json,time
sys.path.insert(0,os.getcwd())  # run from the root of the gp-kernel-spaces repository
import numpy as np, torch, bench as B
name,per,s=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
mn=B.minimize
LAST={}
IT=[150]
def m(f,x0,**k):
    k['options']=dict(maxiter=IT[0],maxfun=10**6) if IT[0]>150 else dict(maxiter=150)
    o=mn(f,x0,**k);LAST.update(fun=float(o.fun),nit=int(o.nit),ok=bool(o.success),msg=str(o.message)[:60]);return o
B.minimize=m
X,c,y,Xt,ct,yt,L=B.data(name,per,s)
def cov(F):
    p=X.shape[1];t=F['t'];K=F['R'][ct][:,c]*torch.exp(-(((Xt[:,None]-X[None])**2)/(2*torch.exp(2*t[:p]))).sum(-1))
    mu=F['mu']+K@F['a'];w=torch.linalg.solve_triangular(F['C'],K.T,upper=False)
    v=F['s2']*(1+torch.exp(t[p])-(w**2).sum(0)).clamp_min(1e-10)
    return float((((yt-mu)/v.sqrt()).abs()<1.959964).double().mean()),float(torch.linalg.eigvalsh(F['R'])[0])
out={}
t0=time.time()
F=B.fit(X,c,y,L,'fixed',None,R0=torch.eye(L));out['I']=B.score(F,X,c,Xt,ct,yt)[:2]
for it in (150,3000):
    IT[0]=it
    for k in('CR','CRs','F2','HH'):
        for pen,e,l in(('ml|0',1,0),('eta|2',2,0),('ridge|2',1,2)):
            if k=='CR' and l:continue
            F=B.fit(X,c,y,L,k,np.random.default_rng([s,7]),eta=e,lam=l)
            out[f'{k}|{pen}|{it}']=dict(score=B.score(F,X,c,Xt,ct,yt)[:2],cov=cov(F),**LAST)
out['sec']=time.time()-t0
json.dump(out,open(f'refit_{name}_{per}_{s}.json','w'))
