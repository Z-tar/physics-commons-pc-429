"""Round3: exact-constraint SLSQP epigraph + LP trust-region minimax + needle expansion."""
import numpy as np, sys, json, time
sys.path.insert(0,'record2922')
from replay import evaluate, grid
from scipy.optimize import minimize, LinearConstraint, NonlinearConstraint, linprog
from round2_model import metrics, load_stack, save_stack, W, MODES

G=grid(range(35)); REF=G[-1]

def report(tag,x,m):
    e,p,_=metrics(x,m)
    print(f"{tag}: n={len(x)} sum={x.sum():.4f} err={e:.6f} pow={p:.6f} minx={x.min():.4f}",flush=True)
    return e,p

def expand_needles(x,m,idxs,ndl=0.02):
    """Insert opposite-material needle inside layers idxs (sides keep total)."""
    xs,ms=[],[]
    s=set(int(i) for i in idxs)
    for i,(xi,mi) in enumerate(zip(x,m)):
        if i in s and xi>2*ndl:
            side=(xi-ndl)/2
            xs+=[side,ndl,side]; ms+=[mi,1-mi,mi]
        else:
            xs.append(xi); ms.append(mi)
    return np.array(xs),np.array(ms)

def needle_scores(x,m):
    """Finite-diff derivative of t wrt needle thickness (total fixed) per layer;
    score = best achievable reduction of weighted top errors per nm needle."""
    e,p,t=metrics(x,m); r=t-REF; a=np.abs(r)
    w=np.exp(3000*(a-a.max())); w/=w.sum()
    grad_dir=np.conj(r)/np.maximum(a,1e-12)  # d a_i = Re(conj(r)/a * dt)
    scores=[]
    for i in range(len(x)):
        if x[i]<1.0: scores.append(0.0); continue
        d=0.05
        xn,mn=expand_needles(x,m,[i],ndl=d)
        _,_,tn=metrics(xn,mn)
        dt=(tn-t)/d
        da=np.real(grad_dir*dt)
        scores.append(-float(w@da))  # positive = reduces weighted err
    return np.array(scores)

def slsqp_epi(x,m,target=None,eps_cap=None,powfloor=0.702,maxiter=800,
              weights=None,lb=0.0,ftol=1e-12):
    """Scaled epigraph SLSQP in dx variables. target fixed -> min max w-err;
    target None -> min thickness s.t. w-err<=eps_cap."""
    n=len(x); x0=x.copy()
    wts=np.ones(105) if weights is None else weights
    cache={}
    def evalJ(xx):
        key=xx.tobytes()
        if key not in cache:
            cache.clear(); cache[key]=evaluate(xx,m,G,True)
        return cache[key]
    def dadr(t,J):
        r=t-REF; a=np.maximum(np.abs(r),1e-12)
        return np.real(np.conj(r)/a)[:,None]*J.real-np.imag(np.conj(r)/a)[:,None]*J.imag
    if target is not None:
        def obj(v): return v[-1]
        def oj(v):
            g=np.zeros(n+1); g[-1]=1.0; return g
        def conf(v):
            t,J=evalJ(x0+v[:-1]); r=t-REF
            return np.r_[v[-1]-1000*wts*np.abs(r), 100*(np.abs(t)**2-powfloor)]
        def conj(v):
            t,J=evalJ(x0+v[:-1])
            top=np.hstack([-1000*wts[:,None]*dadr(t,J), np.ones((105,1))])
            bot=np.hstack([200*np.real(np.conj(t)[:,None]*J), np.zeros((105,1))])
            return np.vstack([top,bot])
        cons=[NonlinearConstraint(conf,0,np.inf,jac=conj),
              LinearConstraint(np.r_[np.ones(n),0],target-x0.sum(),target-x0.sum())]
        v0=np.r_[np.zeros(n),1000*np.max(wts*np.abs(evalJ(x0)[0]-REF))+0.01]
        bounds=[(lb-xi,2500) for xi in x0]+[(0,50)]
    else:
        def obj(v): return v.sum()
        def oj(v): return np.ones(n)
        def conf(v):
            t,J=evalJ(x0+v); r=t-REF
            return np.r_[1000*(eps_cap-wts*np.abs(r)),100*(np.abs(t)**2-powfloor)]
        def conj(v):
            t,J=evalJ(x0+v)
            return np.vstack([-1000*wts[:,None]*dadr(t,J),200*np.real(np.conj(t)[:,None]*J)])
        cons=[NonlinearConstraint(conf,0,np.inf,jac=conj)]
        v0=np.zeros(n); bounds=[(lb-xi,2500) for xi in x0]
    res=minimize(obj,v0,jac=oj,method='SLSQP',bounds=bounds,constraints=cons,
                 options={'maxiter':maxiter,'ftol':ftol})
    return x0+res.x[:n],res

def lp_minimax(x,m,target,iters=400,trust0=1.0,powfloor=0.702,weights=None,
               resp_cap=0.006,verbose=False,eps_goal=None):
    """LP trust region: min eps s.t. linearized w|r+Jdx|<=eps (24-gon+exact dir),
    power linearized, sum=target, |dx|<=trust, response cap. Adaptive trust,
    accept on true weighted max err (+tiny thickness term if target None not supported)."""
    x=x.copy(); trust=trust0
    wts=np.ones(105) if weights is None else weights
    DIRS=np.exp(2j*np.pi*np.arange(24)/24)
    def werr(xx):
        t=evaluate(xx,m,G); return np.max(wts*np.abs(t-REF))
    best=(werr(x),x.copy()); cur=best[0]
    stall=0
    for it in range(iters):
        t,J=evaluate(x,m,G,True); r=t-REF; n=len(x)
        angs=np.hstack([np.tile(DIRS,(105,1)),np.exp(-1j*np.angle(r))[:,None]])
        A=[];b=[]
        for j in range(angs.shape[1]):
            a=angs[:,j]
            A.append(np.hstack([wts[:,None]*(np.conj(a)[:,None]*J).real,-np.ones((105,1))]))
            b.append(-wts*(np.conj(a)*r).real)
        A=np.vstack(A); b=np.concatenate(b)
        Ap=np.hstack([-2*(np.conj(t)[:,None]*J).real,np.zeros((105,1))])
        A=np.vstack([A,Ap]); b=np.concatenate([b,np.abs(t)**2-powfloor])
        Jr=np.hstack([J.real,np.zeros((105,1))]); Ji=np.hstack([J.imag,np.zeros((105,1))])
        A=np.vstack([A,Jr,-Jr,Ji,-Ji]); b=np.concatenate([b,np.full(420,resp_cap)])
        obj=np.r_[np.zeros(n),1.0]
        bounds=[(max(-trust,-xi),trust) for xi in x]+[(0,0.05)]
        res=linprog(obj,A,b,A_eq=[np.r_[np.ones(n),0]],b_eq=[target-x.sum()],
                    bounds=bounds,method='highs')
        if not res.success:
            trust*=0.5
            if trust<2e-4: break
            continue
        dx=res.x[:-1]; improved=False
        for alpha in [1,.7,.5,.35,.25,.125,.0625]:
            z=np.maximum(x+alpha*dx,0.0)
            # renormalize sum exactly by trimming thickest layer
            z[np.argmax(z)]+=target-z.sum()
            if z.min()<0: continue
            e2=werr(z); _,p2,_=metrics(z,m)
            if e2<cur-1e-8 and p2>=powfloor-0.002:
                x=z; cur=e2; improved=True; break
        if improved:
            stall=0
            trust=min(trust*1.25,6.0)
            if cur<best[0]: best=(cur,x.copy())
            if eps_goal and cur<=eps_goal: break
        else:
            stall+=1; trust*=0.55
            if trust<2e-4: break
        if verbose and it%50==0:
            print(' lp',it,'werr',round(cur,6),'trust',round(trust,4),flush=True)
    return best[1],best[0]

def prune(x,m,minx=0.01):
    """Remove near-zero layers, merging same-material neighbours."""
    xs,ms=[],[]
    for xi,mi in zip(x,m):
        if xi<minx: 
            if xs: xs[-1]+=xi
            continue
        if ms and ms[-1]==mi: xs[-1]+=xi
        else: xs.append(xi); ms.append(mi)
    return np.array(xs),np.array(ms)

def integerize(x,m,target_ticks=None):
    """Round to ticks; adjust sum to target_ticks by trimming/adding thickest L."""
    ticks=np.maximum(1,np.round(x*2912)).astype(int)
    if target_ticks is not None:
        diff=target_ticks-ticks.sum()
        i=int(np.argmax(ticks)); ticks[i]+=diff
    return ticks/2912.0, ticks
