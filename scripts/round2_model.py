"""PC-429 round2: shared model (numpy) + casadi/IPOPT optimizer."""
import json, numpy as np

TICK=2912; N=np.array([1.456,3.2])
CELL=np.array([1550000,352625,2325000,352625,775000,352625,2325000,352625],float)
NOMINAL=np.tile(CELL,4); TOTAL=NOMINAL.sum()/TICK
WAVES=np.array([1536.862,1550.0,1563.364]); MODES=np.arange(35); PERIOD=3100000.0
W=np.repeat(WAVES,35); S=W*np.tile(MODES,3)/PERIOD
KROT=2*np.pi*np.sqrt(1-S**2)/W

def tm_np(x,mat):
    q=np.sqrt(N[:,None]**2-S[None,:]**2); a=N[:,None]**2/q
    yl=1/np.sqrt(1-S**2); k=q*(2*np.pi/W[None,:])
    ph=x[:,None]*k[mat]; c,s=np.cos(ph),np.sin(ph)
    b=s/a[mat]; d=-s*a[mat]
    u=yl.copy(); v=1j+np.zeros_like(yl)
    for i in range(len(x)):
        u,v=u*c[i]+v*d[i],u*b[i]+v*c[i]
    den=u-1j*yl*v
    return 2*yl/den*np.exp(1j*KROT*(TOTAL-x.sum()))

REF=tm_np(NOMINAL/TICK,np.arange(32)%2)

def metrics(x,mat):
    t=tm_np(np.asarray(x,float),mat)
    return np.max(np.abs(t-REF)), np.min(np.abs(t)**2), t

def load_stack(path):
    d=json.load(open(path)); layers=d['layers']
    mat=np.array([0 if m=='L' else 1 for m,_ in layers])
    x=np.array([v for _,v in layers],float)/TICK
    return x,mat

def save_stack(path,x,mat):
    ticks=np.maximum(1,np.round(np.asarray(x)*TICK)).astype(int)
    layers=[['L' if m==0 else 'H',int(v)] for m,v in zip(mat,ticks)]
    json.dump({'layers':layers},open(path,'w'))
    return ticks

def split_stack(x,mat,frac=0.02,minsplit=30.0):
    """Insert thin opposite-material needle inside thick layers: L->L,H,L etc."""
    xs,ms=[],[]
    for xi,mi in zip(x,mat):
        if xi>minsplit:
            ndl=max(0.5,frac*xi); side=(xi-ndl)/2
            xs+= [side,ndl,side]; ms+=[mi,1-mi,mi]
        else:
            xs.append(xi); ms.append(mi)
    return np.array(xs),np.array(ms)

def ipopt_opt(x0,mat,eps=0.00985,powfloor=0.705,target=None,maxiter=600,
              lb=0.02,ub=2000.0,verbose=False,obj_reg=0.0,trust=None):
    """Minimize total thickness s.t. |t-ref|<=eps, |t|^2>=powfloor.
    If target given: fix sum<=target, minimize max-error slack instead."""
    import casadi as ca
    n=len(x0); x=ca.MX.sym('x',n)
    q=np.sqrt(N[:,None]**2-S[None,:]**2); a=N[:,None]**2/q
    yl=1/np.sqrt(1-S**2); k=q*(2*np.pi/W[None,:])
    # symbolic transfer, vector over 105 points, real/imag split
    ur=ca.MX(yl); ui=ca.MX.zeros(105); vr=ca.MX.zeros(105); vi=ca.MX.ones(105)
    for i in range(n):
        ph=x[i]*ca.MX(k[mat[i]]); c=ca.cos(ph); s=ca.sin(ph)
        ai=ca.MX(a[mat[i]]); b=s/ai; d=-s*ai
        ur,ui,vr,vi=(ur*c+vr*d, ui*c+vi*d, ur*b+vr*c, ui*b+vi*c)
    # den = u - i*yl*v ; t=2yl/den * exp(i krot (TOTAL-sum))
    dr=ur+yl*vi; di=ui-yl*vr
    inv=1.0/(dr**2+di**2)
    tr=2*yl*dr*inv; ti=-2*yl*di*inv
    ang=KROT*(TOTAL-ca.sum1(x)); ca_,sa=ca.cos(ang),ca.sin(ang)
    tr,ti=tr*ca_-ti*sa, tr*sa+ti*ca_
    er=tr-REF.real; ei=ti-REF.imag
    g=[er**2+ei**2, tr**2+ti**2]
    lbg=[np.zeros(105),np.full(105,powfloor)]
    ubg=[np.full(105,eps**2),np.full(105,np.inf)]
    if target is None:
        f=ca.sum1(x)+obj_reg*ca.sumsqr(x-x0)
        vars_=x; v0=x0; vlb=np.full(n,lb); vub=np.full(n,ub)
    else:
        slack=ca.MX.sym('slack')
        f=slack+obj_reg*ca.sumsqr(x-x0)
        g[0]=er**2+ei**2-slack; ubg[0]=np.zeros(105); lbg[0]=np.full(105,-np.inf)
        g.append(ca.sum1(x)); lbg.append(np.array([target])); ubg.append(np.array([target]))
        vars_=ca.vertcat(x,slack); v0=np.r_[x0,eps**2]
        lo=np.full(n,lb); hi=np.full(n,ub)
        if trust: lo=np.maximum(lo,x0-trust); hi=np.minimum(hi,x0+trust)
        vlb=np.r_[lo,0.0]; vub=np.r_[hi,0.05]
    nlp={'x':vars_,'f':f,'g':ca.vertcat(*g)}
    opts={'ipopt':{'max_iter':maxiter,'tol':1e-10,'acceptable_tol':1e-8,
                   'print_level':5 if verbose else 0,'sb':'yes' if not verbose else 'no',
                   'mu_strategy':'adaptive','nlp_scaling_method':'gradient-based'},
          'print_time':0}
    solver=ca.nlpsol('s','ipopt',nlp,opts)
    sol=solver(x0=v0,lbx=vlb,ubx=vub,lbg=np.concatenate(lbg),ubg=np.concatenate(ubg))
    xv=np.array(sol['x']).ravel()[:n]
    stats=solver.stats()
    return xv, stats.get('return_status','?'), stats.get('iter_count',-1)
