"""Round5 route A: proper adjoint topology optimization at fixed total 9800 nm.

Density rho in [0,1] per equal slice (0=L n=1.456, 1=H n=3.2).
Chain: rho -> cone density filter (radius R slices) -> Heaviside projection
(beta, eta=0.5) -> rho_bar -> n (eps-linear or n-linear interp) -> TM
transfer matrix (105 pts: 3 waves x m=0..34) -> smooth-max (logsumexp)
error objective + power-floor penalty. Analytic adjoint gradient wrt n_i
(backward state propagation), chained through projection/filter.
Optimizer: L-BFGS-B, beta continuation 1..128.
"""
import numpy as np, sys, json, time, os
sys.path.insert(0, 'record2922')
from round2_model import W, S, KROT, TOTAL, REF, metrics, load_stack, NOMINAL, TICK

NL, NH = 1.456, 3.2
EPSL, EPSH = NL**2, NH**2
YL = 1.0/np.sqrt(1-S**2)          # (105,)
KW = 2*np.pi/W                    # (105,)

def rho_to_n(rhob, interp):
    if interp == 'eps':
        eps = EPSL + rhob*(EPSH-EPSL)
        n = np.sqrt(eps)
        dn = (EPSH-EPSL)/(2*n)
    else:  # n-linear
        n = NL + rhob*(NH-NL)
        dn = np.full_like(n, NH-NL)
    return n, dn

def forward_jac_n(n, h, total):
    """t (105,), J=dt/dn_i (105,N). Slices thickness h, total fixed."""
    N = len(n)
    # per-slice quantities: q,a,phi,c,si,b,d and derivatives wrt n
    # arrays (N,105)
    nn = n[:, None]
    q = np.sqrt(nn**2 - S[None, :]**2)
    a = nn**2/q
    hh = np.asarray(h, float); hh = hh[:, None] if hh.ndim else hh
    phi = hh*KW[None, :]*q
    c, si = np.cos(phi), np.sin(phi)
    b = si/a
    d = -si*a
    # forward states
    U = np.empty((N+1, 105), complex); V = np.empty((N+1, 105), complex)
    U[0] = YL; V[0] = 1j
    for i in range(N):
        U[i+1] = U[i]*c[i] + V[i]*d[i]
        V[i+1] = U[i]*b[i] + V[i]*c[i]
    den = U[N] - 1j*YL*V[N]
    rot = np.exp(1j*KROT*(TOTAL-total))
    t = 2*YL/den*rot
    # derivatives of slice matrix entries wrt n_i
    dphi = hh*KW[None, :]*nn/q
    da = a*(nn**2-2*S[None, :]**2)/(nn*q**2)
    dc = -si*dphi
    db = c*dphi/a - si*da/a**2
    dd = -c*dphi*a - si*da
    # backward: p = M_{i+1}...M_N w, w=(1,-i yl); iterate i=N-1..0
    J = np.empty((105, N), complex)
    p1 = np.ones(105, complex); p2 = -1j*YL.astype(complex)
    coef = -t/den  # dt/dden
    for i in range(N-1, -1, -1):
        du = U[i]*dc[i] + V[i]*dd[i]
        dv = U[i]*db[i] + V[i]*dc[i]
        J[:, i] = coef*(du*p1 + dv*p2)
        # p <- M_i p
        p1, p2 = c[i]*p1 + b[i]*p2, d[i]*p1 + c[i]*p2
    return t, J

def forward_t(n, h, total):
    N = len(n); nn = n[:, None]
    q = np.sqrt(nn**2 - S[None, :]**2); a = nn**2/q
    hh = np.asarray(h, float); hh = hh[:, None] if hh.ndim else hh
    phi = hh*KW[None, :]*q; c, si = np.cos(phi), np.sin(phi)
    b = si/a; d = -si*a
    u = YL.astype(complex); v = np.full(105, 1j)
    for i in range(N):
        u, v = u*c[i]+v*d[i], u*b[i]+v*c[i]
    den = u-1j*YL*v
    return 2*YL/den*np.exp(1j*KROT*(TOTAL-total))

# ---- density filter (cone kernel, radius R slices) ----
def kernel(R):
    offs = np.arange(-int(np.ceil(R))+1, int(np.ceil(R)))
    w = np.maximum(0.0, R-np.abs(offs))
    keep = w > 0
    return offs[keep], w[keep]

def filt(rho, R):
    offs, w = kernel(R)
    num = np.convolve(np.pad(rho, (len(w), len(w))), w, mode='same')[len(w):-len(w)] \
        if False else None
    # direct: num_i = sum_k w_k rho_{i+off_k} (zero pad); den_i likewise with ones
    N = len(rho); pad = int(np.max(np.abs(offs))) if len(offs) else 0
    rp = np.pad(rho, pad); op = np.pad(np.ones(N), pad)
    num = np.zeros(N); den = np.zeros(N)
    for o, wk in zip(offs, w):
        num += wk*rp[pad+o:pad+o+N]
        den += wk*op[pad+o:pad+o+N]
    return num/den, den, offs, w

def filt_T(gf, den, offs, w):
    """gradient wrt rho given gradient wrt rho_f=num/den."""
    N = len(gf); pad = int(np.max(np.abs(offs))) if len(offs) else 0
    gp = np.pad(gf/den, pad)
    g = np.zeros(N)
    for o, wk in zip(offs, w):
        # rho_j contributes to rho_f_{j-o}: g_j += w_o * (gf/den)_{j-o}
        g += wk*gp[pad-o:pad-o+N]
    return g

def project(rhof, beta, eta=0.5):
    tb = np.tanh(beta*eta); td = np.tanh(beta*(1-eta))
    rhob = (tb+np.tanh(beta*(rhof-eta)))/(tb+td)
    drhob = beta*(1-np.tanh(beta*(rhof-eta))**2)/(tb+td)
    return rhob, drhob

class Topo:
    def __init__(self, N, R, interp='eps', total=9800.0, tau=5e-4, powmu=0.3,
                 powfloor=0.705, obj_mode='err'):
        self.N, self.R, self.interp, self.total = N, R, interp, total
        self.h = total/N; self.tau = tau; self.powmu = powmu
        self.powfloor = powfloor; self.beta = 1.0; self.neval = 0; self.obj_mode = obj_mode

    def eval_rhob(self, rhob):
        n, dn = rho_to_n(rhob, self.interp)
        t, Jn = forward_jac_n(n, self.h, self.total)
        return t, Jn*dn[None, :]   # dt/drhob

    def metrics_rhob(self, rhob):
        n, _ = rho_to_n(rhob, self.interp)
        t = forward_t(n, self.h, self.total)
        return float(np.max(np.abs(t-REF))), float(np.min(np.abs(t)**2)), t

    def obj_grad(self, rho):
        """Objective LSE_tau(max err) + 0.3*relu(0.705-smoothmin pow), grad wrt rho."""
        self.neval += 1
        rhof, den, offs, w = filt(rho, self.R)
        rhob, drhob = project(rhof, self.beta)
        t, J = self.eval_rhob(rhob)          # J: dt/drhob (105,N)
        r = t-REF; a_err = np.abs(r)
        if self.obj_mode == 'invlog':
            # b=0.72*c*log1p(|1/t-1/ref|/c), c=0.5: ~err near target, gradient
            # amplified by 1/t^2 in Bragg dead zone (err-objective grad ~J->0)
            c0 = 0.5; u = 1.0/t-1.0/REF; au = np.abs(u)
            a = 0.72*c0*np.log1p(au/c0)
            amax = a.max(); e = np.exp((a-amax)/self.tau)
            F = amax + self.tau*np.log(e.sum()); wts = e/e.sum()
            coef = wts*(0.72/(1+au/c0))*(np.conj(u)/np.maximum(au,1e-300))*(-1.0/t**2)
            g = np.real(coef @ J)
            amax = a_err.max()
        else:
            a = a_err
            amax = a.max(); e = np.exp((a-amax)/self.tau)
            F = amax + self.tau*np.log(e.sum())
            wts = e/e.sum()
            da_dt = np.conj(r)/np.maximum(a, 1e-300)
            g = np.real((wts*da_dt) @ J)
        # power penalty: coeff * relu(floor - smoothmin(|t|^2)), linear in
        # worst-power shortfall (sum-over-points penalty collapses to uniform
        # slab: dead-Bragg pen >> err gain). tau_p=0.01 smooth-min.
        pw = np.abs(t)**2; taup = 0.01
        emin = np.exp(-(pw-pw.min())/taup)
        pmin_s = pw.min() - taup*np.log(emin.mean())
        short = max(0.0, self.powfloor-pmin_s)
        pen = self.powmu*short
        if short > 0:
            wp = emin/emin.sum()          # d pmin_s/d pw
            # d pen/drhob = -coeff * sum wp * d|t|^2 ; d|t|^2=2Re(conj(t)dt)
            g = g + np.real((-2*self.powmu*wp*np.conj(t)) @ J)
        g_rhof = g*drhob
        g_rho = filt_T(g_rhof, den, offs, w)
        return (F+pen), g_rho, float(amax), float(pw.min()), rhob

def grayness(rhob):
    """fraction of slices with 0.05<rhob<0.95, and mean 4*rhob*(1-rhob)."""
    return float(np.mean((rhob > 0.05) & (rhob < 0.95))), float(np.mean(4*rhob*(1-rhob)))

def map_stack_to_rho(x, m, N, total=9800.0):
    """Coverage fraction of H material in each equal slice (stack scaled so
    sum=total first if needed by caller; here assume sum~total, clip)."""
    h = total/N
    bounds = np.r_[0, np.cumsum(x)]
    rho = np.zeros(N)
    for i in range(N):
        lo, hi = i*h, (i+1)*h
        # overlap with each layer
        ov = np.maximum(0.0, np.minimum(bounds[1:], hi)-np.maximum(bounds[:-1], lo))
        rho[i] = np.sum(ov*(m == 1))/h
    return np.clip(rho, 0, 1)

def binarize(rhob, total=9800.0):
    """Threshold 0.5 -> alternating stack (x nm, m)."""
    N = len(rhob); h = total/N
    mat = (rhob >= 0.5).astype(int)
    xs, ms = [], []
    for mi in mat:
        if ms and ms[-1] == mi: xs[-1] += h
        else: xs.append(h); ms.append(int(mi))
    return np.array(xs), np.array(ms)

def run_config(tag, rho0, N, R, interp='eps', betas=(1,2,4,8,16,32,64,128),
               maxiter=150, taus=None, log=print, obj_mode='err'):
    from scipy.optimize import minimize
    topo = Topo(N, R, interp, obj_mode=obj_mode)
    rho = rho0.copy()
    hist = []
    # initial (beta=first) metrics of projected field + raw rho field
    e_raw, p_raw, _ = topo.metrics_rhob(rho)
    log(f'[{tag}] N={N} R={R} interp={interp} raw-rho err={e_raw:.6f} pow={p_raw:.4f} '
        f'gray={grayness(rho)}')
    for bi, beta in enumerate(betas):
        topo.beta = float(beta)
        topo.tau = taus[bi] if taus else float(np.clip(0.02/beta,5e-4,0.02))
        f0, g0, amax0, pw0, rhob0 = topo.obj_grad(rho)
        t0 = time.time()
        # MMA-style move limit 0.2, recentered chunks of 50 iters
        nit_tot = 0; f_prev = f0
        while nit_tot < maxiter:
            mv = float(np.clip(0.8/beta,0.03,0.2))
            lo = np.clip(rho-mv, 0, 1); hi = np.clip(rho+mv, 0, 1)
            res = minimize(lambda v: topo.obj_grad(v)[:2], rho, jac=True,
                           method='L-BFGS-B', bounds=list(zip(lo, hi)),
                           options={'maxiter': min(50, maxiter-nit_tot),
                                    'maxfun': 200, 'ftol': 1e-15})
            rho = np.clip(res.x, 0, 1); nit_tot += max(res.nit, 1)
            f_cur = topo.obj_grad(rho)[0]
            if f_prev-f_cur < 1e-7: 
                f_prev = f_cur; break
            f_prev = f_cur
        res.nit = nit_tot
        f1, g1, amax1, pw1, rhob = topo.obj_grad(rho)
        gf, gm = grayness(rhob)
        xb, mb = binarize(rhob)
        eb, pb, _ = metrics(xb, mb)
        hist.append(dict(beta=beta, tau=topo.tau, err_cont=amax1, pow_cont=pw1,
                         gray_frac=gf, gray_mean=gm, err_bin=float(eb),
                         pow_bin=float(pb), nlayers_bin=int(len(xb)),
                         nit=int(res.nit), secs=round(time.time()-t0, 1)))
        log(f'[{tag}] beta={beta:g} tau={topo.tau:.2e} err {amax0:.6f}->{amax1:.6f} '
            f'pow={pw1:.4f} grayfrac={gf:.3f} graymean={gm:.3f} '
            f'bin: n={len(xb)} err={eb:.6f} pow={pb:.4f} nit={res.nit} {time.time()-t0:.0f}s')
    return rho, topo, hist

if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'test':
    rng = np.random.default_rng(0)
    # gradient check: small N, random rho, several beta/R/interp
    for (N, R, interp, beta) in [(60, 1.5, 'eps', 1), (60, 3, 'eps', 8),
                                 (80, 5, 'n', 32), (50, 3, 'n', 2)]:
        topo = Topo(N, R, interp); topo.beta = beta; topo.tau = 5e-4
        rho = np.clip(0.5+0.3*rng.standard_normal(N), 0.01, 0.99)
        f, g, amax, pw, _ = topo.obj_grad(rho)
        idx = rng.choice(N, 8, replace=False); errs = []
        for i in idx:
            eps = 1e-6
            rp = rho.copy(); rp[i] += eps
            rm = rho.copy(); rm[i] -= eps
            fd = (topo.obj_grad(rp)[0]-topo.obj_grad(rm)[0])/(2*eps)
            errs.append(abs(fd-g[i])/max(1.0, abs(fd), abs(g[i])))
        print(f'gradcheck N={N} R={R} {interp} beta={beta}: f={f:.4f} amax={amax:.4f} '
              f'max rel err={max(errs):.3e}')
    # forward vs round2_model for binary stack mapped exactly (N slices = layers
    # not equal; instead test slice stack vs metrics on equal slices)
    for N in [200, 400, 980]:
        rhob = (rng.random(N) > 0.5).astype(float)
        topo = Topo(N, 3, 'eps')
        e1, p1, _ = topo.metrics_rhob(rhob)
        xb, mb = binarize(rhob)
        e2, p2, _ = metrics(xb, mb)
        print(f'forward-vs-metrics N={N}: err {e1:.9f} vs {e2:.9f} pow {p1:.9f} vs {p2:.9f}')
    # mapping fidelity of binary9800
    d = np.load('round5a_binary9800.npz'); xb, mb = d['x'], d['m']
    from round3 import prune
    xb, mb = prune(xb, mb, minx=0.001)
    print('binary9800', len(xb), xb.sum(), metrics(xb, mb)[:2])
    for N in [200, 400, 980, 1960]:
        rho = map_stack_to_rho(xb, mb, N)
        for interp in ['eps', 'n']:
            topo = Topo(N, 3, interp)
            e, p, _ = topo.metrics_rhob(rho)
            print(f'map binary9800 N={N} {interp}: err={e:.6f} pow={p:.4f} gray={grayness(rho)}')
        # threshold back
        xs, ms = binarize(rho)
        print(f'  threshold-back N={N}: layers={len(xs)} err={metrics(xs,ms)[0]:.6f} pow={metrics(xs,ms)[1]:.4f}')
    # timing one eval+grad
    for N in [200, 400, 980]:
        topo = Topo(N, 3, 'eps'); topo.beta = 8
        rho = rng.random(N); t0 = time.time()
        for _ in range(20): topo.obj_grad(rho)
        print(f'timing N={N}: {(time.time()-t0)/20*1000:.1f} ms/eval+grad')

def extract_interfaces(rhob, total=9800.0, thresh=0.5):
    """Sub-slice interface positions from 0.5-crossings of rhob (slice centers)."""
    N=len(rhob); h=total/N; centers=(np.arange(N)+0.5)*h
    pos=[0.0]; mat0=int(rhob[0]>=thresh)
    for i in range(N-1):
        a,b=rhob[i]-thresh, rhob[i+1]-thresh
        if a==0: pos.append(centers[i])
        elif a*b<0:
            f=a/(a-b); pos.append(centers[i]+f*h)
    pos.append(total); pos=np.array(pos)
    x=np.diff(pos); m=(mat0+np.arange(len(x)))%2
    # drop zero-width, merge
    xs,ms=[],[]
    for xi,mi in zip(x,m):
        if xi<1e-9: continue
        if ms and ms[-1]==mi: xs[-1]+=xi
        else: xs.append(xi); ms.append(int(mi))
    return np.array(xs),np.array(ms)

def forward_jac_nh(n, h, total):
    """t, dt/dn (105,N), dt/dh (105,N); total=sum(h) for rotation."""
    N=len(n); nn=n[:,None]; hh=np.asarray(h,float)[:,None]
    q=np.sqrt(nn**2-S[None,:]**2); a=nn**2/q
    phi=hh*KW[None,:]*q; c,si=np.cos(phi),np.sin(phi); b=si/a; d=-si*a
    U=np.empty((N+1,105),complex); V=np.empty((N+1,105),complex)
    U[0]=YL; V[0]=1j
    for i in range(N):
        U[i+1]=U[i]*c[i]+V[i]*d[i]; V[i+1]=U[i]*b[i]+V[i]*c[i]
    den=U[N]-1j*YL*V[N]; rot=np.exp(1j*KROT*(TOTAL-total)); t=2*YL/den*rot
    dphi_n=hh*KW[None,:]*nn/q; da=a*(nn**2-2*S[None,:]**2)/(nn*q**2)
    dc_n=-si*dphi_n; db_n=c*dphi_n/a-si*da/a**2; dd_n=-c*dphi_n*a-si*da
    dphi_h=KW[None,:]*q; dc_h=-si*dphi_h; db_h=c*dphi_h/a; dd_h=-c*dphi_h*a
    Jn=np.empty((105,N),complex); Jh=np.empty((105,N),complex)
    p1=np.ones(105,complex); p2=-1j*YL.astype(complex); coef=-t/den
    for i in range(N-1,-1,-1):
        Jn[:,i]=coef*((U[i]*dc_n[i]+V[i]*dd_n[i])*p1+(U[i]*db_n[i]+V[i]*dc_n[i])*p2)
        Jh[:,i]=coef*((U[i]*dc_h[i]+V[i]*dd_h[i])*p1+(U[i]*db_h[i]+V[i]*dc_h[i])*p2)-1j*KROT*t
        p1,p2=c[i]*p1+b[i]*p2, d[i]*p1+c[i]*p2
    return t,Jn,Jh
