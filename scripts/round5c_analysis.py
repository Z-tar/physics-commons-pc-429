import numpy as np, sys, json
sys.path.insert(0,'scripts'); sys.path.insert(0,'.')
from replay import evaluate, grid
from round2_model import metrics, load_stack
G=grid(range(35)); REF=G[-1]
x,m=load_stack('scripts/submission/stack.json')
print('stack n',len(x),'sum',x.sum(),'metrics',metrics(x,m)[:2])
R=REF.reshape(3,35)
print('REF |t| min/max/mean',np.abs(REF).min(),np.abs(REF).max(),np.abs(REF).mean())
print('REF power min',np.min(np.abs(REF)**2))
for i,w in enumerate([1536.862,1550,1563.364]):
    print(f'wave {w}: |t| m0={abs(R[i,0]):.4f} m17={abs(R[i,17]):.4f} m34={abs(R[i,34]):.4f} phase m0={np.angle(R[i,0]):.3f} m34={np.angle(R[i,34]):.3f}')
sv=np.linalg.svd(R,compute_uv=False); print('REF 3x35 singular values',sv)
# Jacobian SVD at optimum
t,J=evaluate(x,m,G,True)
Jr=np.vstack([J.real,J.imag])  #210x53
s=np.linalg.svd(Jr,compute_uv=False)
print('Jac real 210x53 singular values max/min',s.max(),s.min())
print('Jac sv percentiles 0,10,25,50,75,90,100',np.percentile(s,[0,10,25,50,75,90,100]))
print('Jac sv smallest 10',s[-10:])
print('effective rank (s>0.01*smax)',np.sum(s>0.01*s.max()),' (s>0.001*smax)',np.sum(s>0.001*s.max()))
# active constraints
r=np.abs(t-REF); idx=np.argsort(-r)[:15]
print('top err idx (wave,m,err,pow):',[(int(i//35),int(i%35),round(float(r[i]),6),round(float(abs(t[i])**2),4)) for i in idx])
print('num err>0.009:',np.sum(r>0.009),' >0.0095:',np.sum(r>0.0095),' >0.0099:',np.sum(r>0.0099))
# frontier fit best-known points
pts=np.array([(9828.89,0.009853),(9820.00,0.009959),(9817.24,0.00999),(9816.52,0.009998),(9812,0.010179),(9810,0.010260),(9800,0.01068)])
A=np.polyfit(pts[:,0],pts[:,1],1); print('frontier linear fit slope err/nm',A[0],'pred err@9800',np.polyval(A,9800),'thickness@err0.01',(0.01-A[1])/A[0])
A2=np.polyfit(pts[:,0],pts[:,1],2); print('frontier quad pred err@9800',np.polyval(A2,9800))
# linearized LP: min eps at sum dx=-16.52, trust box
from scipy.optimize import linprog
for trust in [0.5,1,2,5,10,20,50]:
    DIRS=np.exp(2j*np.pi*np.arange(24)/24)
    rr=t-REF
    angs=np.hstack([np.tile(DIRS,(105,1)),np.exp(-1j*np.angle(rr))[:,None]])
    Aa=[];b=[]
    for j in range(angs.shape[1]):
        a=angs[:,j]; Aa.append(np.hstack([(np.conj(a)[:,None]*J).real,-np.ones((105,1))])); b.append(-(np.conj(a)*rr).real)
    Aa=np.vstack(Aa); b=np.concatenate(b)
    res=linprog(np.r_[np.zeros(len(x)),1],Aa,b,A_eq=[np.r_[np.ones(len(x)),0]],b_eq=[-16.52],
                bounds=[(max(-trust,-xi),trust) for xi in x]+[(0,0.05)],method='highs')
    print(f'LP linearized trust={trust}nm/layer: pred min maxerr={res.x[-1]:.6f} success={res.success}')

# --- s^2 expansion structure: s=w*m/period <=0.0171, response near-even in s
S=G[1]
for name,vec in [('REF',REF),('t_opt',t)]:
    for deg in [0,1,2,3]:
        resid=[]
        for wi in range(3):
            sl=slice(wi*35,(wi+1)*35); A=np.vander(S[sl]**2,deg+1,increasing=True)
            coef,*_=np.linalg.lstsq(A,vec[sl],rcond=None); resid.append(np.max(np.abs(A@coef-vec[sl])))
        print(name,'poly in s^2 deg',deg,'max resid per wave',np.round(resid,8))
# Jacobian column space: project onto basis functions of (wave, s^2 poly)
for deg in [0,1,2,3,4]:
    basis=[]
    for wi in range(3):
        for d in range(deg+1):
            v=np.zeros(105,dtype=complex); sl=slice(wi*35,(wi+1)*35); v[sl]=(S[sl]**2)**d; basis.append(v)
    B=np.array(basis).T  #105 x 3(deg+1) complex
    Br=np.vstack([np.hstack([B.real,-B.imag]),np.hstack([B.imag,B.real])]) if False else None
    # real representation: Jr (210x53), basis real span of Re/Im parts
    cols=[]
    for j in range(B.shape[1]):
        cols.append(np.r_[B[:,j].real,B[:,j].imag]); cols.append(np.r_[-B[:,j].imag,B[:,j].real])
    Br=np.array(cols).T
    Q,_=np.linalg.qr(Br)
    proj=Q@(Q.T@Jr); print('Jac proj onto wave x s^2poly deg',deg,'rel resid',np.linalg.norm(Jr-proj)/np.linalg.norm(Jr))
