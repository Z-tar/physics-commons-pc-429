"""Continuation direct-minimization loop + needle expansion cycles."""
import numpy as np, sys, json, time
sys.path.insert(0,'record2922')
from round3 import *
from replay import round_word, grid
G=grid(range(35))

def integerize_save(x,m,path):
    xp,mp=prune(x,m,minx=0.0001)
    word=np.maximum(1,round_word(xp,mp,G)); xi=word/2912
    e,p,_=metrics(xi,mp)
    json.dump({'layers':[['L' if mm==0 else 'H',int(v)] for mm,v in zip(mp,word)]},open(path,'w'))
    print(f'int {path}: layers={len(word)} ticks={word.sum()} nm={word.sum()/2912:.4f} err={e:.6f} pow={p:.6f}',flush=True)
    return word.sum()/2912,e

def cont(x,m,tag,rounds=25,eps_cap=0.009995,lb=0.05):
    best=(x.sum(),x.copy())
    for it in range(rounds):
        e,p,_=metrics(x,m)
        eps=min(max(e+0.000006,eps_cap-0.00001),eps_cap)
        y,res=slsqp_epi(x,m,target=None,eps_cap=eps,powfloor=0.7005,maxiter=1800,lb=lb)
        ey,py,_=metrics(y,m)
        print(f'{tag} it{it} eps={eps:.6f} sum={y.sum():.4f} err={ey:.6f} nit={res.nit}',flush=True)
        if ey<=0.009997 and py>=0.7005 and y.sum()<x.sum()-0.005:
            x=y
            if y.sum()<best[0]:
                best=(y.sum(),y.copy()); np.savez(f'round3_cont_{tag}.npz',x=y,m=m)
        else:
            # fixed-target probe 0.4nm thinner
            tgt=x.sum()-0.4
            y2,res2=slsqp_epi(x,m,target=tgt,powfloor=0.7005,maxiter=1800,lb=lb)
            e2,p2,_=metrics(y2,m)
            print(f'{tag} fixed{tgt:.3f} err={e2:.6f}',flush=True)
            if e2<=0.009997 and p2>=0.7005:
                x=y2; best=(min(best[0],y2.sum()),y2.copy())
                np.savez(f'round3_cont_{tag}.npz',x=y2,m=m)
            else:
                break
    report(f'{tag} final',best[1],m)
    return best

if __name__=='__main__':
    x,m=load_stack('round3_candidate_cont.json')
    b=cont(x,m,'A',rounds=30)
    integerize_save(b[1],m,'round3_candidate_contA.json')
    # needle expansion from best, then cont again
    for cyc,k in enumerate([15,25,34]):
        xb=b[1]
        sc=needle_scores(xb,m); order=[i for i in np.argsort(-sc) if xb[i]>10]
        xe,me=expand_needles(xb,m,order[:k],ndl=1e-5)
        report(f'exp{k}',xe,me)
        y,res=slsqp_epi(xe,me,target=xb.sum(),powfloor=0.7005,maxiter=1800,lb=0.0)
        report(f'exp{k} repair nit={res.nit}',y,me)
        if metrics(y,me)[0]>0.009997:
            print('repair infeasible, skip cycle'); continue
        b2=cont(y,me,f'B{cyc}',rounds=30)
        integerize_save(b2[1],me,f'round3_candidate_contB{cyc}.json')
        if b2[0]<b[0]: b=(b2[0],b2[1]); m=me
        print('BEST SO FAR',b[0],flush=True)
    print('FINAL BEST',b[0])
