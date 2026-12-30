"""Interval-verify a candidate stack.json using #2922's enclose.py (independent checker).
Usage: python3 check_candidate.py path/to/stack.json"""
import sys, hashlib
sys.path.insert(0,'.')
from pathlib import Path
from enclose import S, dec, norm, parse, root, sub, transmit
WAVES=1536862,1550000,1563364; PERIOD=3100000
REFERENCE=tuple(("L",775000*k) if k else ("H",352625) for k in [2,0,3,0,1,0,3,0])*4
TOTAL=sum(v for _,v in REFERENCE)
raw=Path(sys.argv[1]).read_bytes(); stack=parse(raw); ticks=sum(v for _,v in stack)
assert len(raw)<=8192 and 1<=len(stack)<=128 and ticks<=TOTAL
print('SHA-256:',hashlib.sha256(raw).hexdigest())
print('Layers:',len(stack),'ticks:',ticks,'nm:',ticks/2912,'min width:',min(v for _,v in stack))
print('Score (ceil 200nm):',(ticks+582399)//582400)
padded=stack+(("A",TOTAL-ticks),)
ok=True
for pm in WAVES:
    samples=[]
    for m in range(35):
        t=transmit(padded,pm,m,PERIOD); ref=transmit(REFERENCE,pm,m,PERIOD)
        e=root(norm(tuple(sub(a,b) for a,b in zip(t,ref,strict=True)))); p=norm(t)
        samples.append((e[1],p[0],m))
        if not (100*e[1]<=S and 10*p[0]>=7*S): ok=False
    w=max(samples); l=min(samples,key=lambda v:v[1])
    print(pm,'pm: error <=',dec(w[0],True),'at |m| =',w[2],'power >=',dec(l[1],False),'at |m| =',l[2])
print('DISCRETE CHECK (err<=0.01, pow>=0.70, all 207):','PASS' if ok else 'FAIL')
