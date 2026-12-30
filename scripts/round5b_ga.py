"""Round5b route B1: GA / large-neighborhood topology search.
Individual = (x thicknesses nm sum=9800, m materials alternating).
Every mutation is followed by inner SLSQP epigraph repair at fixed 9800nm;
fitness = repaired max error. Coarse maxiter=150, promising (<0.01075)
re-polished maxiter=600."""
import numpy as np, json, time, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from round2_model import load_stack, metrics
from round3 import slsqp_epi, expand_needles, prune, needle_scores

rng = np.random.default_rng(20261230)
T0 = time.time()
TIME_BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 2100
TARGET = 9800.0
logf = open('round5b.log', 'a')
def log(*a):
    s = ' '.join(str(v) for v in a)
    print(f"[{time.time()-T0:7.1f}s]", s, flush=True)
    logf.write(f"[{time.time()-T0:7.1f}s] {s}\n"); logf.flush()

evals = []          # dicts: err, n, start, op, gen, coarse_err
best = {'err': 9e9}
pop = []            # dicts x,m,err,tag

def repair(x, m, maxiter=150):
    x = np.maximum(x, 0.0)
    # continuation: uniform scaling destroys response; step thickness down/up
    s = x.sum()
    if abs(s - TARGET) > 80: raise ValueError(f'sum mismatch {s:.0f}')
    if abs(s - TARGET) > 0.5:
        steps = int(np.ceil(abs(s - TARGET) / 4.0))
        for t in np.linspace(s, TARGET, steps + 1)[1:-1]:
            x, _ = slsqp_epi(x, m, target=float(t), maxiter=80)
            x = np.maximum(x, 0.0)
    y, _ = slsqp_epi(x, m, target=TARGET, maxiter=maxiter)
    y = np.maximum(y, 0.0); y[np.argmax(y)] += TARGET - y.sum()
    e, p, _ = metrics(y, m)
    return y, e, p

def evaluate(x, m, op, gen):
    y, e, p = repair(x, m, 120)
    coarse = e
    if e < 0.01072:
        y2, e2, p2 = repair(y, m, 500)
        if e2 < e: y, e, p = y2, e2, p2
    rec = dict(err=float(e), coarse=float(coarse), pow=float(p), n=int(len(y)),
               start=int(m[0]), op=op, gen=int(gen), t=round(time.time()-T0, 1))
    evals.append(rec)
    if e < best['err']:
        best.update(err=float(e), pow=float(p), n=int(len(y)), start=int(m[0]),
                    op=op, gen=int(gen))
        np.savez('round5b_best.npz', x=y, m=m)
        log('NEW BEST', json.dumps(best))
        if e <= 0.00999:
            np.savez('round5b_hit9800.npz', x=y, m=m)
            log('*** HIT <=0.00999 at 9800 ***')
    return dict(x=y, m=m.copy(), err=float(e), pow=float(p), tag=op)

# ---------- seeds ----------
seeds = []
x, m = load_stack('submission/stack.json'); seeds.append(('best53', x, m))
x, m = load_stack('submission/stack-round2.json'); seeds.append(('round2_59', x, m))
for f in sorted(glob.glob('round4_*_deep.npz')) + sorted(glob.glob('round4_*_polish.npz')):
    d = np.load(f); seeds.append((os.path.basename(f)[:-4], d['x'].astype(float), d['m'].astype(int)))
# needle-expanded variants of best53
x53, m53 = load_stack('submission/stack.json')
sc = needle_scores(x53 * TARGET / x53.sum(), m53)
top = np.argsort(-sc)
for k in [5, 10, 18, 26]:
    seeds.append((f'best53_needle{k}',) + expand_needles(x53, m53, top[:k], ndl=0.5))
if os.path.exists('round5b_pop.npz') and os.path.exists('round5b_results.json'):
    d = np.load('round5b_pop.npz'); res0 = json.load(open('round5b_results.json'))
    evals.extend(res0['history']); best.update(res0['best'])
    for i, pr in enumerate(res0['pop']):
        pop.append(dict(x=d[f'x{i}'], m=d[f'm{i}'], err=pr['err'], pow=0.715, tag=pr['tag']))
    log('resumed pop', len(pop), 'evals', len(evals), 'best', best['err'])
else:
    log('seeds:', [s[0] for s in seeds])
    for tag, x, m in seeds:
        ind = evaluate(x, m, 'seed:' + tag, 0)
        pop.append(ind)
        log('seed', tag, 'n=', len(x), 'start=', int(m[0]), 'err=%.6f' % ind['err'])

# ---------- mutation operators (all preserve alternation & sum) ----------
def op_insert_needle(x, m):
    k = rng.choice([1, 1, 2, 3, 5, 8])
    if rng.random() < 0.5:
        s = needle_scores(x, m)
        cand = np.argsort(-s)[:max(k * 3, 6)]
        idx = rng.choice(cand, size=min(k, len(cand)), replace=False)
    else:
        idx = rng.choice(len(x), size=min(k, len(x)), replace=False)
    ndl = float(rng.choice([0.02, 0.1, 0.5, 1.0, 2.0, 5.0]))
    return expand_needles(x, m, idx, ndl=ndl)

def op_delete_pair(x, m):
    if len(x) <= 41: return x, m
    k = rng.choice([1, 1, 2, 3])
    for _ in range(k):
        if len(x) <= 41: break
        order = np.argsort(x[1:-1]) + 1
        i = int(rng.choice(order[:max(3, len(order)//4)]))
        x = np.r_[x[:i-1], x[i-1] + x[i] + x[i+1], x[i+2:]]
        m = np.r_[m[:i], m[i+2:]]
    return x, m

def op_split_thick(x, m):
    cand = np.argsort(-x)[:10]
    i = int(rng.choice(cand)); frac = rng.uniform(0.05, 0.4)
    ndl = x[i] * frac; side = (x[i] - ndl) / 2
    return (np.r_[x[:i], side, ndl, side, x[i+1:]],
            np.r_[m[:i], m[i], 1 - m[i], m[i], m[i+1:]])

def op_block_swap(x, m):
    n = len(x); L = int(rng.integers(2, 12))
    for _ in range(20):
        a = int(rng.integers(0, n - L)); b = int(rng.integers(0, n - L))
        if a % 2 == b % 2 and abs(a - b) > L:
            y = x.copy(); y[a:a+L] = x[b:b+L]; y[b:b+L] = x[a:a+L]
            return y, m
    return x, m

def op_reverse(x, m):
    n = len(x); L = int(rng.integers(3, 16)) | 1
    a = int(rng.integers(0, max(1, n - L)))
    y = x.copy(); y[a:a+L] = x[a:a+L][::-1]
    return y, m

def op_flip_start(x, m):
    t = float(rng.choice([0.5, 2.0, 10.0, 40.0]))
    if rng.random() < 0.5:
        return np.r_[t, x], np.r_[1 - m[0], m]
    return np.r_[x, t], np.r_[m, 1 - m[-1]]

def op_block_scale(x, m):
    n = len(x); L = int(rng.integers(3, 20))
    a = int(rng.integers(0, n - L + 1))
    y = x.copy(); y[a:a+L] *= rng.uniform(0.92, 1.08)
    return y, m

def op_relocate(x, m):  # delete thinnest pair + insert needles elsewhere
    x, m = op_delete_pair(x, m)
    return op_insert_needle(x, m)

OPS = [('insert_needle', op_insert_needle, 3), ('delete_pair', op_delete_pair, 2),
       ('split_thick', op_split_thick, 2), ('block_swap', op_block_swap, 2),
       ('reverse', op_reverse, 1), ('flip_start', op_flip_start, 1),
       ('block_scale', op_block_scale, 1), ('relocate', op_relocate, 2)]
op_names = [o[0] for o in OPS]; op_fns = {o[0]: o[1] for o in OPS}
op_w = np.array([o[2] for o in OPS], float); op_w /= op_w.sum()

def crossover(p1, p2):
    # splice at same-parity index; rescale handled in repair
    a = int(rng.integers(2, len(p1['x']) - 2))
    cands = [b for b in range(2, len(p2['x']) - 2) if (p2['m'][b] == p1['m'][a])]
    if not cands: return p1['x'], p1['m']
    c1, c2 = np.cumsum(p1['x']), np.cumsum(p2['x'])
    near = sorted(cands, key=lambda b: abs(c2[b-1] - c1[a-1]))[:4]
    b = int(rng.choice(near))
    x = np.r_[p1['x'][:a], p2['x'][b:]]
    m = np.r_[p1['m'][:a], p2['m'][b:]]
    return x, m

def select(pool, keep=24):
    pool = sorted(pool, key=lambda d: d['err'])
    chosen, seen = [], set()
    for d in pool[:8]:
        chosen.append(d); seen.add(id(d))
    for lo, hi in [(40, 55), (56, 70), (71, 90), (91, 130)]:
        cnt = 0
        for d in pool:
            if id(d) in seen or not (lo <= len(d['x']) <= hi): continue
            chosen.append(d); seen.add(id(d)); cnt += 1
            if cnt >= 3: break
    for d in pool:
        if len(chosen) >= keep: break
        if id(d) not in seen: chosen.append(d); seen.add(id(d))
    return chosen[:keep]

pop = select(pop)
gen = 0
while time.time() - T0 < TIME_BUDGET:
    gen += 1
    children = []
    for _ in range(16):
        if time.time() - T0 >= TIME_BUDGET: break
        # parent: tournament
        cand = [pop[i] for i in rng.integers(0, len(pop), 3)]
        parent = min(cand, key=lambda d: d['err'])
        if rng.random() < 0.18:
            other = pop[int(rng.integers(0, len(pop)))]
            cx, cm = crossover(parent, other); op = 'crossover'
            if len(cx) > 118 or len(cx) < 40: continue
        else:
            op = str(rng.choice(op_names, p=op_w))
            cx, cm = op_fns[op](parent['x'].copy(), parent['m'].copy())
            if rng.random() < 0.25:  # double mutation
                op2 = str(rng.choice(op_names, p=op_w))
                cx, cm = op_fns[op2](cx, cm); op += '+' + op2
            if len(cx) > 118 or len(cx) < 40: continue
        # prune near-zero layers occasionally to keep topology clean
        if rng.random() < 0.3:
            cx, cm = prune(cx, cm, minx=0.005)
        try:
            children.append(evaluate(cx, cm, op, gen))
        except Exception as ex:
            log('eval fail', op, repr(ex)[:120])
    pop = select(pop + children)
    errs = sorted(d['err'] for d in pop)
    log(f"gen {gen} evals={len(evals)} pop_best={errs[0]:.6f} pop_med={errs[len(errs)//2]:.6f} "
        f"global_best={best['err']:.6f} n={best['n']} start={best['start']} op={best['op']}")
    # checkpoint
    allerr = np.array([e['err'] for e in evals])
    res = dict(route='ga_lns', evals=len(evals), generations=gen,
               best=best, elapsed=round(time.time()-T0, 1),
               err_stats=dict(min=float(allerr.min()), p10=float(np.percentile(allerr, 10)),
                              p25=float(np.percentile(allerr, 25)), median=float(np.median(allerr)),
                              p75=float(np.percentile(allerr, 75))),
               pop=[dict(err=d['err'], n=int(len(d['x'])), start=int(d['m'][0]), tag=d['tag']) for d in pop],
               history=evals)
    json.dump(res, open('round5b_results.json', 'w'), indent=1)
    np.savez('round5b_pop.npz', **{f'x{i}': d['x'] for i, d in enumerate(pop)},
             **{f'm{i}': d['m'] for i, d in enumerate(pop)})
    if best['err'] <= 0.00999:
        log('stopping: hit'); break

log('DONE evals=', len(evals), 'gens=', gen, 'best=', json.dumps(best))
