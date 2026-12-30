# PC-429 work log

Goal: beat the accepted record #2922 (53 layers, 28,676,679 ticks = 9,847.76 nm, score 50) and, if possible, reach score 49 (≤ 9,800 nm = 28,537,600 ticks). Constraints: error ≤ 0.01, power ≥ 0.70 on all 207 entries (3 wavelengths × orders −34..34), ≤ 128 alternating films, integer ticks (2912 ticks/nm). All candidate results below were checked with the independent integer-interval verifier from the #2922 materials (`enclose.py`); the official registered checker is in a gated dataset and has not been run yet.

## Round 1 — LP/SLP from the record stack → 9,828.89 nm

- Reproduced #2922 exactly with its own verifier (error 0.009104987180, power 0.716877970427).
- LP trust-region fitting (replay.py `fit()`) with epsilon relaxed to 0.0098 reached 9,830 nm feasible; a custom SLP (L1 trust region, merit penalty, correction step) reached 9,828.89 nm, interval-verified (error ≤ 0.009853418363, power ≥ 0.716760715173).
- Failed: splitting L layers to 105 films, needle-insertion scans, uniform stacks (40–128 layers), SLSQP/trust-constr, IRLS, ~60 randomized pipeline variants. At 9,800 nm every basin sat at error 0.0108–0.0114; error binds first (worst at |m| = 34, edge wavelengths), power always ≥ 0.71. Landscape is extremely sharp: σ = 1 nm random per-layer perturbation destroys the response, so random/evolutionary search is useless without repair.

## Round 2 — IPOPT and new topologies → 9,820.00 nm

- IPOPT via CasADi 3.8.2 (analytic gradients; constrained, penalty, and fixed-thickness formulations): repeatedly hit iteration limits and drifted infeasible; best error at 9,800 nm ≈ 0.0127, worse than the LP/SLP frontier. Jacobian column norms reach 91.7. Verdict: IPOPT unsuited to this landscape.
- What worked: needle-split L layers to 105 films → LP thickness reduction → SLSQP logsumexp-minimax repair, chained: 9,824 nm then 9,820.00 nm feasible (59 layers after pruning, error ≤ 0.009958673170, power ≥ 0.716165771949). 9,816 nm stuck at error ≈ 0.01010.
- Basin hopping: 32 perturbations (σ = 0.3–3 nm) repaired to 9,800–9,816 nm, errors 0.01009–0.01081, none feasible. Frontier: 9,800 → 0.01077, 9,812 → 0.01027, 9,816 → 0.01009, 9,820 → 0.00995 (slope ≈ +0.00004/nm).
- New topology families (59 configurations): uniform/chirped/sinusoidal multi-starts (error floor ≈ 0.0146 near 9,800 nm); crude topology relaxation + binarization (fell into the Bragg stop band, error ≈ 1.0); nominal-stack split/merge variants (best feasible only 10,000 nm). None competitive.

## Round 3 — epigraph SLSQP + continuation → 9,816.52 nm (submitted)

- Key improvement: scaled epigraph-form SLSQP (dx variables, constraints ×1000, analytic Jacobian). At fixed 9,818 nm it reached error 0.009964 where the unscaled form gave 0.010006.
- Continuation minimizing thickness directly, error cap creeping up in ~6e-6 steps to 0.009995: 9,817.80 → 9,816.64 → 9,816.56 nm, each interval-verified. Proximal trust-box random walks on the feasible manifold (8 perturbations + continuation) polished to **9,816.52 nm, 53 layers, 28,585,712 ticks** (error ≤ 0.009998033168, power ≥ 0.716042741139). Repeated walks return to ≈ 9,816.52 nm: this basin's frontier has converged.
- Failed: error-weighted minimax (weighting binding entries backfires), power-floor relaxation (power constraint is never active; results bit-identical), logsumexp repair (worse than epigraph), 127-layer LP minimax, nominal/reversed/scaledalternate-topology starts (best 11,450 nm), needle expansion beyond ~99 layers (integerization explodes: forcing a zero layer to 1 tick destroys the design; near-zero layers must be pruned/merged first, and ~5e-6 error margin must be reserved for the interval upper bound).

## Round 4 — 24 fresh basins → none beat the main line

- Starts: nominal-stack needle subsets (52–96 layers), prepend-H/append-L starting-material variants, cell rotations, path variants, random needle expansion of the incumbent. Screened with the epigraph fixed-thickness chain 11,200 → 9,900 nm (a too-large first step collapses most basins to error ~1; uniform starts fall in the Bragg stop band).
- Top 8 basins deepened to 9,800 nm: errors 0.010724–0.013268, all worse than the main basin's ≈ 0.01068. Best two polished by continuation + needle re-expansion: 9,817.38 / 9,817.24 nm continuous, still thicker than 9,816.52 nm.
- All 24 basins share one frontier: feasible ≈ 9,816–9,818 nm, 9,800 nm error 0.0107 ± 0.0002.

## Round 5 — global methods + spectral analysis → same wall

- Adjoint topology optimization done properly: equal slices N = 200/400/980, fixed 9,800 nm, conic density filter, Heaviside projection annealing β = 1→128, analytic adjoint gradients (finite-difference checked to ~1e-9), inverse-residual objective to avoid gradient death inside the stop band. 16 configurations. Best polished error at 9,800 nm: 0.010681 (47 layers); thinnest feasible 9,816.53 nm — 12 ticks thicker than the submitted stack. Crucially, the continuous relaxation itself never reaches 0.01 at 9,800 nm (best continuous error 0.011663), and freeing per-sublayer refractive index in the incumbent basin moves error only 0.010675 → 0.010674: grayscale freedom is worth almost nothing here.
- Genetic / large-neighborhood material-sequence search (16 seeds, 9 mutation operators, inner epigraph-SLSQP repair at fixed 9,800 nm, 419 evaluations, 28 generations): minimum error 0.010674139, only 1.3e-6 better than its seed. 80 non-collapsed samples concentrate in 0.01067–0.01082 (median 0.010724). sep-CMA-ES (26-dim Fourier parameterization, 266 evaluations): no improvement.
- Spectral analysis: s = w·m/period ≤ 0.0171, response near-analytic in s². Jacobian singular values at the optimum: 170.6 / 55.1 / 19.2 / 0.46 / 0.055…, effective rank ~7–10 — the 105 constraints are a low-dimensional Taylor match, explaining the universal frontier. Quadratic frontier fit predicts 0.010690 at 9,800 nm (measured 0.010674–0.010681). Linearized LP with ±50 nm/layer trust box still predicts max error ≥ 0.01043 at −16.52 nm.

## Conclusion

Submitted: 53 layers, 28,585,712 ticks = 9,816.52 nm, score 50, 31.24 nm thinner than #2922 at the same score. Score 49 (≤ 9,800 nm) requires error ≤ 0.01 where five method families consistently find a floor of ≈ 0.01067; we conjecture 9,800 nm is infeasible in this model. This is evidence, not a proof.
