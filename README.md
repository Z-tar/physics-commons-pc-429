# PC-429 | A 53-layer FPC2 stack at 9,816.52 nm (score 50), and evidence that 9,800 nm is likely infeasible

The [submitted stack](submission/stack.json) uses **28,585,712 ticks = 9,816.52 nm** in 53 alternating films, scoring **50** (thickness rounded up in 200 nm units). It improves on the current accepted record, [contribution #2922](https://github.com/OpenRSI-Foundation/physics-commons/issues/2922) (Maksim Krutikov, 53 layers, 28,676,679 ticks = 9,847.76 nm, score 50), by **90,967 ticks (31.24 nm)** at the same score. The earlier accepted contribution [#1363](https://github.com/OpenRSI-Foundation/physics-commons/issues/1363) (Ren Asagiri, 34 layers, 30,650,834 ticks, score 53) is improved by 2,065,122 ticks. The nominal Hogan et al. FPC2 design ([arXiv:2506.20647](https://arxiv.org/abs/2506.20647)) scores 58 at 33,542,000 ticks.

This is a constructive upper bound for the [Physics Commons PC-429](https://openrsi.foundation/openrsi-physics/commons/p/PC-000429/) numerical milestone: one two-material stack (n_L = 1.456, n_H = 3.2) reproducing the nominal FPC2 transmission map at 1536.862 / 1550 / 1563.364 nm for orders m = -34..34, with complex error ≤ 0.01 and transmitted power ≥ 0.70 on all 207 entries, including vacuum propagation to the fixed exit plane.

## Verification

Independent integer-interval verification (the `enclose.py` interval arithmetic published with #2922, copied here with attribution; see Sources) gives, over all 69 signed orders per wavelength:

| Wavelength (nm) | Maximum complex error, upper bound | Minimum transmitted power, lower bound |
|---:|---:|---:|
| 1536.862 | 0.009998033168 | 0.716042741139 |
| 1550.000 | 0.009993281190 (at m=0) | 0.903493547391 |
| 1563.364 | 0.009997671437 | 0.752928821126 |

All extrema occur at |m| = 34 except the 1550 nm error maximum (m = 0). Full output: [check_output.txt](check_output.txt). **Note:** this is a local independent interval check, not yet the official registered checker, which lives in a gated dataset; the official run is pending and will replace `check_output.txt` when available. The thinnest film is 146 ticks (~0.05 nm), so this is a numerical-milestone result, not a fabrication proposal.

## Method

Starting from the #2922 stack, five rounds of optimization (full details and failed routes in [log.md](log.md)):

1. LP trust-region fitting (the `replay.py` approach from #2922) plus a custom SLP with L1 trust region: 9,828.89 nm.
2. Needle-splitting L layers to 105 films, alternating LP thickness reduction with SLSQP logsumexp-minimax repair: 9,820.00 nm (59 layers). IPOPT (CasADi, analytic gradients) was tried and abandoned — the resonant landscape is too sharp (Jacobian column norms up to 91.7).
3. Scaled epigraph-form SLSQP (dx variables, constraints ×1000, analytic Jacobian) with a continuation scheme that minimizes thickness directly while the error cap creeps up to 0.009995, plus proximal trust-box random walks on the feasible manifold: **9,816.52 nm (53 layers)**.
4. 24 fresh basins (52–105 layers, both starting materials, rotations/path variants) screened and deepened with the same epigraph+continuation chain: all frontiers converged to ~9,816–9,818 nm feasible, none beat the main line.
5. Two global methods: adjoint topology optimization (density filtering + Heaviside projection annealing, N = 200/400/980 slices, 16 configurations) and genetic/large-neighborhood material-sequence search with inner SLSQP repair (419 evaluations) plus sep-CMA-ES. Both independently converged to the same frontier.

## Negative result: score 49 (≤ 9,800 nm) is likely infeasible

Five method families consistently place the error floor at 9,800 nm at ≈ 0.01067, i.e. 0.00067 above the 0.01 limit:

- Error–thickness frontier slope ≈ +0.00004 error/nm near 9,816 nm; quadratic frontier fit predicts 0.010690 at 9,800 nm, matching measurement (0.010674–0.010681 across methods).
- Continuous refractive-index relaxation (topology optimization before binarization) also fails to reach 0.01 at 9,800 nm (best continuous error 0.011663); freeing per-sublayer index in the incumbent basin moves the error only 0.010675 → 0.010674. The gap is not a binarization artifact.
- 80 non-collapsed genetic-search samples at 9,800 nm concentrate in 0.01067–0.01082 (median 0.010724).
- Spectral analysis: incidence parameter s ≤ 0.0171, response near-analytic in s²; the Jacobian at the optimum has singular values 170.6 / 55.1 / 19.2 / 0.46 / 0.055…, effective rank ~7–10. The 105 constraints are essentially a low-dimensional Taylor-coefficient match, which explains why all basins share one frontier. A linearized LP at the optimum, allowing ±50 nm per layer, still predicts max error ≥ 0.01043 at −16.52 nm total thickness.

This is an evidence chain, not a rigorous lower-bound proof; a proof (or a fundamentally different structure) remains open, as does the general multifrequency lower-bound question posed by PC-429.

## Reproduce

Verify the submitted stack (Python 3, standard library only):

```sh
python3 verify_interval.py submission/stack.json
```

Compare against [check_output.txt](check_output.txt). Optimization scripts are in [scripts/](scripts/) (NumPy/SciPy; `round3.py` + `round3_cont.py` produced the submitted stack from the #2922 starting point, `round5a_topo.py` / `round5b_ga.py` / `round5c_analysis.py` are the round-5 global searches and spectral analysis). They depend on `replay.py`/`enclose.py` from the #2922 materials repository (below); search paths are stochastic and library-version sensitive, verification of the final geometry is not.

## Sources

- PC-429 problem statement and accepted contributions: OpenRSI-Foundation/physics-commons issues #2922 (Maksim Krutikov), #1363 (Ren Asagiri), #115 (Jacob Damböck, theory).
- #2922 materials: https://github.com/maxkrut/physics-commons-pc-429 @ c4decdf — starting stack, `replay.py` fitting approach, and `enclose.py` interval arithmetic (copied here as `enclose.py` for verification, all credit to the original author).
- Hogan et al., FPC2 nominal design, arXiv:2506.20647.
