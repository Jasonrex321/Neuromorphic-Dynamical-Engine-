# Phase 1: predict a Duffing well switch

> **Given recent position and known drive phase, does QT activation improve a Koopman model’s prediction of Duffing well switches over the next drive period compared with sigmoid activation?**

**Recommendation:** Run one small, preregistered comparison. Use the oscillator as a classical test of two-state switching. Do not invest in the full recurrent network before this test. The exploratory result favors the ordinary activation and the direct forecast.

## What the experiment measures

Use the accepted pilot's equation: `x' = v`, `v' = x - x^3 - 0.2 v + 0.3 cos(theta)`, `theta' = 1.2`. Fix amplitude at 0.3 for the primary test. One drive period is about 5.236 time units. Give each model the same recent position readings and the current known phase as cosine and sine. Hide velocity, future positions, and trajectory identity. Use amplitude 0.2 separately as a low-switch control; do not average it into the primary result.

- **Start in a well:** Score an origin only if `x <= -0.4` or `x >= +0.4`. This eligibility rule uses information available at the origin. Keep barrier-region samples when fitting the dynamics.
- **Count a switch:** Starting from the observed well, predict the next 16 positions at intervals of one-sixteenth of a drive period. A switch happens if any of those positions reaches the opposite threshold. Between thresholds, keep the last label. This counts entering the other well even if the trajectory returns before the end of the period. Apply exactly the same rule and grid to forecasts and reference trajectories.
- **Primary score:** Average the miss rate and false alarm rate with equal weight (balanced switch error; lower is better). Compute each rate within eligible trajectories, then average those trajectory rates, giving each independent trajectory/family equal weight. A model that always says “stay” gets 50% balanced error when both classes are present. Also report position RMSE, error in well occupancy across the horizon, counts in each direction, and first-switch timing error on matched events alongside misses and false alarms.

## What Mathematica checked

The Wolfram Language kernel 15.0.1 executed [27 passing tests](analytic_checks.json). The [check script](assumption_checks.wl) contains both the derivations and the numerical examples.

1. **Two wells are real; two forced attractors are a separate claim.** With no forcing, the potential is `U(x) = x^4/4 - x^2/2`: stable minima at ±1, saddle at 0, and barrier height 0.25. A frozen drive value `f` changes stationary positions to the roots of `x^3 - x - f = 0`; the discriminant is `4 - 27 f^2`. Both amplitudes remain below the critical tilt 0.384900. The middle root stays between −0.4 and +0.4; the outer minima lie outside those thresholds. This gives a defensible measurement rule. The thresholds do not represent the driven system's dynamical basin boundary. Repeated crossings do not by themselves establish chaos, a pair of attracting orbits, or stationary dwell statistics.
2. **The forcing supplies energy.** For `H = v^2/2 + U(x)`, `H' = -0.2 v^2 + A v cos(theta)`. The unforced dissipative oscillator cannot sustain switches by itself indefinitely. The forced benchmark does not reproduce alternations under a constant ambiguous image; it isolates an observable transition between two regions. Do not fit Levelt laws or infer perceptual adaptation from this benchmark.
3. **The observation choice matters.** With known phase, `x` and its time derivative give the physical state locally; the observability determinant for `(x, theta, x')` is −1. This is a statement about differentiable position, not a proof that a particular sampled or noisy history is sufficient. Two solutions with `x(0)=0.5`, the same phase, and velocities −1 and +1 had positions −0.1915 and +1.5413 at time 1. More strongly, two solutions had **identical 256 left labels and the same known phase**, but only one switched in the next period. The fixed initial conditions for that example are recorded in the checks. A labels-only study can still predict conditional probabilities; it cannot assume a unique future from that observation history.
4. **Phase has an exact update; the remaining lift is approximate.** The cosine/sine pair rotates by `2*pi/16` per forecast step. Dropping sine prevents an autonomous phase update in general. Differentiating the polynomial observable `x^2 v` produces a term `-x^5`, outside a cubic dictionary. This disproves exact closure of that proposed dictionary, not the existence of every possible linear embedding. Check rollout error, not just one-step fit or attractive eigenplots.
5. **QT is an activation, not Duffing's switching mechanism.** Write `e=E/V0` and `b=a sqrt(2mV0)/hbar`. The P01 Appendix A transmission curve is `[1+sinh^2(b sqrt(1-e))/(4 e (1-e))]^-1` below the barrier and `[1+sin^2(b sqrt(e-1))/(4 e (e-1))]^-1` above it. Use the limits `T(0)=0` and `T(1)=4/(4+b^2)`. Both branches have the same derivative at 1; symbolic differentiation agrees with the published energy derivatives. The check of the composite activation also includes the derivative of the input-to-energy mapping. Max finite-difference discrepancy at the tested energies: `7.74e-10`. A sigmoid energy map restricted to `0<e<1` cannot test above-barrier behavior. Use `e=log(1+exp(s))/log(2)` and fixed `b=1` in this trial; call it a QT-inspired adaptation of P01, not a source-faithful optical classifier. For small `b`, the leading correction is `-b^2/(4e)` at fixed positive energy. A positive result against a sigmoid would motivate a smooth rational, shape-matched control before crediting any special feature of the transmission curve.

## Smallest architecture and permutations

Use one hidden feature layer; fit the linear forecast by ridge regression. This directly tests the QT part of the QTDNN idea and is cheap to reproduce. It is a fixed neural dictionary, not a trained deep network.

1. Build the input `q = [x(k), x(k-16), ..., x(k-240), cos(theta), sin(theta)]` from the last 256 samples. Normalize the 16 position entries with one mean and standard deviation fitted on training data. Leave phase unscaled.
2. Create 16 hidden features from `W q + b0` with fixed seeded weights and biases. The QT and sigmoid runs use the **same** `W`, biases, dimensions, input scaling, sample pairs, and validation budget. Standardize hidden coordinates using training data only. Use the activation formulas above and a conventional logistic sigmoid.
3. Fit one `35 × 35` phase-aware EDMD matrix on `[1, 16 position delays, 16 hidden features, cos(theta), sin(theta)]`. Keep the constant, exact delay shifts, and known phase rotation fixed. Learn the other coordinates. Initialize from observed history once and apply the matrix 16 times. Read position from the first position coordinate. Do not feed in the true future history or recompute the neural features at each step.
4. For the direct controls, regress the same initial features onto the 16 future positions in one shot. No repeated matrix update is used. This tests whether the Koopman version is practically preferable to a direct forecast; the two forecast heads have different parameter counts and fitting targets, so do not interpret the contrast as an isolated causal effect of “Koopman theory.”

| Activation | Repeated linear update | Direct forecast |
|---|---|---|
| Sigmoid | **Primary control** | Check whether the linear rollout is useful |
| QT transmission | **Primary candidate** | Check QT without the rollout restriction |

Also score a stay-in-well predictor, phase-aware delay DMD, and phase-aware cubic EDMD (same 35 coordinates as the QT arm). Include the known Duffing equation initialized with a causal estimate of velocity as a physics reference. That reference uses knowledge of the equation denied to the data-driven predictors; it shows how easy this particular synthetic task can be when the physics is known. Recurrence, adaptation, noise, 32 units, learned dictionary training, and topology change additional factors and are separate future hypotheses. If the project must use trainable QT weights, first repeat the same paired comparison with a tiny trained dictionary and the same input, budget, rollout and held-out data rules; the fixed-feature result does not settle that extension.

## What the executed microbenchmarks found

Mathematica generated **20 separate trajectories** at amplitude 0.3 (8 train, 4 validation, 8 test), with 520 fitting pairs and 392 eligible test origins. Those origins overlap; eight trajectories, not 392, are the held-out units. The script tested three matched feature seeds and selected ridge strength on validation. A second, 30-digit Runge–Kutta solve matched all sampled well labels; maximum position difference was 3.68e-7. Scoring on the coarser forecast grid changed none of the sampled well-label sequences in the eligible test windows compared with labelling the full grid first.

| Method | Balanced switch error | Position RMSE |
|---|---:|---:|
| Stay in current well | 50.0% | 0.845 |
| Phase-aware delay DMD | 41.3% | 0.482 |
| Phase-aware cubic EDMD | 38.4% | 0.458 |
| Sigmoid + Koopman | 34.7% | 0.455 |
| QT + Koopman | 42.1% | 0.495 |
| Sigmoid + direct forecast | 25.0% | 0.430 |
| QT + direct forecast | 36.5% | 0.502 |
| Known physics, same coarse position samples | 3.6% | 0.119 |
| Known physics, last three native samples | 0.0% | 0.00043 |

The learned results above are means across matched seeds where applicable; QT had higher switch error than sigmoid in all three paired Koopman runs and in all three paired direct runs. The same-grid physics reference uses a three-point backward difference for velocity; it does not read stored velocity. The native-grid reference uses more recent samples than the coarse features. These are exploratory outcomes for one small data draw, feature design and activation setting. They provide **no evidence of a QT benefit in this setup** and do not settle other QT architectures. In the unoptimized kernel implementation, evaluating 1,001 scalar inputs took about 6.6 ms for QT and 1.2 ms for sigmoid; these are local timing diagnostics, not a deployment speed comparison.

### The released pilot cannot answer the switch question

Mathematica read the accepted paired HDF5 exports. At ±0.4, using all listed origins for the coverage audit:

| Task | Train windows with switch / total | Validation | Test | Distinct test switches |
|---|---:|---:|---:|---:|
| A = 0.2 | 45 / 608 | 8 / 102 | 0 / 94 | 0 |
| A = 0.3 | 159 / 474 | 19 / 54 | 8 / 46 | 1 |

With the origin-in-well rule, the A = 0.3 test has 6 positive windows among 42, still all from the same event. Each test split has one initial-state family. DP8 and IRKGL16 agree on event identities at thresholds ±0.1, ±0.25 and ±0.4. Solver repeats do not add independent evidence. This is a limitation of test coverage, not a failure of numerical acceptance.

## What to do next

- **Owen and Pranav:** Generate fresh A = 0.3 trajectories and make a coverage table before model fitting. Use a documented seed and initial-condition distribution (the exploratory range was x0 ∈ [−1.5, 1.5], v0 ∈ [−1, 1], phase uniform on [0, 2π)). Split whole families before making windows; keep paired solver runs together. Verify solver agreement and count distinct events and families in both directions. Start with 64/16/32 independent families as a working allocation, then size the final holdout using train/validation variability and the proposed effect margin. This allocation is not a power guarantee. If either switch/no-switch class lacks adequate independent families, expand the data by a predeclared rule before model scoring. Hold out the fresh test predictions until the protocol is frozen.
- **Bryson and Jack:** Reproduce the kernel benchmark, freeze the two matched activation arms and the controls, and score them on the same unseen trajectories. Use a short, fixed seed list, the same ridge grid, and validation-only choices. Use one-period-spaced test origins where practical to reduce overlap, and report results by family even then. AI can help implement and check the experiment; each pair should independently rerun the relevant script and verify the label alignment by hand on two windows.

**Decision rule to freeze before fresh testing:** Let improvement be sigmoid minus QT balanced switch error, averaged over matched feature seeds. Use a paired bootstrap over whole test families (never windows or feature seeds as independent units) for a 95% interval. A suggested minimum useful improvement is **5 percentage points**. Advance the QT branch only if the point estimate reaches that margin, the lower interval bound is above zero, and the combined model remains competitive against the strongest predeclared classical data-driven control. If the upper bound is below 5 points, report no practically useful gain under the tested setup. Otherwise report an inconclusive result; do not retune from the test set. The sign and size of the estimate matter even when the result is negative.

## Why this contribution is narrow

- **P01, PDF pp. 3–4 and Appendix A:** the optical sequence is generated by reinitializing and retraining the classifier; it is not a single fixed model evolving through time. P02, §2.2 and Appendix A, simulates wavefunction dynamics; its §4 image network is a different construction. The [QT network tutorial](https://www.mdpi.com/2227-7080/13/5/183) already gives QT RNN and reservoir precedents.
- **P05–P07, P12, P16, P55, P57–P58:** human alternation involves experimental conditions and measurements absent from Duffing. Adaptation and noise can generate similar switching traces by different mechanisms. Perceptual feedback and gradual transition evidence add reasons not to infer a mechanism from two labels. [Shpiro et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2913428/) and [Araki et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7090121/) offer concrete competing accounts.
- **P23 §4, P32 §IV.A:** both EDMD and a neural learned dictionary have already been applied to the **unforced** Duffing oscillator. [Data-driven linearization §5.3](https://link.springer.com/article/10.1007/s11071-024-10026-x) also studies a **forced** Duffing response in a different regime. P24 limits claims about finite state-containing invariant subspaces; P25–P28 motivate delay, rollout and input-aware comparisons. The defensible contribution is the paired QT-versus-sigmoid test on a defined switch forecasting task, irrespective of the outcome.

[Paper-by-paper reading ledger](LITERATURE_SCREEN.md) · [Pilot audit](accepted_pilot_audit.json) · [Microbenchmark results](microbenchmark_results.json) · [Higher-precision recheck](numerical_recheck.json)

To reproduce, paste these lines into a Mathematica notebook and evaluate them in order:

```wolfram
SetDirectory["X:/School/NN Project/Phase_0_Reading_Pack/Phase1_Review"];
Get["assumption_checks.wl"]
Get["audit_accepted_pilot.wl"]
Get["microbenchmarks.wl"]
Get["numerical_recheck.wl"]
```

The audit reads the existing accepted exports without changing them; each script saves its own JSON output.
