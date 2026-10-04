# Phase 1 specification

**Status: decision template; not an approved implementation plan.** Tracks [issue #4](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/4). Complete after reviewing the Phase 0 investigations; make Phase 1 smaller than the original proposal.

## 1. Research question

Candidate: does a minimal recurrent QT model yield useful bistable-switching behavior and held-out Koopman prediction compared with a matched conventional model?

Final wording: **pending team decision**.

## 2. What literature establishes

Use [PRIOR_ART_PHASE0.md](PRIOR_ART_PHASE0.md) to identify supported QT, competition/adaptation/noise, Koopman, and topology precedents. Attach source evidence; do not treat the seed bibliography as a completed review.

## 3. What remains uncertain

QT benefit beyond conventional nonlinearities; robustness of switching; useful finite observable closure; incremental value of TDA; specific novelty relative to the closest existing models.

## 4. Proposed QT architecture

Pending the source-equation/code audit in [QT_KOOPMAN_PHASE0.md](QT_KOOPMAN_PHASE0.md). Select one baseline and justify modifications.

## 5. Biological dynamics

Start from [BIOLOGICAL_DYNAMICS_PHASE0.md](BIOLOGICAL_DYNAMICS_PHASE0.md). Decide which leak, adaptation, competition, excitation, and noise terms are essential before implementation.

## 6. State X(t)

Proposed `[V(t), a(t)]`, plus any audited memory/oscillator states needed for closure. Decide units, input representation, initialization, and readout.

## 7. Observables Z(t)

State/population features first; causal delays next. Decide dimension, normalization, dictionary/rank selection, and reconstruction map. Fit preprocessing on training data.

## 8. Koopman plan

Compare simple DMD and a justified delay/EDMD variant. Define held-out trial splits, forecast horizons, input treatment, regularization, mode/timescale interpretation, and failure checks.

## 9. TDA, if retained

One limited ablation: define trajectory window, distance, filtration, H0/H1 summaries or vectorization, and cost. Check added value at comparable feature dimension. TDA remains conditional.

## 10. Conventional control

Use the same stimulus/input, state count, recurrence, time constants, noise protocol, fitting budget, and readout wherever possible; change the activation mechanism under comparison.

## 11. Ablations

Candidate comparisons: conventional/QT activation; adaptation on/off; noise regimes; state/delay observables; optional topology. Select a small set before sweeping parameters.

## 12. Success and failure

Agree quantitative criteria for switching plausibility, prediction, robustness, and complexity. Include a meaningful negative result: conventional baselines or simple features may suffice. Thresholds and statistical comparison: **pending**.

## 13. Explicit exclusions

Hypergraphs, hardware implementation, group decisions, full biological realism, claims of biological quantum computation, and unbounded combinations of observables.

## 14. Novelty uncertainties

Complete the direct/intersection prior-art audit and compare against the nearest dynamical QT and neural Koopman work. Record evidence that would require changing the question.

## Approval checklist

- [ ] Phase 0 documents reviewed.
- [ ] One initial stimulus and input mapping selected.
- [ ] Baseline and smallest dynamical extension specified.
- [ ] Equations, parameters, integrator, and seed protocol defined.
- [ ] Metrics, splits, ablations, and stopping criteria agreed.
- [ ] Dependencies/runtime selected for an actual implementation.
- [ ] Team agrees to proceed with the narrowed experiment.
