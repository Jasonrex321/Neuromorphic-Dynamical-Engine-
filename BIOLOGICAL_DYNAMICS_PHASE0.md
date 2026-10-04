# Minimal biological dynamics — Phase 0

**Status: candidate model and reading outline; mechanism assessment pending.** Tracks [issue #2](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/2).

## 1. Minimal candidate model

Begin with two competing populations before a large spatial network. A provisional continuous-time formulation is:

```text
tau_V * dV_i/dt = -(V_i - V_rest,i) + I_i(t) + sum_j W_ij*y_j - a_i + eta_i(t)
tau_a * da_i/dt = -a_i + beta_i*y_i
y_i = f(V_i)
```

Use a conventional activation for the control model and the verified QT transmission function for the QT comparison. The stochastic term is a placeholder: specify whether noise is an SDE diffusion or a finite-correlation input before simulation. This equation alone does not define a noise law or discretization.

## 2. Variable glossary

| Symbol | Meaning |
| --- | --- |
| `V_i` | Membrane-like population state, with normalization/units to be decided |
| `V_rest,i` | Resting level |
| `tau_V`, `tau_a` | State and adaptation time constants |
| `I_i(t)` | Stimulus input |
| `W_ij` | Signed influence from population j to i |
| `y_i` | Population output |
| `a_i`, `beta_i` | Adaptation state and strength |
| `eta_i(t)` | Noise input requiring an explicit stochastic definition |
| `f` | Conventional or source-verified QT activation |

## 3. Mechanism classification

These are questions to answer, not settled classifications.

| Mechanism | Assessment needed |
| --- | --- |
| Leakage | Effect on timescale, persistence, and numerical stability |
| Mutual/lateral inhibition | Whether it supports meaningful competition for the selected stimulus/readout |
| Recurrent excitation | Whether stable percepts require it or a simpler model suffices |
| Adaptation | Whether switching statistics improve beyond noise-only dynamics |
| Noise | Whether irregular dwell times require it and how its law affects results |
| Spatial kernel | Whether a two-population model already answers the question |
| Higher-order/hypergraph interactions | Deferred; outside the minimal model |

## 4. Strong starting references

1. [Wilson–Cowan population dynamics](https://doi.org/10.1016/S0006-3495(72)86068-5)
2. [Amari lateral-inhibition fields](https://doi.org/10.1007/BF00337259)
3. [Laing–Chow rivalry model](https://doi.org/10.1023/A:1014942129705)
4. [Noise-induced attractor alternations](https://doi.org/10.1152/jn.00116.2007)
5. [Noise/adaptation balance](https://doi.org/10.1007/s10827-008-0125-3)
6. [Levelt propositions](https://doi.org/10.1016/j.visres.2015.02.019)
7. [Mutual inhibition limitations](https://doi.org/10.1152/jn.00228.2011)
8. [Necker-cube network model](https://doi.org/10.1007/s11571-019-09565-6)
9. [Long-term priors and feedback](https://doi.org/10.1038/s41467-021-26544-w)
10. [Layered cortical reversal dynamics](https://doi.org/10.1038/s41598-025-20811-2)
11. [V1 lateral inhibition](https://doi.org/10.1038/s41593-025-01888-4)
12. [Necker/Rubin perceptual experiments](https://doi.org/10.1073/pnas.1221945110)

## 5. Existing models to compare

Assess adaptation-driven competition, noise-driven attractor transitions, and combined mechanisms. Use binocular-rivalry results as comparators while checking transfer to the chosen Necker/Rubin stimulus.

## 6. Expected qualitative behavior

Hypotheses to test: competition creates dominant states; leakage sets response times; adaptation may destabilize prolonged dominance; noise may induce irregular transitions. Map actual regimes rather than assuming every parameter setting switches.

## 7. Parameters to specify

Time constants, activation/transmission parameters, self-excitation/cross-inhibition, adaptation strengths, stimulus drive, noise amplitude/correlation, initial conditions, readout thresholds, integration scheme/time step, and trial duration.

## 8. Modeling assumptions

Population abstraction, stimulus-to-input mapping, state closure, noise interpretation, and readout convention must be explicit. Reproducing switching alone does not demonstrate biological mechanism or behavioral validity.

## 9. First implementation recommendation

Provisional: two competing leaky populations with an optional adaptation/noise ablation and a conventional/QT activation comparison. Final recommendation and mechanism classifications await the literature review and QT audit.
