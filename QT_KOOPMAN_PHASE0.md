# QT architecture and Koopman feasibility — Phase 0

**Status: starter outline; full-text audit and reproduction pending.** Tracks [issue #1](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/1).

## 1. Existing QT architecture

Begin with Maksymov's [published QT-DNN](https://doi.org/10.1063/5.0225771) and [QT-oscillator work](https://doi.org/10.3390/e28060697). Compare activation/transmission, connection structure, readout, internal state, and time dependence. Do not assume the original classifier and newer oscillator model have identical dynamics.

| Question | Evidence to record |
| --- | --- |
| What exactly is the QT transmission function? | Equation number, variables, parameter domain, numerical behavior |
| What changes in time? | Within-trial states versus weights during training |
| What recurrence already exists? | Connection/oscillator equations and demonstrated behavior |
| What code is available? | Official URL, version/license, reproduction instructions |
| What would our extension add? | Explicit difference supported by the audited source |

## 2. Relevant equations and variables

Pending: transcribe the published equations with source locators and explain every variable. Keep the QT transmission law unset until verified; do not substitute a convenient activation and call it the published baseline.

## 3. Demonstrated results

Pending: record stimuli, task, training/simulation conditions, outputs, and reported metrics. Distinguish static illusion recognition from continuous switching and a dynamical oscillator demonstration.

## 4. What appears absent

Pending: make an evidence-backed comparison. Absence claims about leak, adaptation, lateral inhibition, or Koopman analysis require inspection of the complete relevant model and supplements.

## 5. Candidate state X(t)

For the proposed extension, a candidate state is the vector of all membrane-like variables and adaptation variables, `X(t) = [V(t), a(t)]`. This is a proposal, not a statement about Maksymov's published state. Include oscillator states or other memory variables if required for a closed dynamical state. Record sensory input separately.

## 6. Candidate observables Z(t)

Start with neural states/population summaries and causal delay coordinates. Compare state-only DMD with delay-DMD or EDMD before adding topology. If inputs change, use an explicit input-aware formulation. For fixed weights, spectral radius and sparsity are model descriptors, not evolving switch observables.

## 7. Starting references

See the [reading guide](docs/literature/PHASE0_READING_GUIDE.md) for annotations.

- [QT-DNN baseline](https://doi.org/10.1063/5.0225771)
- [QT oscillators](https://doi.org/10.3390/e28060697)
- [Koopman computational neuroscience](https://doi.org/10.1007/s10472-019-09666-2)
- [EDMD](https://doi.org/10.1007/s00332-015-9258-5)
- [Finite invariant subspaces and their limits](https://doi.org/10.1371/journal.pone.0150171)
- [HAVOK](https://doi.org/10.1038/s41467-017-00030-8)
- [Hankel-DMD](https://doi.org/10.1137/17M1125236)
- [DMD with control](https://doi.org/10.1137/15M1013857)
- [Modern Koopman theory](https://doi.org/10.1137/21M1401243)
- [DeepGraphDMD](https://doi.org/10.1007/978-3-031-43993-3_35)

## 8. Things that could invalidate the approach

- Available trajectories do not explore both states and transitions sufficiently.
- The chosen state omits memory/input variables or observables are poorly conditioned.
- One-step fit hides unstable long-horizon prediction or transition errors.
- Features do not approximate a useful invariant/closed observable space.
- Noise, changing inputs, or nonstationarity are modeled incorrectly.
- Simpler conventional/delay baselines perform as well at lower complexity.

## 9. Recommendation

**Pending: Proceed / Modify / Abandon.** Support the decision with audited source equations, a minimal reproducibility result, held-out prediction behavior, and the strongest counterargument.
