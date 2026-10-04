# Prior-art and novelty audit — Phase 0

**Status: screening seed; intersection search and full-text comparison pending.** Tracks [issue #3](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/3). Its existing `BLOCKED` label is preserved; the blocker must be clarified in the issue before claiming this audit is complete.

The objective is to find overlap that changes our question. Do not use a search with no direct match as proof of first implementation.

## Search record

The initial bibliography was collected on 2026-10-04 using targeted QT, bistable-perception, recurrent-dynamics, Koopman, TDA, and higher-order searches and publisher metadata verification. It is not a systematic novelty search. Record databases, exact queries, dates, exclusion reasons, versions, and screening depth when completing this task.

| Intersection | Status |
| --- | --- |
| QT-DNN / recurrent QT / QT oscillators | Seed papers found; architecture comparison pending |
| QT + bistable perception / switching | Seed papers found; behavioral/dynamical overlap pending |
| Koopman + neural dynamics / attractors / bistability | Broad method seeds found; targeted intersection audit pending |
| Persistent homology + neural dynamics / perceptual switching | Neural-method seeds found; perceptual intersection audit pending |
| TDA + Koopman | Targeted intersection search pending |
| QT + Koopman | Targeted intersection search pending |
| QT + TDA | Targeted intersection search pending |
| Hypergraphs + neural dynamics | Background only; deferred from active scope |

## Classification scheme

- **DIRECT OVERLAP:** same research question and substantially matching architecture/analysis; must be demonstrated.
- **ARCHITECTURAL OVERLAP:** relevant QT or competing-state architecture.
- **METHODOLOGICAL PRECEDENT:** relevant Koopman, delay, or topology method.
- **BIOLOGICAL PRECEDENT:** established mechanism or perceptual evidence.
- **BACKGROUND:** useful context outside the active experiment.

## Five closest papers to inspect first

This is a provisional reading priority, not a validated ranking of novelty threats.

| Paper | Year | Problem / architecture | Method or reported scope | Overlap to inspect | Limit / unresolved comparison | Provisional classification |
| --- | --- | --- | --- | --- | --- | --- |
| [QT-DNN optical illusion recognition](https://doi.org/10.1063/5.0225771) | 2024 | QT activation; ambiguous-image recognition | QT-based neural architecture | Activation and perceptual baseline | Audit temporal state and what our recurrence adds | ARCHITECTURAL OVERLAP |
| [QT oscillators](https://doi.org/10.3390/e28060697) | 2026 | Dynamical QT cognitive/perceptual model | Networked tunnelling oscillators | Closest dynamical QT precedent | Audit adaptation, competition, switching, and analysis already present | ARCHITECTURAL OVERLAP |
| [Long-term priors and feedback](https://doi.org/10.1038/s41467-021-26544-w) | 2021 | Ambiguous perception; feedback/attractor model | Cortical recordings and computational model | Stimuli, prior dependence, competing dynamics | QT/Koopman integration not established by initial screening | BIOLOGICAL PRECEDENT |
| [Layered cortical reversal dynamics](https://doi.org/10.1038/s41598-025-20811-2) | 2025 | Competing cortical populations | Laminar dynamical mean-field model | Mechanistic explanation and reversal benchmarks | Compare model complexity and non-QT switching performance | BIOLOGICAL PRECEDENT |
| [DeepGraphDMD](https://doi.org/10.1007/978-3-031-43993-3_35) | 2023 | Nonlinear functional brain networks | Graph observables and learned Koopman representation | Structured neural-dynamics analysis | fMRI network analysis differs from QT perceptual simulation | METHODOLOGICAL PRECEDENT |

For each important paper add: source equation/figure locators, main demonstrated result, matching components, components confirmed absent, evidence depth, and implications for our experiment. The table above does not yet establish absence or direct overlap.

## Additional essential comparisons

- [Noise/adaptation competition](https://doi.org/10.1007/s10827-008-0125-3): switching regime and behavioral statistics.
- [Finite Koopman representations](https://doi.org/10.1371/journal.pone.0150171): restrictions relevant to multiple attractors.
- [HAVOK](https://doi.org/10.1038/s41467-017-00030-8): delay-based transition analysis.
- [Sliding-window persistent homology](https://doi.org/10.1007/s10208-014-9206-z): trajectory-feature construction.
- [Brain time-series topology](https://doi.org/10.3389/fnhum.2025.1607941): delay/PH neural precedent.

## Current defensible position

The proposal combines established components. Whether that combination yields useful switching dynamics and compact predictive observables is an open integration/evaluation question. The novelty statement and the five strongest threats must be revised after the intersection audit.
