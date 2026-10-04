# Roadmap

This roadmap maps the existing issue list to concrete files. Issues remain the source of task status; this document does not imply research completion.

## Phase 0: establish a defensible experiment

| Task | Deliverable | Current disposition | Completion evidence |
| --- | --- | --- | --- |
| [#1 QT and Koopman audit](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/1) | [QT_KOOPMAN_PHASE0.md](QT_KOOPMAN_PHASE0.md) | Open investigation | Published equations checked, available code investigated, state/observables defined, feasibility recommendation justified |
| [#2 Biological dynamics](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/2) | [BIOLOGICAL_DYNAMICS_PHASE0.md](BIOLOGICAL_DYNAMICS_PHASE0.md) | Open investigation | Minimal model, variable glossary, mechanism classifications, assumptions, and 8–15 reviewed references |
| [#3 Prior-art audit](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/3) | [PRIOR_ART_PHASE0.md](PRIOR_ART_PHASE0.md) | Existing BLOCKED label preserved | Blocker clarified, intersection searches documented, overlap table verified, five closest threats assessed |
| [#4 Phase 1 integration](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/4) | [PHASE1_SPECIFICATION.md](PHASE1_SPECIFICATION.md) | Draft outline; awaiting investigation results | Research question, scope, baseline, ablations, metrics, and stopping criteria agreed |

### Phase 0 exit conditions

- [ ] Finish the QT/Koopman feasibility investigation and recommend Proceed / Modify / Abandon.
- [ ] Agree the smallest conventional and QT dynamical models worth comparing.
- [ ] Document prior-art overlap and remaining novelty uncertainty.
- [ ] Define one initial stimulus, state/readout, observable family, and evaluation protocol.
- [ ] Resolve the existing blocker on issue #3.
- [ ] Review and agree the Phase 1 specification.

Literature discovery and repository scaffolding are complete starting resources. Full-text reading, baseline reproduction, and research conclusions remain open.

## Phase 1: implement only the agreed scope

Proposed sequence, subject to issue #4:

1. Reproduce the published QT baseline and create a conventional comparator.
2. Implement the agreed leak/adaptation/competition model with explicit parameters and seeds.
3. Check numerical stability and characterize switching across noise/input regimes.
4. Fit state-only and delay-based Koopman approximations on held-out trajectories.
5. Add a small TDA ablation only after simpler features are understood.

## Deferred

- Hypergraph inference and hypergraph observables: optional background, outside the active scope.
- Full biological realism, neuromorphic hardware, group decision models, and broad architecture search.
- Claims of biological quantum computation or novelty before supporting evidence exists.

## Decision log

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-10-04 | Keep hypergraphs out of the active workstream | Team direction: postpone their integration with Koopman dynamics; retain background knowledge |
| 2026-10-04 | Start with documentation and feasibility gates | Existing Phase 0 issues ask for investigation before a complete system is implemented |
