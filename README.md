# Neuromorphic Dynamical Engine

I put the Duffing work in one place so everyone on the team can inspect the same data, run the same code, and tell which results we have already checked. I started with the numerical reference because a forecast comparison is only as good as the trajectory and event labels it is scored against.

**Current result.** I tested whether noisy displacement and the observed drive were enough to warn before the Duffing oscillator switched wells. In fresh simulations, the feed-forward model with physics features warned on **432 of 482 transitions** between a quarter and one drive period ahead. It issued **4.57 uncredited warnings per 100 periods** and passed the operating limit in **7 of 12 settings**. The coupled-oscillator comparison tests what carries to a system with an unobserved degree of freedom.

## Start here

| If you want to… | Open… |
| --- | --- |
| Understand what I built, why, and how to check it | [Duffing team handoff](docs/DUFFING_HANDOFF.md) |
| Open the dataset viewer or export training windows | [Duffing application guide](DuffingNumIntegrate/README.md) |
| Inspect the Julia package, validation, or HDF5 schema | [Julia reference solver](DuffingNumIntegrate/engine/DuffingReference/README.md) |
| Check the clean model comparison and reproduce it | [Phase 2 switch benchmark](Phase_0_Reading_Pack/Phase1_Review/phase2_reservoir/README.md) |
| Inspect the presentation figures and headline results | [Duffing transition study](docs/DUFFING_TRANSITION_RESULTS.md) |
| Replay scores from the locked experiment data | [Transition study code and evidence](DuffingPairedWarning/exploration_study/README.md) |
| Read the original plan for warning from imperfect measurements | [Original warning proposal](docs/WARNING_EXPERIMENT.md) |
| Download the pilot, benchmark evidence, or large raw data | [Duffing handoff release](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/releases/tag/duffing-team-handoff-v1) |

## Research background

I kept the [Phase 0 reading guide](docs/literature/PHASE0_READING_GUIDE.md), [reference catalog](docs/literature/phase0_papers.csv), [BibTeX](docs/literature/phase0_references.bib), and [RIS](docs/literature/phase0_papers.ris) available for the team. The [shared Zotero collection](https://www.zotero.org/groups/6702333/collections/37TUR7NF) already contains the references. Use [existing issues](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues) and [contributing instructions](CONTRIBUTING.md) when adding work. The Phase 0 files on [QT and Koopman](QT_KOOPMAN_PHASE0.md), [biological dynamics](BIOLOGICAL_DYNAMICS_PHASE0.md), [prior art](PRIOR_ART_PHASE0.md), and [integration](PHASE1_SPECIFICATION.md) record the earlier project scope.

I treat the Duffing result as evidence about classical well crossings under a specified drive. The result gives us an observable transition to study before making claims about perceptual switching or adding more architectural components.

Project code uses the existing [MIT license](LICENSE). Third-party papers, code, and datasets retain their original terms.
