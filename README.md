# Neuromorphic Dynamical Engine

A research project investigating whether a quantum-tunnelling-inspired neural model, extended with leakage, adaptation, and recurrent excitation/inhibition, can describe bistable perceptual switching and support useful Koopman analysis.

**Status: Phase 0 : literature, architecture, and feasibility investigation.** This repository currently contains research documentation and a curated bibliography. A runnable neural engine has not been implemented yet.

## Research scope

The first goal is a small, defensible experiment: reproduce an existing QT baseline, define its evolving state, and compare a minimal dynamical extension against a conventional recurrent model using the same ambiguous stimuli.

- **QT baseline:** audit the published QT-DNN and QT-oscillator equations, state variables, and available implementations.
- **Biological-style dynamics:** examine leakage, adaptation, recurrent excitation, mutual/lateral inhibition, and noise as mechanisms for competing perceptual states.
- **Koopman analysis:** start with state and delay observables; compare DMD/EDMD predictions and identify where finite-dimensional approximations fail.
- **TDA:** consider a small, separate observable ablation only if it earns its place through predictive or interpretive value.
- **Hypergraphs:** deferred; retained as optional background reading. They are outside the active experiment and are not a prerequisite for Phase 1.

QT is a computational inspiration. The project does not assume quantum tunnelling is the biological mechanism of human perception. Component precedents exist; novelty must be established through the prior-art audit.

## Start here

1. Read the [Phase 0 reading guide](docs/literature/PHASE0_READING_GUIDE.md) and its 12-paper starting sequence.
2. Use the shared [Zotero collection](https://www.zotero.org/groups/6702333/collections/37TUR7NF), **QBKT-DNN Research Team → Papers to Review**, filtered by **Phase 0**.
3. Choose a task from the [roadmap](ROADMAP.md) and the [existing issues](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues).
4. Record evidence, assumptions, and unresolved questions in the relevant deliverable below. The starter documents are investigation outlines, not completed audits.

## Phase 0 deliverables

| Workstream | Document | Existing task |
| --- | --- | --- |
| QT architecture and Koopman feasibility | [QT_KOOPMAN_PHASE0.md](QT_KOOPMAN_PHASE0.md) | [Issue #1](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/1) |
| Minimal biological dynamics | [BIOLOGICAL_DYNAMICS_PHASE0.md](BIOLOGICAL_DYNAMICS_PHASE0.md) | [Issue #2](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/2) |
| Prior art and novelty | [PRIOR_ART_PHASE0.md](PRIOR_ART_PHASE0.md) | [Issue #3](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/3) |
| Integration and Phase 1 scope | [PHASE1_SPECIFICATION.md](PHASE1_SPECIFICATION.md) | [Issue #4](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/4) |

## Literature resources

The bibliography contains **60 distinct references** with relevance notes, limitations, and screening depth. The active reading guide treats hypergraph papers as background.

- [Annotated reading guide](docs/literature/PHASE0_READING_GUIDE.md)
- [Reference catalog (CSV)](docs/literature/phase0_papers.csv)
- [BibTeX](docs/literature/phase0_references.bib)
- [RIS for Zotero import](docs/literature/phase0_papers.ris)

The shared Zotero collection already contains these references; importing RIS into it again can create duplicates. PDFs are not included. Abstract or title/method screening is a starting point, not full-text critical appraisal.

## Working locally

For documentation work, clone the repository and follow [CONTRIBUTING.md](CONTRIBUTING.md):

```sh
git clone https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-.git
cd Neuromorphic-Dynamical-Engine-
python scripts/check_docs.py
```

The documentation check uses Python 3.11 or newer and only the standard library. Simulation dependencies and execution instructions will be added when the Phase 1 model is agreed and implemented.

## Evaluation direction

Candidate measurements include switching rate, dwell-time distributions and serial correlations, transition duration, response to input/noise perturbations, and held-out prediction error. Exact metrics, splits, baselines, and success criteria remain decisions for Phase 0 integration.

Keep structural observables separate from claims about biological mechanisms. Fixed connectivity summaries cannot explain changes within a trial unless an activity-dependent graph is explicitly defined. A fitted Koopman matrix does not by itself establish exact global linearization of a multistable system.

## Contributing and license

Use evidence-linked changes and small pull requests. See [CONTRIBUTING.md](CONTRIBUTING.md) for the research workflow and [LICENSE](LICENSE) for the existing MIT license. Third-party papers and datasets retain their own licenses.

## Duffing numerical solver

The package is in [DuffingNumIntegrate](DuffingNumIntegrate/README.md), including
the Julia engine, frozen dependencies, Docker application, beginner guide and
tests. Generated data are distributed separately; follow its data setup before
using the accepted-pilot export workflow. Container packaging does not establish
a QTDNN/Koopman forecasting benefit or qualify untested numerical runs.
