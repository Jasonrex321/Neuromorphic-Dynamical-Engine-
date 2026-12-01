# Phase 1 reading ledger

Scope: 60 catalog entries reviewed for their bearing on the Phase 1 decision. All 52 local PDFs (1,200 pages) were extracted with page markers. The decision uses close reads of the relevant methods, equations, and results in the QT, switching, and Koopman sources; background papers were screened at the abstract/section level, not critically appraised page by page. P04's embedded text is damaged, so its author-hosted abstract and rendered local discussion page were checked. The eight entries without local PDFs were checked at the linked source or a primary-source copy; P30's publisher abstract was accessible, while the manuscript download was unavailable through the browser tool. This is a project-focused evidence audit, not a systematic review or proof of novelty.

Use the [Phase 0 reading guide](../../docs/literature/PHASE0_READING_GUIDE.md) and [reference catalog](../../docs/literature/phase0_papers.csv) to find the sources and their original links.

## QT and perceptual switching

| ID | What it changes for this experiment |
|---|---|
| P01 | Fig. 3 and Results pp. 3–4: repeated classifier training is not fixed-weight dynamics. Appendix A, Eqs. A2–A5 supply the activation and energy derivative. |
| P02 | §2.2 and Appendix A: time-dependent wavefunction and integrated regional probabilities; §4 and Appendix C: separate feedforward network and algebraic transmission. Neither is the classical forced Duffing surrogate. |
| P03 | Confidence and uncertainty in image classification; separate from time-ahead switch prediction. |
| P04 | Laing–Chow spiking and reduced rate models link inhibition and slow fatigue to dominance statistics; discussion p. 13 explains dependence on stimulus strength. No QT requirement. |
| P05 | [Shpiro et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2913428/): distinguish noise-driven escape and adaptation-driven oscillation; match mean and variability jointly before claiming perceptual fidelity. |
| P06 | Weak adaptation plus noise can give irregular escapes from competing states; compare noise-off behavior before assigning mechanism. |
| P07 | Revised Levelt propositions depend on stimulus manipulations. A change in sinusoidal Duffing drive is not a calibrated change in visual contrast. |
| P08 | Competing stochastic accumulators yield similar dominance statistics; two labels alone do not identify mechanism. |
| P09 | Fits dominance and history dependence with competition/adaptation/noise; motivates richer tests for any later human model. |
| P10 | [Seely–Chow](https://pmc.ncbi.nlm.nih.gov/articles/PMC3296268/): basic mutual inhibition does not obey all contrast effects across regimes; circuit adjustments matter. |
| P11 | Reduced cortical circuit gives distinct noise-driven, oscillatory, and intermediate regimes. |
| P12 | Intracranial recordings and predictive coding model link prior-congruent perception to feedback; phase in a mechanical oscillator is not an analogue of measured cortical feedback. |
| P13 | Laminar gain and suppression can alter reversal-rate response; too many degrees of freedom for a first activation comparison. |
| P14 | Circular inference provides a separate account of bistable switching and intermittent stabilization; similar outputs do not distinguish mechanisms. |
| P15 | Review distinguishes perceptual changes under invariant stimuli from the uncertain neural causes of reversals. |
| P16 | Reflexes and continuous reports support gradual transitions; a two-label score is a defined readout, not proof of binary neural states. |
| P17 | Wilson–Cowan gives a rate-model precedent for nonlinear population dynamics, hysteresis, and cycles. Its populations are excitatory/inhibitory, not automatically two competing percepts. |
| P18 | Amari's spatial fields add wave and pattern dynamics; unnecessary for one scalar oscillator. |
| P19 | [Cell-specific lateral inhibition study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10680635.1/): contrast sensitivity depends on inhibitory cell type and reach; no transfer from the Duffing benchmark. |
| P20 | Recurrent slow excitation explains temporal integration in a different decision task; do not confuse forced-choice reaction time with spontaneous percept alternation. |
| P21 | FORCE learning shows conventional recurrent networks can generate and control complex outputs; useful only if recurrence becomes an explicit next question. |
| P55 | [Araki et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7090121/), methods Eqs. 1–6: Necker-specific competition/adaptation and a predictive error perturbation. An example of stimulus-linked validation absent from Duffing. |
| P56 | [Wang et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3761598/): human ambiguous perception involves distributed feedback, feedforward signals and memory. |
| P57 | Rubin figure frequency tags vary with prevailing percept under a stable image; this is direct neural evidence of a different kind than synthetic occupancy. |
| P58 | [Rassi et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6689959/): prestimulus feedback biases subsequent face/vase reports; distinct from predicting mechanically forced crossings. |
| P60 | Earlier quantum-inspired illusion classifier and oscillator comparison; random weights and repeated inference do not provide a deterministic state for Koopman training. |

## Koopman, forecasting and identification

| ID | What it changes for this experiment |
|---|---|
| P22 | Koopman spectral decomposition of ECoG with kernel methods and delays; extracting coherent modes is not validating switch forecasts. |
| P23 | EDMD regression from snapshot pairs and chosen dictionary; §4 uses unforced Duffing with multiple basins. Dictionary, scaling and sampling matter. |
| P24 | State-containing finite invariant subspaces face fixed-point restrictions. Use local/finite-horizon approximation language; do not overextend this theorem to arbitrary nonlinear decoders. |
| P25 | HAVOK uses a trailing delay coordinate as intermittent forcing, associated with transitions. Its true future forcing coordinate is unavailable in free forecasts; it is not the same as known drive phase. |
| P26 | Hankel-DMD convergence under ergodic and long-observation assumptions; short, selected, multi-trajectory data do not establish those assumptions. |
| P27 | Encoder, reconstruction, linearity and multistep losses form a later learned-lift alternative. Strong nonlinear performance does not justify assuming exact closure here. |
| P28 | DMD with control separates forcing and observed evolution. A known periodic drive can instead be appended as a sine/cosine state with an exact update. |
| P29 | Exact DMD and linear consistency expose rank problems; use fixed dimensions and regularization, and score rollouts. |
| P30 | [Schmid publisher abstract](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/abs/dynamic-mode-decomposition-of-numerical-and-experimental-data/AA4C763B525515AD4521A6CC5E10DBD4): coherent mode extraction and projection precedent. No specific Duffing conclusion taken from this abstract. |
| P31 | Review of spectral theory, delay embeddings, control and learning. A finite projection is useful only when tested in its domain. |
| P32 | §IV.A, PDF p. 13: trainable tanh dictionary on unforced Duffing with full position/velocity, δ=0.5, and 1,000 initial conditions. The proposed study must distinguish driven, position-only, switch forecasting and the activation comparison. |
| P33 | Graph autoencoder with linear latent dynamics on network data. Adds graph structure without answering the one-oscillator question. |
| P34 | [BRICK](https://pmc.ncbi.nlm.nih.gov/articles/PMC12628071/): neural Koopman plus control on neuroimaging; useful prior art, not evidence for QT. |
| P35 | Structural scattering and Koopman control on fMRI, not evidence that a mechanical two-state readout is perceptual. |
| P36 | Evolves training weights/biases. We require forecasting state at frozen model parameters. |
| P52 | Sparse equation identification is a strong conventional comparator if the equation is treated as unknown; the known-equation diagnostic is easier first. |
| P53 | Learned coordinates with sparse nonlinear dynamics provide a different way to handle high-dimensional observations; unnecessary for scalar Duffing first pass. |
| P54 | Delay reconstruction has hypotheses on system and observation; it does not guarantee recovery from a thresholded binary observation or from 16 arbitrary delays. |

## Deferred topology and network methods

| ID | What it changes for this experiment |
|---|---|
| P37 | Sliding-window persistence gives a periodicity measure; do not treat persistent loops as switch prediction or chaos evidence. |
| P38 | Delay-embedded fMRI persistence captures individual differences; utility is task specific. |
| P39 | Clique topology on ranked correlations measures a different object from topology of a delay point cloud. |
| P40 | Grid cell population torus is a neuroscience example of topology recovered with extensive neural recordings, not a prior for this oscillator. |
| P41 | Directed cliques and cavities concern synaptic structure and activity of a large circuit; not identified from one measured displacement. |
| P42 | Stability of persistence diagrams under stated assumptions does not establish incremental forecasting utility. |
| P43 | Persistence landscapes make topological summaries amenable to statistics; defer until there is a baseline deficit. |
| P44 | Persistence images give finite stable features; they add an extra dictionary family without testing QT cleanly. |
| P45 | Ripser is an efficient implementation, not a reason to add persistence features. |
| P46 | Benchmarking roadmap for persistent homology; complexity depends on filtration/data. |
| P47 | Hypergraph reconstruction by sparse dynamics inference needs observables of interacting units and controls; a single cubic term is not a hyperedge. |
| P48 | Higher-order representations, diffusion, and synchronization background; no role in primary activation contrast. |
| P49 | Beyond-pairwise mechanisms can affect collective dynamics; this scalar benchmark has no such measured interaction. |
| P50 | Higher-order behavior and higher-order causal mechanisms are distinct. Avoid inferring mechanism from derived statistics. |
| P51 | Brain higher-order metrics add task-dependent information; pairwise methods remain competitive on some tasks. |
| P59 | Network/topological neuroscience tutorial; method resource for later, not required for Phase 1. |

## Extra close prior art

- [Maksymov et al., QT networks tutorial](https://www.mdpi.com/2227-7080/13/5/183): feedforward QT, recurrent QT, and echo-state/reservoir examples already exist. Adding recurrence alone is not novelty.
- [Data-driven linearization of dynamical systems](https://link.springer.com/article/10.1007/s11071-024-10026-x), §5.3: DMD/EDMD and nonlinear data-driven linearization on unforced/forced Duffing response near a stable focus in a different parameter regime. Supports a deliberately local or finite-horizon claim.
