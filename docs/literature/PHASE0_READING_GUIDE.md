# Phase 0 reading guide

QT-DNN, biological dynamics, bistable perception, Koopman analysis, and topology. Prepared October 4, 2026.

60 distinct references, organized by topic and relevance to the supplied proposal. These are a curated starting bibliography, not an exhaustive systematic review. Metadata was checked against Crossref publisher records, publisher pages, or arXiv. Abstracts were screened where available; other entries were screened by title and method scope. Each record identifies its screening depth. Full-text critical appraisal remains a team task.

## Active scope

Hypergraphs and higher-order interaction methods are deferred background. They are not an active deliverable, a prerequisite for Koopman feasibility, or part of the first experiment. The shared Zotero collection keeps their original discovery tags; this repository catalog marks them explicitly as deferred.

## How to use this collection

- **Core:** closest prior art or essential design/interpretation reading.
- **Methods:** implementation, measurement, or analysis references.
- **Extension:** adjacent alternatives to read after the first prototype.
- **Background (deferred):** higher-order/hypergraph references kept for optional learning.
- Zotero destination: QBKT-DNN Research Team → Papers to Review; tag **Phase 0**. Topic and priority tags allow smaller reading queues.

## Start with these 12

1. **P01** [Quantum-tunneling deep neural network for optical illusion recognition](https://doi.org/10.1063/5.0225771) (2024). Original QT activation and optical-illusion baseline; reproduce before extending.
2. **P02** [Quantum-Tunnelling Oscillators for Cognitive Modelling and Neural Computation: Foundations, Machine-Vision Realisation and Applications](https://doi.org/10.3390/e28060697) (2026). Closest dynamical QT prior art; compare switching mechanism and state variables.
3. **P05** [Balance between noise and adaptation in competition models of perceptual bistability](https://doi.org/10.1007/s10827-008-0125-3) (2009). Choose adaptation/noise regimes using dwell-time variability and correlations.
4. **P55** [A neural network model for exogenous perceptual alternations of the Necker cube](https://doi.org/10.1007/s11571-019-09565-6) (2019). Stimulus-specific network comparator using adaptation, competition and external perturbations.
5. **P12** [Long-term priors influence visual perception through recruitment of long-range feedback](https://doi.org/10.1038/s41467-021-26544-w) (2021). Direct ambiguous-perception evidence for priors and feedback; design history-dependent tests.
6. **P07** [The ‘laws’ of binocular rivalry: 50 years of Levelt’s propositions](https://doi.org/10.1016/j.visres.2015.02.019) (2015). Behavioral benchmark for input-strength and alternation-rate experiments.
7. **P23** [A Data–Driven Approximation of the Koopman Operator: Extending Dynamic Mode Decomposition](https://doi.org/10.1007/s00332-015-9258-5) (2015). Implement dictionary-based EDMD for the proposed structured observables.
8. **P24** [Koopman Invariant Subspaces and Finite Linear Representations of Nonlinear Dynamical Systems for Control](https://doi.org/10.1371/journal.pone.0150171) (2016). Understand finite-dimensional closure limits for multiple attractors.
9. **P25** [Chaos as an intermittently forced linear system](https://doi.org/10.1038/s41467-017-00030-8) (2017). Delay-coordinate/HAVOK comparator for transition-associated forcing.
10. **P37** [Sliding Windows and Persistence: An Application of Topological Methods to Signal Analysis](https://doi.org/10.1007/s10208-014-9206-z) (2014). Direct methodological foundation for moving-window trajectory homology.
11. **P38** [Topological signatures of brain dynamics: persistent homology reveals individuality and brain–behavior links](https://doi.org/10.3389/fnhum.2025.1607941) (2025). Direct delay-embedding/PH precedent for neural time series.
12. **P31** [Modern Koopman Theory for Dynamical Systems](https://doi.org/10.1137/21m1401243) (2022). Overview of Koopman assumptions, algorithms, and finite-dimensional approximation limits.

## Decisions the reading should resolve

1. Reproduce the published QT activation and oscillator baselines before introducing leak, adaptation, and lateral competition.
2. Separate noise-driven attractor transitions from adaptation-driven oscillations. Compare dwell-time mean, variability, serial correlations, transition times, and input-strength dependence.
3. Use Necker-cube/Rubin-vase papers for stimulus-specific validation; rivalry models supply useful mechanism comparators.
4. Compare state-only DMD, delay-DMD/HAVOK, and EDMD. Include explicit sensory-input terms when inputs vary. Do not interpret a fitted finite matrix as an exact global linearization of multiple attractors.
5. Distinguish trajectory PH, correlation clique topology, and structural connectivity topology. Define window, metric, filtration, scaling, and vectorization before comparing them.
6. Keep hypergraph observables out of the active experiment. If revisited later, distinguish coactivity-defined hyperedges from inferred irreducible interactions and test against pairwise/common-input controls.
7. Split data by complete trials/trajectories and keep overlapping windows out of different splits. Fit scaling and feature selection on training data. Compare feature families at matched dimension and training budget.
8. If W is fixed during a trial, its mean magnitude, spectral radius, and sparsity are constant. They can describe models but cannot identify within-trial switches; use an explicitly defined activity-dependent graph if time-varying graph observables are intended.

## Citation audit of the proposal

- Reference 1 uses an earlier title of arXiv:2407.11013. The current title is *Quantum-tunnelling deep neural network for optical illusion recognition*, with published APL Machine Learning DOI 10.1063/5.0225771.
- Reference 3 also has a NeurIPS 2020 proceedings version. It analyzes training weights/biases, which is distinct from perceptual state evolution.
- Reference 5 has a MICCAI 2023 published version, DOI 10.1007/978-3-031-43993-3_35.
- The other eight references have matching publisher DOI/title records. Online-first and issue years can differ; Marrouch et al. appeared online in 2019 and in the 2020 issue.
- QT computation is a modeling inspiration here; these references do not establish quantum tunnelling as the biological mechanism of human perception.

## Complete annotated bibliography

### QT

**P01 · Core · Journal article**

[Quantum-tunneling deep neural network for optical illusion recognition](https://doi.org/10.1063/5.0225771)

Ivan S. Maksymov (2024). APL Machine Learning.

- Relevance: Original QT activation and optical-illusion baseline; reproduce before extending.
- Limit: Computational quantum inspiration does not establish quantum processing in biological neurons.
- Screening: Publisher abstract screened.

**P02 · Core · Journal article**

[Quantum-Tunnelling Oscillators for Cognitive Modelling and Neural Computation: Foundations, Machine-Vision Realisation and Applications](https://doi.org/10.3390/e28060697)

Ivan S. Maksymov (2026). Entropy.

- Relevance: Closest dynamical QT prior art; compare switching mechanism and state variables.
- Limit: Check what recurrence and switching already exist before claiming novelty.
- Screening: Publisher abstract screened.

**P03 · Extension · Journal article**

[Quantum-Cognitive Neural Networks: Assessing Confidence and Uncertainty with Human Decision-Making Simulations](https://doi.org/10.3390/bdcc9010012)

Milan Maksimovic; Ivan S. Maksymov (2025). Big Data and Cognitive Computing.

- Relevance: Related QT readouts for uncertainty and human-like judgments.
- Limit: Confidence classification is not perceptual switching.
- Screening: Publisher abstract screened.

**P60 · Methods · Preprint**

[Quantum-Inspired Neural Network Model of Optical Illusions](https://arxiv.org/abs/2312.03447)

Ivan S. Maksymov (2023). arXiv.

- Relevance: Earlier Necker-cube quantum-inspired architecture for closest-prior-art comparison.
- Limit: Random-weight construction and QT transmission activation are different mechanisms.
- Screening: Title/method scope screened; full-text review pending.

### Bistability

**P04 · Core · Journal article**

[A Spiking Neuron Model for Binocular Rivalry](https://doi.org/10.1023/a:1014942129705)

Carlo R. Laing; Carson C. Chow (2002). Journal of Computational Neuroscience.

- Relevance: Biologically grounded competing-population baseline and dominance-duration targets.
- Limit: Binocular rivalry is a comparator; validate transfer to Necker/Rubin stimuli.
- Screening: Title/method scope screened; full-text review pending.

**P05 · Core · Journal article**

[Balance between noise and adaptation in competition models of perceptual bistability](https://doi.org/10.1007/s10827-008-0125-3)

Asya Shpiro; Ruben Moreno-Bote; Nava Rubin; John Rinzel (2009). Journal of Computational Neuroscience.

- Relevance: Choose adaptation/noise regimes using dwell-time variability and correlations.
- Limit: Deterministic oscillations alone need not reproduce irregular switching.
- Screening: Title/method scope screened; full-text review pending.

**P06 · Core · Journal article**

[Noise-Induced Alternations in an Attractor Network Model of Perceptual Bistability](https://doi.org/10.1152/jn.00116.2007)

Rubén Moreno-Bote; John Rinzel; Nava Rubin (2007). Journal of Neurophysiology.

- Relevance: Noise-driven attractor alternative to adaptation-driven oscillation.
- Limit: Use as a competing mechanism, not proof that all reversals are noise-driven.
- Screening: Publisher abstract screened.

**P07 · Core · Journal article**

[The ‘laws’ of binocular rivalry: 50 years of Levelt’s propositions](https://doi.org/10.1016/j.visres.2015.02.019)

J.W. Brascamp; P.C. Klink; W.J.M. Levelt (2015). Vision Research.

- Relevance: Behavioral benchmark for input-strength and alternation-rate experiments.
- Limit: Review; use modified propositions and stimulus-specific qualifications.
- Screening: Title/method scope screened; full-text review pending.

**P08 · Methods · Journal article**

[Bistable Perception Modeled as Competing Stochastic Integrations at Two Levels](https://doi.org/10.1371/journal.pcbi.1000430)

Guido Gigante; Maurizio Mattia; Jochen Braun; Paolo Del Giudice (2009). PLoS Computational Biology.

- Relevance: Alternative temporal-integration architecture and perceptual-history effects.
- Limit: Different mechanism from the proposed leaky QT architecture.
- Screening: Title/method scope screened; full-text review pending.

**P09 · Methods · Journal article**

[Multi-stable perception balances stability and sensitivity](https://doi.org/10.3389/fncom.2013.00017)

Alexander Pastukhov; Pedro E. García-Rodríguez; Joachim Haenicke; Antoni Guillamon; Gustavo Deco; Jochen Braun (2013). Frontiers in Computational Neuroscience.

- Relevance: Operating regimes near stability/oscillation boundaries and perturbation sensitivity.
- Limit: Model-dependent stability/sensitivity tradeoff.
- Screening: Title/method scope screened; full-text review pending.

**P10 · Methods · Journal article**

[Role of mutual inhibition in binocular rivalry](https://doi.org/10.1152/jn.00228.2011)

Jeffrey Seely; Carson C. Chow (2011). Journal of Neurophysiology.

- Relevance: Analyze whether inhibition alone predicts the desired switching statistics.
- Limit: Rivalry model; stimulus mapping remains necessary.
- Screening: Publisher abstract screened.

**P11 · Methods · Journal article**

[Cortical Microcircuit Dynamics Mediating Binocular Rivalry: The Role of Adaptation in Inhibition](https://doi.org/10.3389/fnhum.2011.00145)

Panagiota Theodoni; Theofanis I. Panagiotaropoulos; Vishal Kapoor; Nikos K. Logothetis; Gustavo Deco (2011). Frontiers in Human Neuroscience.

- Relevance: Reduced spiking-network baseline with inhibitory adaptation.
- Limit: More biological complexity than needed for initial implementation.
- Screening: Title/method scope screened; full-text review pending.

**P12 · Core · Journal article**

[Long-term priors influence visual perception through recruitment of long-range feedback](https://doi.org/10.1038/s41467-021-26544-w)

Richard Hardstone; Michael Zhu; Adeen Flinker; Lucia Melloni; Sasha Devore; Daniel Friedman; Patricia Dugan; Werner K. Doyle; Orrin Devinsky; Biyu J. He (2021). Nature Communications.

- Relevance: Direct ambiguous-perception evidence for priors and feedback; design history-dependent tests.
- Limit: Empirical feedback evidence does not validate QT activation.
- Screening: Publisher abstract screened.

**P13 · Core · Journal article**

[Layered structure of cortex explains reversal dynamics in bistable perception](https://doi.org/10.1038/s41598-025-20811-2)

Kris Stefan Evers; Judith Carolien Peters; Rainer Goebel; Mario Senden (2025). Scientific Reports.

- Relevance: Recent competing cortical model and Levelt-law comparisons.
- Limit: Laminar mean-field architecture differs from generic signed recurrence.
- Screening: Title/method scope screened; full-text review pending.

**P14 · Extension · Journal article**

[A functional theory of bistable perception based on dynamical circular inference](https://doi.org/10.1371/journal.pcbi.1008480)

Pantelis Leptourgos; Vincent Bouttier; Renaud Jardri; Sophie Denève (2020). PLOS Computational Biology.

- Relevance: Alternative inference-based mechanism for reversals.
- Limit: Use for model comparison rather than adding another component immediately.
- Screening: Publisher abstract screened.

**P15 · Extension · Journal article**

[Multistable Perception and the Role of the Frontoparietal Cortex in Perceptual Inference](https://doi.org/10.1146/annurev-psych-010417-085944)

Jan Brascamp; Philipp Sterzer; Randolph Blake; Tomas Knapen (2018). Annual Review of Psychology.

- Relevance: Overview of perceptual inference and distributed switching mechanisms.
- Limit: Review; frontoparietal involvement is not sufficient for a local circuit claim.
- Screening: Publisher abstract screened.

**P16 · Methods · Journal article**

[Perceptual Rivalry: Reflexes Reveal the Gradual Nature of Visual Awareness](https://doi.org/10.1371/journal.pone.0020910)

Marnix Naber; Stefan Frässle; Wolfgang Einhäuser (2011). PLoS ONE.

- Relevance: Readout/transition-time benchmark beyond binary labels.
- Limit: Experimental measurement does not directly specify network equations.
- Screening: Title/method scope screened; full-text review pending.

**P55 · Core · Journal article**

[A neural network model for exogenous perceptual alternations of the Necker cube](https://doi.org/10.1007/s11571-019-09565-6)

Osamu Araki; Yuki Tsuruoka; Tomokazu Urakawa (2019). Cognitive Neurodynamics.

- Relevance: Stimulus-specific network comparator using adaptation, competition and external perturbations.
- Limit: Externally promoted alternation differs from spontaneous switching.
- Screening: Title/method scope screened; full-text review pending.

**P56 · Methods · Journal article**

[Brain mechanisms for simple perception and bistable perception](https://doi.org/10.1073/pnas.1221945110)

Megan Wang; Daniel Arteaga; Biyu J. He (2013). Proceedings of the National Academy of Sciences.

- Relevance: Direct Necker-cube and Rubin-vase experiments to define perceptual readouts and controls.
- Limit: Neural correlates alone do not identify the switching mechanism.
- Screening: Publisher abstract screened.

**P57 · Methods · Journal article**

[Early visual brain areas reflect the percept of an ambiguous scene](https://doi.org/10.1073/pnas.0810966105)

Lauri Parkkonen; Jesper Andersson; Matti Hämäläinen; Riitta Hari (2008). Proceedings of the National Academy of Sciences.

- Relevance: Rubin-vase neural-state measurement precedent with spontaneous switching.
- Limit: Frequency-tagging and noise manipulations need separate stimulus controls.
- Screening: Publisher abstract screened.

**P58 · Extension · Journal article**

[Prestimulus feedback connectivity biases the content of visual experiences](https://doi.org/10.1073/pnas.1817317116)

Elie Rassi; Andreas Wutz; Nadia Müller-Voggel; Nathan Weisz (2019). Proceedings of the National Academy of Sciences.

- Relevance: Rubin-vase feedback and initial-state dependence for trial initialization tests.
- Limit: Brief presentations test percept choice rather than continuous dwell times.
- Screening: Publisher abstract screened.

### Biological dynamics

**P17 · Core · Journal article**

[Excitatory and Inhibitory Interactions in Localized Populations of Model Neurons](https://doi.org/10.1016/s0006-3495(72)86068-5)

Hugh R. Wilson; Jack D. Cowan (1972). Biophysical Journal.

- Relevance: Foundation for leaky excitatory/inhibitory population dynamics and baseline A.
- Limit: Population rates are abstractions rather than individual biophysical neurons.
- Screening: Title/method scope screened; full-text review pending.

**P18 · Core · Journal article**

[Dynamics of pattern formation in lateral-inhibition type neural fields](https://doi.org/10.1007/bf00337259)

Shun-ichi Amari (1977). Biological Cybernetics.

- Relevance: Mathematical basis for spatial excitation/inhibition kernels and persistent states.
- Limit: Neural-field assumptions differ from a finite trained network.
- Screening: Title/method scope screened; full-text review pending.

**P19 · Methods · Journal article**

[Lateral inhibition in V1 controls neural and perceptual contrast sensitivity](https://doi.org/10.1038/s41593-025-01888-4)

Joseph Del Rosario; Stefano Coletta; Soon Ho Kim; Zach Mobille; Kayla Peelman; Brice Williams; Alan J. Otsuki; Alejandra Del Castillo Valerio; Kendell Worden; Lou T. Blanpain; Lyndah Lovell; Hannah Choi; Bilal Haider (2025). Nature Neuroscience.

- Relevance: Empirical support for structured lateral inhibition and contrast perturbations.
- Limit: Mouse V1 contrast sensitivity is not evidence of human bistable switching.
- Screening: Title/method scope screened; full-text review pending.

**P20 · Methods · Journal article**

[A Recurrent Network Mechanism of Time Integration in Perceptual Decisions](https://doi.org/10.1523/jneurosci.3733-05.2006)

Kong-Fatt Wong; Xiao-Jing Wang (2006). The Journal of Neuroscience.

- Relevance: Low-dimensional recurrent baseline with persistent activity and competitive decisions.
- Limit: Decision integration is adjacent to bistable perception, not identical.
- Screening: Publisher abstract screened.

**P21 · Extension · Journal article**

[Generating Coherent Patterns of Activity from Chaotic Neural Networks](https://doi.org/10.1016/j.neuron.2009.07.018)

David Sussillo; L.F. Abbott (2009). Neuron.

- Relevance: Conventional recurrent network training comparator.
- Limit: Task-generated dynamics are not automatically biologically faithful.
- Screening: Title/method scope screened; full-text review pending.

### Koopman

**P22 · Core · Journal article**

[Data-driven Koopman operator approach for computational neuroscience](https://doi.org/10.1007/s10472-019-09666-2)

Natasza Marrouch; Joanna Slawinska; Dimitrios Giannakis; Heather L. Read (2019). Annals of Mathematics and Artificial Intelligence.

- Relevance: Direct precedent for extracting interpretable spatiotemporal neural modes.
- Limit: Neural recordings differ from simulated perceptual trajectories.
- Screening: Publisher abstract screened.

**P23 · Core · Journal article**

[A Data–Driven Approximation of the Koopman Operator: Extending Dynamic Mode Decomposition](https://doi.org/10.1007/s00332-015-9258-5)

Matthew O. Williams; Ioannis G. Kevrekidis; Clarence W. Rowley (2015). Journal of Nonlinear Science.

- Relevance: Implement dictionary-based EDMD for the proposed structured observables.
- Limit: Dictionary choice and state-space coverage limit approximation quality.
- Screening: Title/method scope screened; full-text review pending.

**P24 · Core · Journal article**

[Koopman Invariant Subspaces and Finite Linear Representations of Nonlinear Dynamical Systems for Control](https://doi.org/10.1371/journal.pone.0150171)

Steven L. Brunton; Bingni W. Brunton; Joshua L. Proctor; J. Nathan Kutz (2016). PLOS ONE.

- Relevance: Understand finite-dimensional closure limits for multiple attractors.
- Limit: Do not assume an exact global finite linear representation containing the original state.
- Screening: Title/method scope screened; full-text review pending.

**P25 · Core · Journal article**

[Chaos as an intermittently forced linear system](https://doi.org/10.1038/s41467-017-00030-8)

Steven L. Brunton; Bingni W. Brunton; Joshua L. Proctor; Eurika Kaiser; J. Nathan Kutz (2017). Nature Communications.

- Relevance: Delay-coordinate/HAVOK comparator for transition-associated forcing.
- Limit: Chaotic switching is not the same as stochastic perceptual switching.
- Screening: Publisher abstract screened.

**P26 · Methods · Journal article**

[Ergodic Theory, Dynamic Mode Decomposition, and Computation of Spectral Properties of the Koopman Operator](https://doi.org/10.1137/17m1125236)

Hassan Arbabi; Igor Mezić (2017). SIAM Journal on Applied Dynamical Systems.

- Relevance: Hankel-DMD implementation and assumptions for delay embeddings.
- Limit: Ergodicity and long-data convergence conditions may not hold for short trials.
- Screening: Publisher abstract screened.

**P27 · Methods · Journal article**

[Deep learning for universal linear embeddings of nonlinear dynamics](https://doi.org/10.1038/s41467-018-07210-0)

Bethany Lusch; J. Nathan Kutz; Steven L. Brunton (2018). Nature Communications.

- Relevance: Learn observable maps instead of hand-selecting all features.
- Limit: Compare learned and hand-crafted observables with matched budgets.
- Screening: Publisher abstract screened.

**P28 · Methods · Journal article**

[Dynamic Mode Decomposition with Control](https://doi.org/10.1137/15m1013857)

Joshua L. Proctor; Steven L. Brunton; J. Nathan Kutz (2016). SIAM Journal on Applied Dynamical Systems.

- Relevance: Explicitly account for changing sensory input in prediction experiments.
- Limit: An autonomous K model is insufficient when unmodeled input varies.
- Screening: Publisher abstract screened.

**P29 · Methods · Journal article**

[On dynamic mode decomposition:  Theory and applications](https://doi.org/10.3934/jcd.2014.1.391)

Jonathan H. Tu; Clarence W. Rowley; Dirk M. Luchtenburg; Steven L. Brunton; J. Nathan Kutz (2014). Journal of Computational Dynamics.

- Relevance: DMD algorithm definitions, rank truncation and interpretation.
- Limit: DMD modes do not automatically equal true Koopman eigenfunctions.
- Screening: Title/method scope screened; full-text review pending.

**P30 · Extension · Journal article**

[Dynamic mode decomposition of numerical and experimental data](https://doi.org/10.1017/s0022112010001217)

PETER J. SCHMID (2010). Journal of Fluid Mechanics.

- Relevance: Original DMD reference and straightforward linear comparator.
- Limit: Fluid-mechanics origin; included as a method, not neural evidence.
- Screening: Publisher abstract screened.

**P31 · Methods · Journal article**

[Modern Koopman Theory for Dynamical Systems](https://doi.org/10.1137/21m1401243)

Steven L. Brunton; Marko Budišić; Eurika Kaiser; J. Nathan Kutz (2022). SIAM Review.

- Relevance: Comprehensive theory/method review for colleagues entering the field.
- Limit: Review; finite noisy-data claims need separate validation.
- Screening: Publisher abstract screened.

**P32 · Methods · Journal article**

[Extended dynamic mode decomposition with dictionary learning: A data-driven adaptive spectral decomposition of the Koopman operator](https://doi.org/10.1063/1.4993854)

Qianxiao Li; Felix Dietrich; Erik M. Bollt; Ioannis G. Kevrekidis (2017). Chaos: An Interdisciplinary Journal of Nonlinear Science.

- Relevance: Adaptive dictionary alternative for compact observable spaces.
- Limit: Learn feature maps only on training data to avoid leakage.
- Screening: Publisher abstract screened.

**P33 · Core · Proceedings/chapter**

[DeepGraphDMD: Interpretable Spatio-Temporal Decomposition of Non-linear Functional Brain Network Dynamics](https://doi.org/10.1007/978-3-031-43993-3_35)

Md Asadullah Turja; Martin Styner; Guorong Wu (2023). Lecture Notes in Computer Science; Medical Image Computing and Computer Assisted Intervention – MICCAI 2023.

- Relevance: Closest graph/Koopman bridge for functional neural dynamics.
- Limit: Published MICCAI 2023 method; functional fMRI networks differ from perceptual simulation.
- Screening: Title/method scope screened; full-text review pending.

**P34 · Methods · Journal article**

[Understanding Brain Functional Dynamics Through Neural Koopman Operator With Control Mechanism](https://doi.org/10.1109/tmi.2025.3580611)

Zhixuan Zhou; Tingting Dan; Guorong Wu (2025). IEEE Transactions on Medical Imaging.

- Relevance: Neural Koopman/control precedent for functional brain trajectories.
- Limit: Large-scale BOLD observations differ from membrane-like model states.
- Screening: Title/method scope screened; full-text review pending.

**P35 · Extension · Proceedings/chapter**

[Understanding Brain Dynamics Through Neural Koopman Operator with Structure-Function Coupling](https://doi.org/10.1007/978-3-031-72069-7_48)

Chiyuen Chow; Tingting Dan; Martin Styner; Guorong Wu (2024). Lecture Notes in Computer Science; Medical Image Computing and Computer Assisted Intervention – MICCAI 2024.

- Relevance: Structure-aware measurements connected to Koopman prediction.
- Limit: Do not conflate fixed wiring constraints with changing activity graphs.
- Screening: Title/method scope screened; full-text review pending.

**P36 · Extension · Proceedings/chapter**

[Optimizing Neural Networks via Koopman Operator Theory](https://papers.nips.cc/paper/2020/hash/169806bb68ccbf5e6f96ddc60c40a044-Abstract.html)

Akshunna S. Dogra; William T. Redman (2020). Advances in Neural Information Processing Systems.

- Relevance: Audit proposal reference about dynamics of neural-network training.
- Limit: Weight-training dynamics are distinct from within-trial perceptual state dynamics.
- Screening: Title/method scope screened; full-text review pending.

### Topology

**P37 · Core · Journal article**

[Sliding Windows and Persistence: An Application of Topological Methods to Signal Analysis](https://doi.org/10.1007/s10208-014-9206-z)

Jose A. Perea; John Harer (2014). Foundations of Computational Mathematics.

- Relevance: Direct methodological foundation for moving-window trajectory homology.
- Limit: Window length and embedding dimension can change observed loops.
- Screening: Title/method scope screened; full-text review pending.

**P38 · Core · Journal article**

[Topological signatures of brain dynamics: persistent homology reveals individuality and brain–behavior links](https://doi.org/10.3389/fnhum.2025.1607941)

Yue Wang; Junxing Xian; Yuanyuan Chen; Yan Yan (2025). Frontiers in Human Neuroscience.

- Relevance: Direct delay-embedding/PH precedent for neural time series.
- Limit: Resting-state fingerprinting does not establish perceptual-state topology.
- Screening: Publisher abstract screened.

**P39 · Methods · Journal article**

[Clique topology reveals intrinsic geometric structure in neural correlations](https://doi.org/10.1073/pnas.1506407112)

Chad Giusti; Eva Pastalkova; Carina Curto; Vladimir Itskov (2015). Proceedings of the National Academy of Sciences.

- Relevance: Activity-derived graph topology comparator.
- Limit: Correlation clique topology differs from trajectory point-cloud homology.
- Screening: Publisher abstract screened.

**P40 · Methods · Journal article**

[Toroidal topology of population activity in grid cells](https://doi.org/10.1038/s41586-021-04268-7)

Richard J. Gardner; Erik Hermansen; Marius Pachitariu; Yoram Burak; Nils A. Baas; Benjamin A. Dunn; May-Britt Moser; Edvard I. Moser (2022). Nature.

- Relevance: Strong empirical example of topology identifying a neural attractor manifold.
- Limit: Grid-cell torus does not imply bistable percepts form loops or a torus.
- Screening: Publisher abstract screened.

**P41 · Methods · Journal article**

[Cliques of Neurons Bound into Cavities Provide a Missing Link between Structure and Function](https://doi.org/10.3389/fncom.2017.00048)

Michael W. Reimann; Max Nolte; Martina Scolamiero; Katharine Turner; Rodrigo Perin; Giuseppe Chindemi; Paweł Dłotko; Ran Levi; Kathryn Hess; Henry Markram (2017). Frontiers in Computational Neuroscience.

- Relevance: Directed connectivity/activity complexes as alternative structural observables.
- Limit: Directed simplicial connectivity is different from a general hypergraph.
- Screening: Title/method scope screened; full-text review pending.

**P42 · Methods · Journal article**

[Stability of Persistence Diagrams](https://doi.org/10.1007/s00454-006-1276-5)

David Cohen-Steiner; Herbert Edelsbrunner; John Harer (2006). Discrete &amp; Computational Geometry.

- Relevance: Theoretical support for robustness under perturbations.
- Limit: Stability does not imply universal immunity to noise or sampling bias.
- Screening: Title/method scope screened; full-text review pending.

**P43 · Methods · Journal article**

[Statistical Topological Data Analysis using Persistence Landscapes](https://jmlr.org/papers/v16/bubenik15a.html)

Peter Bubenik (2015). Journal of Machine Learning Research.

- Relevance: Convert persistence diagrams into features suitable for statistical comparisons.
- Limit: Feature dimension must be controlled in ablation E.
- Screening: Title/method scope screened; full-text review pending.

**P44 · Methods · Journal article**

[Persistence Images: A Stable Vector Representation of Persistent Homology](https://jmlr.org/papers/v18/16-337.html)

Henry Adams; Tegan Emerson; Michael Kirby; Rachel Neville; Chris Peterson; Patrick Shipman; Sofya Chepushtanova; Eric Hanson; Francis Motta; Lori Ziegelmeier (2017). Journal of Machine Learning Research.

- Relevance: Vectorize PH for finite Koopman regression.
- Limit: Fit image ranges/resolution on training data and control feature count.
- Screening: Title/method scope screened; full-text review pending.

**P45 · Methods · Journal article**

[Ripser: efficient computation of Vietoris–Rips persistence barcodes](https://doi.org/10.1007/s41468-021-00071-5)

Ulrich Bauer (2021). Journal of Applied and Computational Topology.

- Relevance: Practical computation reference for rolling-window PH.
- Limit: Cost grows with point count and homology degree.
- Screening: Publisher abstract screened.

**P46 · Extension · Journal article**

[A roadmap for the computation of persistent homology](https://doi.org/10.1140/epjds/s13688-017-0109-5)

Nina Otter; Mason A Porter; Ulrike Tillmann; Peter Grindrod; Heather A Harrington (2017). EPJ Data Science.

- Relevance: Compare algorithms/complexes and choose tractable PH settings.
- Limit: Methods review; prioritize H0/H1 for initial experiments.
- Screening: Title/method scope screened; full-text review pending.

**P59 · Methods · Journal article**

[A hands-on tutorial on network and topological neuroscience](https://doi.org/10.1007/s00429-021-02435-0)

Eduarda Gervini Zampieri Centeno; Giulia Moreni; Chris Vriend; Linda Douw; Fernando Antônio Nóbrega Santos (2022). Brain Structure and Function.

- Relevance: Accessible entry point with practical network/topology workflow for colleagues.
- Limit: Tutorial; distinguish illustrative analyses from hypothesis tests.
- Screening: Publisher abstract screened.

### Higher-order

**P47 · Background (deferred) · Journal article**

[Hypergraph reconstruction from dynamics](https://doi.org/10.1038/s41467-025-57664-2)

Robin Delabays; Giulia De Pasquale; Florian Dörfler; Yuanzhao Zhang (2025). Nature Communications.

- Relevance: Closest dynamics-to-hypergraph inference precedent with EEG application.
- Limit: Thresholded coactivity hyperedges do not prove irreducible causal interactions.
- Screening: Publisher abstract screened.

**P48 · Background (deferred) · Journal article**

[Networks beyond pairwise interactions: Structure and dynamics](https://doi.org/10.1016/j.physrep.2020.05.004)

Federico Battiston; Giulia Cencetti; Iacopo Iacopini; Vito Latora; Maxime Lucas; Alice Patania; Jean-Gabriel Young; Giovanni Petri (2020). Physics Reports.

- Relevance: Definitions and measures for graphs, hypergraphs and simplicial complexes.
- Limit: Review; choose one reproducible construction before feature expansion.
- Screening: Title/method scope screened; full-text review pending.

**P49 · Background (deferred) · Journal article**

[The physics of higher-order interactions in complex systems](https://doi.org/10.1038/s41567-021-01371-4)

Federico Battiston; Enrico Amico; Alain Barrat; Ginestra Bianconi; Guilherme Ferraz de Arruda; Benedetta Franceschiello; Iacopo Iacopini; Sonia Kéfi; Vito Latora; Yamir Moreno; Micah M. Murray; Tiago P. Peixoto; Francesco Vaccarino; Giovanni Petri (2021). Nature Physics.

- Relevance: Clarifies collective effects of genuine group interactions.
- Limit: Higher-order representation alone does not establish higher-order mechanism.
- Screening: Title/method scope screened; full-text review pending.

**P50 · Background (deferred) · Journal article**

[Disentangling high-order mechanisms and high-order behaviours in complex systems](https://doi.org/10.1038/s41567-022-01548-5)

Fernando E. Rosas; Pedro A. M. Mediano; Andrea I. Luppi; Thomas F. Varley; Joseph T. Lizier; Sebastiano Stramaglia; Henrik J. Jensen; Daniele Marinazzo (2022). Nature Physics.

- Relevance: Essential guard against overinterpreting coactivation groups.
- Limit: Separate measured dependence from interaction terms in the model.
- Screening: Title/method scope screened; full-text review pending.

**P51 · Background (deferred) · Journal article**

[Charting higher-order models of brain function beyond pairwise interactions](https://doi.org/10.1038/s41467-026-75959-w)

Andrea Santoro; Matteo Neri; Simone Poetto; Davide Orsenigo; Matteo Diano; Marilyn Gatica; Giovanni Petri (2026). Nature Communications.

- Relevance: Recent comparison of topological and information-theoretic HOI observables.
- Limit: Pairwise models can remain competitive; more structure need not improve task prediction.
- Screening: Title/method scope screened; full-text review pending.

### System identification

**P52 · Methods · Journal article**

[Discovering governing equations from data by sparse identification of nonlinear dynamical systems](https://doi.org/10.1073/pnas.1517384113)

Steven L. Brunton; Joshua L. Proctor; J. Nathan Kutz (2016). Proceedings of the National Academy of Sciences.

- Relevance: SINDy baseline and foundation for sparse hypergraph reconstruction.
- Limit: Derivative estimation can be fragile with noisy discrete trajectories.
- Screening: Publisher abstract screened.

**P53 · Methods · Journal article**

[Data-driven discovery of coordinates and governing equations](https://doi.org/10.1073/pnas.1906995116)

Kathleen Champion; Bethany Lusch; J. Nathan Kutz; Steven L. Brunton (2019). Proceedings of the National Academy of Sciences.

- Relevance: Joint representation/dynamics alternative to Koopman feature engineering.
- Limit: Include only if learned coordinates are needed after simpler baselines.
- Screening: Publisher abstract screened.

**P54 · Extension · Proceedings/chapter**

[Detecting strange attractors in turbulence](https://doi.org/10.1007/bfb0091924)

Floris Takens (1981). Lecture Notes in Mathematics; Dynamical Systems and Turbulence, Warwick 1980.

- Relevance: Original delay-embedding foundation for temporal observables.
- Limit: Embedding assumptions need care with noise, forcing and nonstationarity.
- Screening: Title/method scope screened; full-text review pending.
