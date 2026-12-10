# Project bibliography

Use this bibliography with the [Duffing warning study](../../experiments/duffing/README.md).
The [combined BibTeX file](references.bib) has 102 entries. It keeps the citation keys from the 60-entry [earlier literature catalog](PHASE0_READING_GUIDE.md).

## Project evidence

| Item | Source |
| --- | --- |
| Reference solver, data, and clean switch test | [Duffing team handoff release](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/releases/tag/duffing-team-handoff-v1) |
| Warning lead, alert counts, and scoring definitions | [Terms and measurements](../../experiments/duffing/TERMS.md) |
| Fourth-order Runge–Kutta forecast and solver comparison | [Integrator code](../../experiments/duffing/evolution/release/DuffingPairedWarning/upgrade_study/forecast_integrators.py), [solver benchmark](../../experiments/duffing/evolution/release/DuffingPairedWarning/runs/upgrade_first_entry_v1/integrator_benchmark.json) |
| State estimate, sampling, and forecast features | [Forecast implementation](../../experiments/duffing/evolution/release/DuffingPairedWarning/transition_study.py), [Chebyshev study](../../experiments/duffing/chebyshev/README.md) |
| Fixed alert settings and paired switch counts | [Selected settings](../../experiments/duffing/evolution/evidence/frozen_selection.json), [confirmation results](../../experiments/duffing/evolution/evidence/confirmation_results.json) |

## Earlier research catalog

The [annotated reading guide](PHASE0_READING_GUIDE.md) covers quantum tunneling, perceptual switching, neural fields, Koopman methods, and nonlinear system identification.
Use P01 and P02 for Maksymov’s early models, P18 for lateral inhibition, P22–P36 for Koopman methods and related work, and P52 for sparse discovery of dynamical equations.

The discussions also used preprints of entries in that catalog. Use the same citation key for the published work.

| Catalog entry | Preprint |
| --- | --- |
| P01, Maksymov | [Optical illusion recognition](https://arxiv.org/abs/2407.11013) |
| P02, Maksymov | [Quantum-tunnelling oscillators](https://arxiv.org/abs/2604.03940) |
| P32, Li and colleagues | [Dictionary learning with a Duffing example](https://arxiv.org/abs/1707.00225) |
| P33, Turja and colleagues | [Brain network dynamics](https://arxiv.org/abs/2306.03088) |
| P36, Dogra and Redman | [Neural network optimization with the Koopman operator](https://arxiv.org/abs/2006.02361) |

## Oscillator, state estimate, and forecast

- Philip Holmes (1979). *A nonlinear oscillator with a strange attractor*. Background on the driven nonlinear oscillator. [Source](https://cir.nii.ac.jp/crid/1360292621181397120)
- R. E. Kalman (1960). *A New Approach to Linear Filtering and Prediction Problems*. The linear filter and its covariance update. [Source](https://doi.org/10.1115/1.3662552)
- Dan Simon (2006). *Optimal State Estimation: Kalman, H Infinity, and Nonlinear Approaches*. The extended Kalman filter for nonlinear state estimates. [Source](https://doi.org/10.1002/0470045345)
- Ernst Hairer, Syvert P. Nørsett, and Gerhard Wanner (1993). *Solving Ordinary Differential Equations I: Nonstiff Problems*. Runge–Kutta methods and numerical error. Also used in the integrator comparison. [Source](https://doi.org/10.1007/978-3-540-78862-1)
- SciPy developers. *DOP853*. Software reference for the adaptive solver that generates reference trajectories in later tests. [Source](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DOP853.html)
- I. M. Sobol (1967). *On the distribution of points in a cube and the approximate evaluation of integrals*. Basis for the sequence that samples the starting-state uncertainty. [Source](https://doi.org/10.1016/0041-5553(67)90144-9)
- Stephen Joe and Frances Y. Kuo (2008). *Constructing Sobol Sequences with Better Two-Dimensional Projections*. Direction numbers used by the SciPy Sobol generator. [Source](https://doi.org/10.1137/070709359)
- SciPy developers. *Sobol*. Software reference for Sobol sampling and its balance properties. [Source](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html)
- Lloyd N. Trefethen (2019). *Approximation Theory and Approximation Practice, Extended Edition*. Background on Chebyshev polynomials and choices of sample points. [Source](https://doi.org/10.1137/1.9781611975949)
- Laurent Demanet and Lexing Ying (2010). *On Chebyshev interpolation of analytic functions*. Background on interpolation. The study fits a local polynomial of degree two to physics forecasts. [Source](https://math.mit.edu/icg/papers/cheb-interp.pdf)
- Ryan S. Park and Daniel J. Scheeres (2006). *Nonlinear Mapping of Gaussian Statistics: Theory and Applications to Spacecraft Trajectory Design*. Background on state transition matrices and tensors. These give derivatives of a forecast with respect to its starting state. The Chebyshev fit estimates the local forecast map from propagated samples. [Source](https://doi.org/10.2514/1.20177)

## Neural network, search, and evaluation

- Kyunghyun Cho and colleagues (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. Original description of the gated recurrent unit. [Source](https://doi.org/10.3115/v1/D14-1179)
- PyTorch contributors. *GRU*. Use the software equations to check the order of the gate operations. [Source](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html)
- Diederik P. Kingma and Jimmy Ba (2014). *Adam: A Method for Stochastic Optimization*. Adam updates the neural network weights during training. [Source](https://arxiv.org/abs/1412.6980)
- Ilya Loshchilov and Frank Hutter (2019). *Decoupled Weight Decay Regularization*. Background for training runs that use AdamW. [Source](https://arxiv.org/abs/1711.05101)
- Rainer Storn and Kenneth Price (1997). *Differential Evolution – A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces*. Differential evolution searches over model settings, parameters, and alert rules. The selective alert search uses fixed network weights. [Source](https://doi.org/10.1023/A:1008202821328)
- Takaya Saito and Marc Rehmsmeier (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*. Background on rare-event evaluation from the warning-design discussion. Use the study scoring rules for warning lead and alert counts. [Source](https://doi.org/10.1371/journal.pone.0118432)
- Marten Scheffer and colleagues (2009). *Early-warning signals for critical transitions*. Related research on warning signals. The study measures forced switches on a fixed forecast horizon. [Source](https://doi.org/10.1038/nature08227)

## Earlier experiments and related methods

- S. J. Desjardins and Rémi Vaillancourt (2011). *Ordinary Differential Equations, Laplace Transforms and Numerical Methods for Engineers*. Chapter 10 covers Runge–Kutta and multistep predictor–corrector methods. [Source](https://www.site.uottawa.ca/~remi/ode.pdf)
- Arnaud Doucet and Adam M. Johansen (2008). *A Tutorial on Particle Filtering and Smoothing: Fifteen Years Later*. Particle filtering background from the initial warning design. This link gives the tutorial manuscript. [Source](https://www.stats.ox.ac.uk/~doucet/doucet_johansen_tutorialPF.pdf)
- Luis Pineda and colleagues (2022). *Theseus: A Library for Differentiable Nonlinear Optimization*. Related work for the joint state refinement discussion. [Source](https://proceedings.neurips.cc/paper_files/paper/2022/hash/185969291540b3cd86e70c51e8af5d08-Abstract.html)
- Joseph D. Hart (2024). *Attractor reconstruction with reservoir computers: The effect of the reservoir's conditional Lyapunov exponents on faithful attractor reconstruction*. Background from the reservoir stability discussion. [Source](https://pubmed.ncbi.nlm.nih.gov/38579149/)
- James D. Meiss (2015). *Thirty years of turnstiles and transport*. Background on transport in nonlinear dynamics from the discussion of invariant tori. [Source](https://pubmed.ncbi.nlm.nih.gov/26428555/)
- Girolamo Oddo. *PhyGRU - A Physics-Biased Variant for Gated Recurrent Unit*. Related physics-guided design discussed during model selection. [Source](https://github.com/GirolamoOddo/PhyGRU)

## Documentation and figures

- AeroSpace and Defence Industries Association of Europe. *ASD-STE100 Simplified Technical English*. Writing standard for the project documentation. [Source](https://www.asd-ste100.org/)
- Chartosaur. *Chartosaur. Data Visualization and Storytelling*. General source from the forecast visualizer discussion. [Source](https://www.chartosaur.com/)

## Forecast alternatives from the project discussions

- Håvard Kvamme, Ørnulf Borgan (2019). *Continuous and Discrete-Time Survival Prediction with Neural Networks*. Time-to-event formulation. [Source](https://arxiv.org/abs/1910.06724)
- Hunter S. Heidenreich, Pantelis R. Vlachas, Petros Koumoutsakos (2024). *Deconstructing Recurrence, Attention, and Gating: Investigating the transferability of Transformers and Gated Recurrent Neural Networks in forecasting of dynamical systems*. Attention and gated recurrence for dynamical forecasts. [Source](https://arxiv.org/abs/2410.02654)
- Albert Gu, Karan Goel, Christopher Ré (2021). *Efficiently Modeling Long Sequences with Structured State Spaces*. Structured state-space layers for long sequences. [Source](https://arxiv.org/abs/2111.00396)
- Jimmy T.H. Smith, Andrew Warrington, Scott W. Linderman (2022). *Simplified State Space Layers for Sequence Modeling*. Simplified state-space layers. [Source](https://arxiv.org/abs/2208.04933)
- Albert Gu, Tri Dao (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. Selective state-space layers. [Source](https://arxiv.org/abs/2312.00752)
- Tri Dao, Albert Gu (2024). *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*. State-space duality and Mamba-2. [Source](https://arxiv.org/abs/2405.21060)
- Aakash Lahoti, Kevin Y. Li, Berlin Chen, Caitlin Wang, Aviv Bick, J. Zico Kolter, Tri Dao, Albert Gu (2026). *Mamba-3: Improved Sequence Modeling using State Space Principles*. The Mamba-3 sequence model. [Source](https://arxiv.org/abs/2603.15569)
- Ricky T. Q. Chen, Yulia Rubanova, Jesse Bettencourt, David Duvenaud (2018). *Neural Ordinary Differential Equations*. Learned continuous dynamics. [Source](https://arxiv.org/abs/1806.07366)
- Patrick Kidger, James Morrill, James Foster, Terry Lyons (2020). *Neural Controlled Differential Equations for Irregular Time Series*. Continuous models for irregular observations. [Source](https://arxiv.org/abs/2005.08926)
- Filipe de Avila Belbute-Peres, Yi-fan Chen, Fei Sha (2021). *HyperPINN: Learning parameterized differential equations with physics-informed hypernetworks*. Physics-informed hypernetworks. [Source](https://arxiv.org/abs/2111.01008)
- Aditi S. Krishnapriyan, Amir Gholami, Shandian Zhe, Robert M. Kirby, Michael W. Mahoney (2021). *Characterizing possible failure modes in physics-informed neural networks*. Failure modes of physics-informed training. [Source](https://arxiv.org/abs/2109.01050)
- Lu Lu, Pengzhan Jin, George Em Karniadakis (2019). *DeepONet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators*. Operator learning with DeepONet. [Source](https://arxiv.org/abs/1910.03193)
- Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar (2020). *Fourier Neural Operator for Parametric Partial Differential Equations*. Operator learning with Fourier features. [Source](https://arxiv.org/abs/2010.08895)
- Bilal Ahmed, Yuqing Qiu, Diab W. Abueidda, Waleed El-Sekelly, Tarek Abdoun, Mostafa E. Mobasher (2025). *Physics-informed Multiple-Input Operators for efficient dynamic response prediction of structures*. Physics-informed operators for structural response. [Source](https://arxiv.org/abs/2505.07090)
- Miles Cranmer (2023). *Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl*. Symbolic regression. [Source](https://arxiv.org/abs/2305.01582)
- Xiaocheng Shang, Hans Christian Öttinger (2018). *Structure-preserving integrators for dissipative systems based on reversible-irreversible splitting*. Structure-preserving integration for dissipative systems. [Source](https://arxiv.org/abs/1804.05114)

## Source coverage

This bibliography uses the available project discussion excerpts, the earlier reading catalog, and the files for the released tests. Some excerpts give only a partial link. Those links need the original citation before they can identify a source. The forecast alternatives above record ideas from the discussions. See the project evidence for the methods and comparisons in the release.
