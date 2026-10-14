# QT architecture and Koopman feasibility — Phase 0

**Decision: MODIFY the Koopman component, then proceed with a bounded feasibility experiment.**

**Audit date:** 14 October 2026. **Scope:** architecture, equations, source inspection, state definition, observables, prior methods, and failure conditions. This is a completed conceptual/source audit, not a completed reproduction or forecasting experiment. No full proposed system was implemented or trained.

The strongest finding is that the original QT-DNN's plotted “time” sequence is assembled from separately initialized and trained networks. It is not the free evolution of one recurrent network with frozen weights. The newer QT oscillator does have genuine temporal state: a complex wavefunction. Public QT-RNN and QT-ESN code also already provides recurrence, and the QT-ESN includes leakage and autonomous feedback. Therefore, adding “dynamics,” “recurrence,” or “leakage” alone would not establish novelty. [R01–R02, R11–R13]

A finite Koopman approximation is reasonable for a frozen recurrent QT model over a specified domain and horizon. It is poorly motivated as a forecasting interpretation of the original retraining sequence, and offers little fundamental linearization benefit for a fixed-potential Schrödinger solver that is already linear in its wavefunction. For the manifesto's Duffing task, treat it as a testable learned surrogate and training constraint, with a conventional deep Koopman baseline. [R04–R07, R10; A02]


## 1. Existing QT architecture

### 1.1 Original QT-DNN: feedforward classification plus repeated training

**Published architecture:** the Necker model uses 100 image inputs, three hidden layers of 20 nodes, and two softmax outputs. Rubin images use 20 × 20 pixels, giving 400 inputs in the corresponding released script. Hidden activations are rectangular-barrier transmission coefficients. Connection weights are learned by backpropagation. [R01, §II.1, Fig. 2; R11]

**Critical temporal distinction:** R01 §II.2 and §III explicitly describe repeating random initialization, training on disambiguated images, and evaluation on an ambiguous image. Each pair of points in Fig. 4 uses a unique set of weights; the paper describes 40 runs. The released pseudorandom Necker script performs 50 realizations for each of three barrier widths; its quantum-random counterpart performs 40. The plotting label is “Time (arb. units),” but the source loop indexes separate trained realizations. [R01, §§II.2–III; R11; [pinned executable loop](https://github.com/IvanMaksymov/DeepTunnel/blob/52bef5540d48687f875087e46e051197b73ac56a/DeepTunnel_Necker_manuscript.py#L155-L245)]

With image and weights fixed, the inspected classifier is deterministic. Hidden layer number is computational depth, not physical time. Neither the transmission formula nor softmax samples a tunnelling event. Random initialization across runs produces an ensemble of outputs. It does not by itself establish deterministic chaos, a dwell-time mechanism, or a Markovian perceptual trajectory. These are **inferences from the equations and code**, narrower than the paper's cognitive interpretation.

### 1.2 Newer QT oscillator: genuine wavefunction evolution

R02 §2 and Appendix A evolve a Gaussian wave packet under a one-dimensional Schrödinger equation. Single parabolic, symmetric double-well/barrier, and asymmetric landscapes produce evolving spatial probability distributions. Integrals over the left and right regions define percept probabilities. The evolving state contains both real and imaginary wavefunction components; relative phase matters. [R02, Figs. 3–6, Eqs. (1), (9)–(17)]

This is a different computational object from the algebraic QT-DNN. The neural-network part of R02 §4 retains the feedforward topology; conceptual oscillator motivation does not mean that each hidden neuron numerically integrates its own wavefunction. R02 §4.1 describes repeated inference as a changing signal, but the displayed deterministic feedforward equations alone cannot produce changing outputs for identical inputs and fixed weights. R02 §5.2 introduces weight randomization as an optional mechanism. The original executable loop is clearer evidence for the origin of the original plotted sequence. A frozen-network temporal mechanism in the newer optical-illusion classifier remains **unverified** without an exact figure-to-script mapping.

R02 §3 and Appendix B also examine networks of potential wells using a stationary Hamiltonian eigenproblem. Changing a landscape and comparing its energy spectrum is not automatically online adaptation of neural weights.

### 1.3 Existing recurrent QT implementations must be included in the comparison

The author's tutorial repository contains both [QT-RNN](https://github.com/IvanMaksymov/Quantum-Tunnelling-Neural-Networks-Tutorial/blob/8b8b20231087a39a25fbb36ad0710da6eb66ef1b/QT-RNN/rnn_qt.py#L122-L150) and [QT-ESN](https://github.com/IvanMaksymov/Quantum-Tunnelling-Neural-Networks-Tutorial/blob/8b8b20231087a39a25fbb36ad0710da6eb66ef1b/QT_ESN_tutorial_paper_final.py#L94-L124) implementations. [R13]

| Model | Evolving state | Source of time/sequence dependence | What is established here |
| --- | --- | --- | --- |
| Original QT-DNN | No persistent inference state in the inspected feedforward pass | Different initializations and training runs; weights change during training | Source loop and paper agree on distinct realizations |
| QT oscillator | Complex wavefunction over the spatial mesh | Time-dependent Schrödinger propagation | Equations and FDTD source inspected |
| Stationary well network | Eigenfunctions/eigenvalues for a chosen potential | Landscape comparisons, not necessarily a time trajectory | Stationary spectral analysis in R02 Appendix B |
| QT-RNN | Hidden vector `h` | Recurrent update over input tokens | `forward` resets `h` at each sequence, then stores intermediate hidden states |
| QT-ESN | Reservoir vector, plus feedback input in generative mode | Leaky recurrence and predicted-output feedback | Signed random reservoir, leaky update, ridge readout, free-running loop |
| Manifesto model | Neural drive, adaptation, forcing phase | Proposed continuous recurrent dynamics | Specification only; absent from supplied ZIP implementation |

Signed reservoir weights already supply positive and negative influences. They do not enforce a fixed excitatory/inhibitory identity for each source neuron. A leaky reservoir is also not the same as an explicit slow adaptation state. These distinctions are where a more specific contribution could lie. [R13; A02]

## 2. Relevant equations and variable meanings

### 2.1 Rectangular-barrier activation: full law and source conventions

Let `a_b` be barrier width, `V_b > 0` barrier height, `E` incident energy, `m` particle mass, and `hbar` the reduced Planck constant. This report renames the paper's barrier width `a` to `a_b` to avoid confusion with neuronal adaptation. The stationary scattering equation is

$$
\left[-\frac{\hbar^2}{2m}\frac{d^2}{dx^2}+V(x)\right]\Psi(x)=E\Psi(x),
$$

where `V(x)=V_b` inside the barrier and zero outside. Define dimensionless energy and thickness

$$
e=E/V_b,\qquad \ell=a_b\sqrt{2mV_b}/\hbar.
$$

The published transmission law becomes

$$
T(e;\ell)=
\begin{cases}
\left[1+\dfrac{\sinh^2(\ell\sqrt{1-e})}{4e(1-e)}\right]^{-1},&0<e<1,\\[6pt]
(1+\ell^2/4)^{-1},&e=1,\\[4pt]
\left[1+\dfrac{\sin^2(\ell\sqrt{e-1})}{4e(e-1)}\right]^{-1},&e>1.
\end{cases}
$$

This is an algebraic change of variables from R01 Appendix Eqs. (3)–(5) in the inspected arXiv v2, also R02 Appendix C Eqs. (24)–(26). For fixed positive thickness, `T → 0` as `e → 0+`; it is not a step function at the barrier. The super-barrier branch contains resonances and must be preserved in a faithful reference implementation. The negative-energy zero branch is an implementation convention in R11/R13, not another physical incident-energy regime of the scattering derivation.

The inspected Necker source uses

$$
v^{(j)}=W_j h^{(j-1)},\qquad
h^{(j)}=T(E=g_E v^{(j)};a_b,V_b),\qquad j=1,2,3,
$$
$$
p_i=\frac{\exp((W_4h^{(3)})_i)}{\sum_r\exp((W_4h^{(3)})_r)},\qquad h^{(0)}=\text{flattened image}.
$$

Here `g_E=10` is the source's `ampl`, converting a weighted drive into its numerical energy in eV; `V_b=30 eV`; thicknesses are `ell=0.5,1,1.5`. The source converts eV to joules inside dimensional square roots using the electron charge. No sigmoid energy map or bias terms appear in this particular feedforward script. [R11, `DeepTunnel_Necker_manuscript.py`, lines 13–70, 107–114, 155–240]

For training, a derivative with respect to the actual preactivation must include the chain rule:

$$
\frac{dT(g_Ev)}{dv}=g_E\frac{dT}{dE},\qquad
\frac{dT(\sigma(v);\ell)}{dv}=\frac{dT}{de}\sigma(v)(1-\sigma(v)).
$$

R01 Eq. (6) and R02 Eq. (27) give energy derivatives. The original script multiplies errors by `diffT(..., ampl*v, ...)` without explicitly multiplying by `ampl`. This is a code discrepancy to document when reproducing the exact source and correcting mathematical gradients; a learning-rate adjustment alone does not automatically make all layer updates equivalent.

**Local numerical check, not a model reproduction:** extracting only `T`, `diffT`, and `Softmax` from R11 through Python AST, without executing its training/plotting program, gave the following for `ell=1`, `V_b=30 eV`:

| E (eV) | 3 | 15 | 27 | 30 | 33 | 60 |
| --- | --- | --- | --- | --- | --- | --- |
| Transmission | 0.23009539 | 0.62929027 | 0.77690336 | 0.80000000 | 0.81980837 | 0.91868771 |

The dimensional and dimensionless values agreed to displayed machine precision. Central finite differences with energy step `1e-4 eV` matched `diffT` with maximum absolute discrepancy `2.42e-12` at these points. At drive `v=1.5`, the derivative of `T(10v)` was `0.18061830`, versus source factor `0.01806183`, a ratio of 10. At exactly `E=0`, the source returned `T=0` with divide warnings and `diffT=NaN`. Thus smooth endpoint handling and source-faithful versus corrected-gradient modes need separate records. No training accuracy claim follows from these checks.

### 2.2 Genuine oscillator state and readout

The dynamical oscillator uses

$$
i\hbar\partial_t\Psi=H\Psi,\qquad
H=-\frac{\hbar^2}{2m}\partial_{xx}+V(x).
$$

Writing `Psi=u+iv` gives

$$
\dot u=H v/\hbar,\qquad \dot v=-H u/\hbar.
$$

Here `x` is spatial position; `u,v` are real and imaginary amplitudes, not neural voltage or mechanical velocity. The initial packet is proportional to

$$
\exp[-(x-x_0)^2/(2\sigma_x^2)]\exp[ik_0(x-x_0)],
$$

with center `x_0`, packet width `sigma_x`, and wave number `k_0`. Normalization gives `integral |Psi|^2 dx=1`. Region probabilities are

$$
P_L(t)=\int_{x < x_c}|\Psi(x,t)|^2dx,\qquad P_R(t)=1-P_L(t),
$$

where `x_c` is the dividing barrier coordinate. R02 Appendix A specifies FDTD and `Delta t=m(Delta x)^2/(4 hbar)`, mesh size 4001, and 3 million time steps. The available book FDTD script instead defaults to 100,000 steps and plots the final wave amplitude. It is an implementation starting point, not a one-command reproduction of every published probability plot. Its actual update uses sequential real/imaginary assignments, so record the numerical scheme's time staggering rather than assuming every stored array has the same physical time. [R02, Eqs. (9)–(17); R12]

For fixed real potential and suitable closed boundary conditions, a spatial discretization gives a linear wavefunction propagator. The density matrix `rho=Psi Psi*` obeys `rho_next=U rho U*`; its full coherences also evolve linearly. Nonlinear-looking probabilities do not mean the underlying Schrödinger dynamics is a nonlinear neural ODE. This is an **inference** from the stated equation, not a claim that the source FDTD update is exactly unitary.

### 2.3 Existing recurrent updates

The tutorial QT-RNN's implemented recurrence is

$$
h_{k+1}=T\!\left(g_E(W_{xh}u_k+W_{hh}h_k+b_h);a_b,V_b\right),
\qquad o_k=W_{hy}h_k+b_y.
$$

Here `u_k` is a token input and `h_k` a 64-dimensional default hidden state; the output is computed from the final hidden state. It is driven sequence processing, not automatically an autonomous oscillator. The inspected `backprop` also uses `Whh @ temp` where the usual column-vector reverse recurrence requires `Whh.T @ temp`; this and the energy scaling merit independent gradient checks before reuse. [R13, `QT-RNN/rnn_qt.py`, lines 122–200]

The QT-ESN has

$$
s_{k+1}=(1-\lambda)s_k+\lambda T\!\left(g_E[W_{in}(1,u_k)^T+W_rs_k]\right),
\qquad y_{k+1}=W_{out}(1,u_k,s_{k+1})^T.
$$

Its defaults include reservoir size 1000, `lambda=0.3`, reservoir spectral radius scaled to 1.25, and a ridge-trained readout. During autonomous generation it sets `u_next=y_next`. Its closed state is therefore safely taken as `(s_k,u_k)` under that feedback rule. During teacher forcing, future input must be supplied or modeled separately. The source targets Mackey–Glass data and reports an MSE; this audit did not run that experiment or verify its value. [R13, ESN script lines 76–132]

### 2.4 Proposed Duffing model: explicitly an extension

The manifesto's physical reference is

$$
\dot x=w,\qquad
\dot w=-\delta w+\alpha x-\beta x^3+A\cos\theta,\qquad \dot\theta=\omega.
$$

`x` is position, `w` velocity, `delta` damping, `alpha,beta` restoring-force coefficients, `A` forcing amplitude, and `omega` forcing frequency. Candidate defaults are `alpha=beta=1`, `delta=0.2`, `A=0.3`, `omega=1.2`; these do not guarantee that every trajectory is chaotic. The main model receives position history and known phase, not measured velocity or future position. [A02, pp. 2–4]

In neural time `u=t/T_f`, with forcing period `T_f=2pi/omega`, the proposed cell is

$$
e_i=\sigma(v_i),\quad r_i=T(e_i;\ell),
$$
$$
\tau_v\frac{dv_i}{du}=-v_i+\sum_j W_{ij}r_j-g_i a_i+B_iAc,
\qquad
\tau_a\frac{da_i}{du}=-a_i+\kappa_i r_i,
$$
$$
\frac{dc}{du}=-2\pi s,\qquad \frac{ds}{du}=2\pi c,
\qquad W_{ij}=M_{ij}\,\epsilon_j\,\mathrm{softplus}(\Theta_{ij}).
$$

`v_i` is neural drive; `a_i` is slow adaptation; `g_i>0` gives adaptation feedback; `kappa_i>=0` gives accumulation; `tau_v,tau_a>0` are time constants in forcing-period units; `B_i` couples known forcing; `M_ij` is a fixed sparse mask; `epsilon_j=+1` or `-1` fixes the outgoing sign of source neuron j; `Theta` is learned. This source-neuron sign convention is more specific than arbitrary signed recurrence. The proposed 24 excitatory and 8 inhibitory neurons give 32 drives and 32 adaptation variables. [A02, pp. 4–6]

**Fidelity limit:** applying sigmoid before transmission restricts energy to `0<e<1` and excludes the original negative-energy zero branch and all super-barrier resonances. It is a deliberately modified activation pipeline, not a faithful reproduction of the complete original QT-DNN. Keep a separate source-reference model before evaluating this recurrent extension.

## 3. What Maksymov already demonstrates

| Evidence | Demonstration | Limit on the conclusion |
| --- | --- | --- |
| R01 §§II–IV, Figs. 4–6 | QT activations in a trained image classifier; variable Necker/Rubin outputs across trained realizations; thresholded binary interpretation; comparison with ReLU/sigmoid using dynamic time warping | Does not establish temporal prediction by one frozen network, a validated physiological clock, or universal QT superiority |
| R02 §2, Figs. 3–6 | Explicit wave-packet propagation, tunnelling, interference, and time-varying left/right probabilities under different potentials | Qualitative cognitive comparison; not a fitted Duffing predictor or evidence of a biological quantum mechanism |
| R02 §3, Appendix B | Coupled well landscapes and changes in stationary energy spectra | Not evidence of a trained adaptive excitatory/inhibitory neural cell |
| R02 §4, Figs. 10–14 | QT neural classification of ambiguous images and a civilian/military-truck example | Reported cognitive interpretations do not substitute for controlled forecasting comparisons; no vehicle accuracy is independently reproduced here |
| R13 released scripts | QT recurrence in a token RNN; leakage, signed recurrence, ridge readout, and autonomous feedback in a QT reservoir | Source availability is confirmed; end-to-end numerical performance and all training gradients are not certified |

A quantum random-number source can change initialization statistics. It does not establish sensitive dependence on initial conditions for a fixed autonomous dynamical law. A chaos claim would need a specified state/update and evidence such as Lyapunov or perturbation analysis; switching-looking ensemble plots are insufficient. **This is this audit's inference.**

## 4. What appears absent, and what our model would add

Absence statements below refer to the inspected papers and pinned scripts, not the author's entire body of work.

| Component | Existing evidence | Proposed addition or qualification |
| --- | --- | --- |
| QT activation | Present | Reuse with verified gradients; do not claim activation novelty |
| True temporal evolution | Present in wavefunction solver and recurrent tutorial models | Select and instrument one dynamical system with frozen inference parameters |
| Neural recurrence | Present in QT-RNN and QT-ESN | Do not claim first recurrent QT model |
| Leak | Present in QT-ESN | Explicit continuous cell/leak integration may differ; leak alone is not new |
| Negative coupling | Present in signed QT reservoir | Fixed excitatory/inhibitory source identities and sparse learned magnitudes are a more specific design choice |
| Explicit slow adaptation state with subtractive feedback | Not found in the inspected recurrences | Add `a_i`, its dynamics, positivity convention, and controlled removal |
| Internal learned Koopman predictor with losses updating QT cell | Not found in the inspected QT papers/scripts | Joint lift/cell training and separate neural/linear-latent forecast routes |
| Duffing from position history and known phase | Not found in the inspected QT sources | A defined partial-observation forecast task, state estimator, and frozen protocol |
| Learned Koopman coordinates and Duffing benchmarking | Already present in broader literature | Li et al. study an **unforced** Duffing system with learned dictionaries; our forcing/history task differs but is not a first use of Koopman for Duffing [R06] |
| Evidence that the combined model improves accuracy or cost | Absent from supplied project | Requires matched conventional/deep-Koopman controls, seeds, ablations, and failure reporting |

Lusch et al. already combine learned representations, reconstruction, and latent evolution losses. Their continuous-spectrum treatment includes a state-dependent parameterization of the latent operator, which is not identical to one universal fixed matrix. This precedent supports learning observables but does not prove that the manifesto's fixed 16-dimensional lift can close forced Duffing dynamics. [R07]

**Defensible proposed contribution:** evaluate a specifically constrained QT recurrent cell with adaptation and source-signed inhibition, jointly trained with a phase-aware Koopman surrogate, on partially observed forced Duffing forecasts. Novelty and benefit remain hypotheses. No priority claim is justified by this targeted audit.

## 5. Proposed definition of X(t)

A state must contain enough information that its next value is determined by its current value and declared inputs. A readout can be much smaller and fail this test.

### 5.1 State for each existing QT model

- **Frozen feedforward classifier:** there is no nontrivial within-trial autonomous trajectory to extract from a repeated identical image. Layer activations can be inspected, but are not time samples. To analyze optimization instead, the state would need weights, optimizer memory, sample/order index, and the random process. That is a different research question. Never join independent retrained networks into one neural trajectory.
- **QT oscillator:** use `X_osc(t)=[Re Psi(x_1,t),...,Re Psi(x_N,t), Im Psi(x_1,t),...,Im Psi(x_N,t)]`, with potential, boundary conditions, and numerical time staggering specified. An exact implementation state must include any lagged arrays used by its integrator. For a fixed-potential ideal solver this is already a linear state evolution. If global-phase invariance matters, use a density matrix or a justified reduced representation rather than throwing away relative phase.
- **QT-RNN:** use `X_k=h_k`, conditioned on `u_k`, with sequence resets explicit. An autonomous analysis requires an input generator or a fixed input protocol.
- **QT-ESN:** use `(s_k,u_k)` in autonomous feedback mode; keep the readout and feedback rule fixed. Teacher-forced and autonomous data represent different systems.

`[P_L,P_R]` is not generally a closed wavefunction state. It discards probability current and coherences. A two-state counterexample computed here uses `H=[[0,1],[1,0]]`, `hbar=1`, `Delta t=0.2`: initial wavefunctions `(1,+i)/sqrt(2)` and `(1,-i)/sqrt(2)` both have probabilities `(0.5,0.5)`. After `exp(-iH Delta t)`, their probabilities are approximately `(0.694709,0.305291)` and `(0.305291,0.694709)`. Identical probability readouts can therefore have different futures. Delay features may help, but closure must be tested.

### 5.2 Recommended state for the manifesto experiment

$$
\boxed{X(t)=q(t)=(v_1,\ldots,v_{32},a_1,\ldots,a_{32},c,s)\in\mathbb R^{66},\qquad c^2+s^2=1.}
$$

Use a history estimator to initialize the 64 neural variables from 128 past position/phase samples. Append the known phase at the forecast origin. During the forecast, supply no new measured position. Activity `r`, instantaneous recurrent current `Wr`, and adaptation current `g*a` are derived readouts, not additional independent state. Fix all model parameters during each evaluated rollout. [A02]

This is the state of the **learned recurrent model**. The reference physical system has state `(x,w,c,s)` on a three-dimensional manifold. Neither the estimator nor a useful Koopman fit guarantees that neural coordinates uniquely identify physical velocity. To interpret learned modes as physical Duffing modes, demonstrate consistent physical-state decoding or a suitable conjugacy/semiconjugacy on the tested domain. The proposed Koopman loss alone does not provide that evidence.

Do not include training targets in X. If future work adds colored noise, adaptive weights, time-varying forcing amplitude, or control, augment state with their memory/generator or use an explicit stochastic/input-aware operator. `c,s` suffice for known fixed-frequency periodic forcing; they do not represent arbitrary future input.

## 6. Candidate Koopman observables and a working DMD/EDMD understanding

### 6.1 What each method does

Given a sampled autonomous update `X_next=F(X)`, the Koopman operator acts on a scalar measurement function:

$$
(\mathcal U f)(X)=f(F(X)).
$$

It is linear **in functions**: `U(af+bg)=aUf+bUg`, even if F is nonlinear. It usually acts on an infinite-dimensional function space. Choosing finitely many features is the approximation. [R04, §2.1; R10]

**DMD:** take snapshot matrices `S_-=[X_0,...,X_(m-1)]`, `S_+=[X_1,...,X_m]`. The least-squares linear update is `A_DMD=S_+ S_-^dagger`, generally fitted with truncated SVD. It is the direct linear baseline on the chosen measurements. [R03, §2, Algorithm 2]

**EDMD:** replace raw measurements by a dictionary `Z=psi(X)`, form `Z_-,Z_+`, and solve

$$
K=\arg\min_K\|Z_+-KZ_-\|_F^2+\lambda\|K\|_F^2
=Z_+Z_-^T(Z_-Z_-^T+\lambda I)^{-1}
$$

for real-valued column features and positive ridge parameter `lambda`. Use linear solves/SVD rather than forming an inverse in implementation. Unregularized `K=Z_+Z_-^dagger`. This column convention is stated explicitly because published row-dictionary conventions can transpose K. EDMD fits the feature evolution in the sampled training distribution; it does not prove an invariant subspace or accurate eigenfunctions. [R04, §§2.2–2.4]

**Eigenfunctions and modes:** if `w* K=mu w*`, then `w*psi(X)` is a candidate eigenfunction only to the accuracy of closure. If a readout is linear, `y=CZ`, a right eigenvector of K maps to a readout mode through C. With a nonlinear decoder `D(Z)`, eigenvectors still describe latent evolution, but linear physical modes do not follow automatically. Continuous-time rates from `log(mu)/Delta t` are branch-dependent and can alias frequencies. [R03–R04, R10]

**Simple conceptual example:** for an angle advancing by a fixed increment, `psi(theta)=(cos theta,sin theta)` evolves by an exact 2 × 2 rotation. DMD fitted here to 100 noiseless samples with increment 0.17 recovered that rotation within `6.7e-16` maximum entry error. A single `cos theta` coordinate lacks the sine/phase information to determine every next sample; a suitable delay can recover it except at degenerate sampling intervals. This toy check illustrates closure, not feasibility of the full QT model.

### 6.2 First observable representation: transparent fixed dictionary

For the 66-state proposed neural model, first use

$$
\boxed{Z_{\rm full}(t)=\psi_0(q(t))=[1,\widetilde v(t),\widetilde a(t),r(t),c(t),s(t)]^T\in\mathbb R^{99}.}
$$

Tildes denote scaling fitted on training trajectories only. The constant supports affine effects. Keeping raw phase preserves its known rotation. Including QT activity captures the nonlinear quantity actually entering the cell's coupling. No physical velocity or future observation is included.

Compare against state-only DMD. The 99-feature dictionary is an intentionally modest nonlinear lift, not asserted exact closure: evolving activity introduces products and derivatives not generally spanned by these functions. Reject redundant near-constant features using training data and record the retained rank.

A capacity-matched **16-feature hand-crafted comparator** is

$$
\psi_{16}= [1,\langle v\rangle_E,\langle v\rangle_I,
\langle a\rangle_E,\langle a\rangle_I,
\langle r\rangle_E,\langle r\rangle_I,
\langle v^2\rangle_E,\langle v^2\rangle_I,
\langle a^2\rangle_E,\langle a^2\rangle_I,
\langle r^2\rangle_E,\langle r^2\rangle_I,
\langle va\rangle_{\rm all},c,s]^T.
$$

E/I subscripts denote means over the proposed excitatory/inhibitory populations. This contains 14 nonphase entries, including the constant, and two exact phase coordinates. Scale nonconstant entries on training data. Population averages can erase heterogeneous neural memory; compare its closure and forecast loss with the fuller dictionary before accepting the compression. Matching feature count does not match every decoder or training parameter.

Fixed sparsity, spectral radius, and mean weight magnitude are model descriptors, not time-varying observables when W is frozen. Activity-dependent currents are more informative. Add elementwise nonlinear terms or currents only if held-out residuals justify them; avoid an unrestricted quadratic dictionary over all 66 coordinates.

### 6.3 Learned lift consistent with the manifesto

$$
z=\psi_\eta(q)=[\phi_\eta(q),c,s]\in\mathbb R^{16},\qquad
K=\begin{pmatrix}
A_{14\times14} & B_{14\times2}\\
0_{2\times14} & R_\vartheta
\end{pmatrix},
$$
$$
R_\vartheta=\begin{pmatrix}\cos\vartheta&-\sin\vartheta\\\sin\vartheta&\cos\vartheta\end{pmatrix},\qquad
\vartheta=2\pi/128.
$$

Here `phi_eta` is a learned 14-output map; the sampled interval is one 128th of a forcing period. Train reconstruction, neural forecast, Koopman forecast, and consistency losses:

$$
\mathcal L=\lambda_{rec}\mathcal L_{rec}+\lambda_N\mathcal L_N+
\lambda_K\mathcal L_K+\lambda_{cons}\|\phi_\eta(F(q))-[K\psi_\eta(q)]_{1:14}\|^2.
$$

Both forecast routes use the same decoder D. The neural route advances q, whereas the Koopman route advances only its initial z by repeated K; do not refresh z from future q during evaluation. Show that Koopman losses reach the QT cell through gradients. Monitor feature variance and decoder growth because scaling `phi` towards zero can reduce consistency error without improving dynamics. These are **proposed model choices**, with learned-observable precedents in R06–R07. The fixed phase block must not be made contractive.

### 6.4 Delays and oscillator observables

If only low-dimensional outputs are available, consider causal delays `psi_delay(k)=[y_k,y_(k-1),...,y_(k-d+1)]`, with a constant and known forcing phase where appropriate. Select delay spacing and length by validation. Never create a delay window that crosses independent realizations or train/test trajectory boundaries. A finite history can improve state reconstruction, but embedding assumptions need checking under noise, forcing, nonstationarity, and symmetry. [R09–R10]

HAVOK decomposes a delay embedding into leading approximately linear coordinates and a residual forcing coordinate. Its forcing signal is useful for interpreting intermittent events; if future residual forcing is unavailable, it is not a free autonomous long-range predictor. No future forcing coordinate may be taken from a held-out trajectory during an open-loop test. [R09]

For the Schrödinger oscillator, begin with complex amplitudes projected onto a small training-fitted basis, or real/imaginary components directly. Region probabilities, position moments, and probability currents are useful readouts. A density-matrix lift preserves coherence but can require O(N²) features, making full use on a 4001-point mesh unattractive. If direct Hamiltonian propagation or a small spectral truncation is equally accurate and cheaper, learned EDMD is unnecessary for that subsystem.

## 7. Ten important references and why they matter

| ID | Reference and primary link | Use and review depth |
| --- | --- | --- |
| R01 | Maksymov (2024), **Quantum-tunneling deep neural network for optical illusion recognition**, APL Machine Learning 2, 036107. [DOI](https://doi.org/10.1063/5.0225771); [inspected arXiv v2](https://arxiv.org/html/2407.11013v2) | Complete arXiv text read, especially §§II–IV and Appendix; original architecture and realization-based sequence. Published metadata verified; equation numbers here follow arXiv v2. |
| R02 | Maksymov (2026), **Quantum-Tunnelling Oscillators for Cognitive Modelling and Neural Computation: Foundations, Machine-Vision Realisation and Applications**, Entropy 28(6), 697. [DOI](https://doi.org/10.3390/e28060697); [inspected arXiv v1](https://arxiv.org/html/2604.03940v1) | Complete arXiv text read, including Appendices A–E. Genuine wavefunction state and distinct neural realization. Publisher bibliographic/version information checked; equation anchors follow arXiv. |
| R03 | Tu, Rowley, Luchtenburg, Brunton & Kutz (2014), **On dynamic mode decomposition: Theory and applications**, Journal of Computational Dynamics 1(2), 391–421. [DOI](https://doi.org/10.3934/jcd.2014.1.391); [author preprint](https://arxiv.org/abs/1312.0041) | Methods review of exact DMD, Algorithm 2, pseudoinverse/SVD, and linear-consistency limitations. |
| R04 | Williams, Kevrekidis & Rowley (2015), **A Data–Driven Approximation of the Koopman Operator: Extending Dynamic Mode Decomposition**, Journal of Nonlinear Science 25, 1307–1346. [DOI](https://doi.org/10.1007/s00332-015-9258-5); [full text](https://arxiv.org/html/1408.4408) | §§2.1–2.4 and deterministic/stochastic interpretation reviewed. Core fixed-dictionary EDMD method. |
| R05 | Brunton, Brunton, Proctor & Kutz (2016), **Koopman Invariant Subspaces and Finite Linear Representations of Nonlinear Dynamical Systems for Control**, PLOS ONE 11(2), e0150171. [DOI](https://doi.org/10.1371/journal.pone.0150171); [author preprint](https://arxiv.org/abs/1510.03007) | Finite state-inclusive representation restrictions reviewed. Important counterargument to a global exact-linearization claim. |
| R06 | Li, Dietrich, Bollt & Kevrekidis (2017), **Extended dynamic mode decomposition with dictionary learning: A data-driven adaptive spectral decomposition of the Koopman operator**, Chaos 27, 103111. [DOI](https://doi.org/10.1063/1.4993854); [full text](https://arxiv.org/html/1707.00225) | Algorithm and §IV.1 reviewed: neural dictionary learning already tested on unforced bistable Duffing, with distinct damping/task from the manifesto. |
| R07 | Lusch, Kutz & Brunton (2018), **Deep learning for universal linear embeddings of nonlinear dynamics**, Nature Communications 9, 4950. [DOI/full text](https://doi.org/10.1038/s41467-018-07210-0) | Architecture, losses, and continuous-spectrum discussion reviewed. Learned representations precede this proposal; variable-frequency latent operator requires careful comparison. |
| R08 | Marrouch, Slawinska, Giannakis & Read (2020; online 2019), **Data-driven Koopman operator approach for computational neuroscience**, Annals of Mathematics and Artificial Intelligence 88, 1155–1173. [DOI/full text](https://doi.org/10.1007/s10472-019-09666-2) | Methods and application reviewed: kernel/delay Koopman analysis of marmoset ECoG, with beta/gamma spatiotemporal components. Direct neural-data precedent, not evidence for QT causation or open-loop Duffing forecasting. |
| R09 | Brunton, Brunton, Proctor, Kaiser & Kutz (2017), **Chaos as an intermittently forced linear system**, Nature Communications 8, 19. [DOI](https://doi.org/10.1038/s41467-017-00030-8); [author preprint](https://arxiv.org/abs/1608.05306) | Delay/HAVOK construction and forcing interpretation reviewed. Connects nonlinear/chaotic systems and neural time-series examples; future forcing availability limits forecasting. |
| R10 | Brunton, Budišić, Kaiser & Kutz (2022), **Modern Koopman Theory for Dynamical Systems**, SIAM Review 64(2), 229–340. [DOI](https://doi.org/10.1137/21M1401243); [author review](https://arxiv.org/abs/2102.12086) | Targeted review of operator definitions, multiple invariant sets, spectra, approximation, inputs, and observability. Not every theorem or example was independently reproduced. |

The references connect Koopman methods to both neural measurements (R08, R09) and neural learning of nonlinear dynamics (R06, R07). These are different claims: successful neural-data decomposition does not establish interpretability of a trained QT network's physical forecast modes.

### Supporting source records, also included in RIS

- **R11 — DeepTunnel author repository**, commit `52bef5540d48687f875087e46e051197b73ac56a`. [Pinned tree](https://github.com/IvanMaksymov/DeepTunnel/tree/52bef5540d48687f875087e46e051197b73ac56a). `DeepTunnel_Necker_manuscript.py` lines 155–245 verify reinitialization/retraining and one evaluation per realization; `Quantum_DeepTunnel_Necker_manuscript.py` lines 156–200 verify quantum-number initialization. No top-level license file was found in the retrieved tree; do not assume another repository's license applies.
- **R12 — Cognition-in-Superposition author repository**, commit `1f29b6f9f4ff403b03bfe4b066b4e5a3ab118eb3`. [Pinned tree](https://github.com/IvanMaksymov/Cognition-in-Superposition/tree/1f29b6f9f4ff403b03bfe4b066b4e5a3ab118eb3). `Book_FDTD_DoubleParabolic.py` provides wavefunction arrays and evolution; `Book_Crank_Nicolson_method.py` is a different two-dimensional double-slit example, not a direct 1D perceptual-model reproduction. Top-level MIT license verified. Inspection also found the auxiliary military-truck alternative script uses the same military-image array for training and test; this cautions against treating that script's score as independent validation, but does not prove every published experiment uses that split.
- **R13 — Quantum-Tunnelling-Neural-Networks-Tutorial**, commit `8b8b20231087a39a25fbb36ad0710da6eb66ef1b`. [Pinned tree](https://github.com/IvanMaksymov/Quantum-Tunnelling-Neural-Networks-Tutorial/tree/8b8b20231087a39a25fbb36ad0710da6eb66ef1b). QT-RNN and QT-ESN implementations inspected. ESN header credits an MIT-licensed upstream demo; no repository-wide license file was found in this separate tutorial tree. Equivalent tutorial files are present inside the MIT-licensed R12 tree; preserve file attribution and verify applicable terms before redistribution.
- **R14 — Entropy publisher version notes.** [Version record](https://www.mdpi.com/1099-4300/28/6/697/notes). Publication 16 June 2026; updated PDF listed 22 June; HTML update listed 4 September. Direct publisher downloads returned 403/429 during this audit. Full-text equation review used the accessible arXiv version, not an assumed byte-identical publisher PDF. arXiv's rendered header dates are not substituted for the publication/version history.

## 8. Things that could invalidate our approach

| Failure or inappropriate use | Why it matters | Required response / discriminating check |
| --- | --- | --- |
| Treating independently retrained networks as successive states | No fixed neural evolution law links the plotted samples | Abandon this interpretation of R01 curves; use a genuine recurrent or oscillator trajectory |
| Applying nonlinear lifting to an already linear fixed-Hamiltonian wavefunction | May add cost without additional dynamical insight | Compare directly with Hamiltonian/spectral propagation; remove learned Koopman component if redundant |
| Missing phase/coherence/input/adaptation memory | Identical observed states can have different futures | Full-state versus reduced-state comparison; residuals conditioned on omitted variables; wavefunction counterexample above |
| Expecting exact global finite linearization of multistability/chaos | Multiple equilibria and nontrivial attractors obstruct strong state-inclusive global representations under standard regularity assumptions | Interpret K as a local/domain-limited approximation. These restrictions do not forbid every finite observable subspace, nonlinear decoder, or approximate predictor [R05, R10] |
| Continuous spectrum or state-dependent frequency | A small fixed K supplies only finitely many exponential/time-polynomial components | Compare lift sizes and horizons; consider local/parameter-dependent models only as an explicitly changed experiment [R07, R10] |
| Chaotic sensitivity | Small approximation errors grow; low one-step loss can coexist with useless long rollouts | Score open-loop horizons and error growth; distinguish individual trajectory prediction from invariant statistics |
| Noise interpreted as deterministic chaos | Random transitions cannot generally be forecast pathwise from the visible state | Define noise law; use conditional-expectation/stochastic Koopman interpretation and distributional metrics where appropriate [R04] |
| Feature collapse, poor conditioning, or rank deficiency | Low consistency residual can be trivial; spectra can be numerical artifacts | Inspect feature variance, singular values, retained rank, regularization sensitivity, decoder scale, and held-out residuals [R03–R04] |
| Unstable or nonnormal K | Eigenvalues alone can miss large transient growth; rollout can leave the learned manifold | Examine powers of K, singular-value amplification, multistep errors, and invalid decoded states |
| Sampling aliasing or incorrect time units | Modes/frequencies can be misidentified; fitting the numerical integrator may hide physical errors | Record sample interval in reference and neural units; refine time step and compare spectra/forecasts |
| Unvisited basins or too few transitions | Model cannot learn unseen regimes from one attractor or ensemble points | Split complete trajectories, sample initial states/phase, and report coverage and failures |
| Teacher forcing or delay leakage at evaluation | Future truth makes an apparently good autonomous predictor invalid | Forecast accepts history and horizon only; no future q resets or residual forcing from truth |
| QT saturation/endpoint or gradient errors | Training failure may reflect implementation defects, not Koopman theory | Independent value/gradient checks; stable limits; disclose corrected source behavior |
| Misreading neural K as physical Duffing K | It may model an internal emulator's artifacts | Validate both trajectories and a physical-state relationship; otherwise restrict interpretation to learned neural dynamics |
| No benefit beyond simpler methods | Architectural complexity does not establish usefulness | Compare state DMD, fixed EDMD/delays, a standard deep Koopman model, and conventional activation at matched observation/budget |
| Novelty overlap | Recurrence, leak, prediction, learned lifts, and Duffing already have precedents | Narrow claim to the tested combination and evidence; extend targeted prior-art search before publication |

A failed finite dictionary is evidence against that representation at that horizon, not evidence that the mathematical Koopman operator does not exist. Conversely, an existing Koopman operator does not promise a useful low-dimensional computable predictor.

## 9. Recommendation and next decision gate

**MODIFY, then proceed.** Keep the manifesto's Koopman component as an empirical approximation with explicit phase, transparent baselines, and a bounded prediction target. Remove any rationale that assumes the original QT-DNN already supplies a continuously evolving recurrent state. Do not claim a first QT recurrent/leaky network, a first Duffing Koopman model, quantum speedup, biological fidelity, or exact global linearization.

The source and mathematics audit is sufficient to define a sensible experiment; it is not sufficient to assert performance. The best first test is deliberately small:

1. **Freeze the target dynamics.** Choose the proposed 66-state recurrent cell for the main Duffing study. Keep source QT-DNN reproduction separate; identify the sigmoid/sub-barrier modification explicitly. Do not combine classifier realizations with recurrent trajectories.
2. **Verify foundations before fitting K.** Test QT endpoints/chain-rule gradients, source-sign constraints, adaptation dynamics, exact phase advance, neural integration refinement, and independent Duffing reference data. Use the known Schrödinger propagator only as an optional mathematical sanity check, not the main nonlinear benchmark.
3. **Fit transparent baselines first.** Use state DMD, the 99-feature dictionary, and the 16-feature aggregate comparator on frozen neural trajectories with training-only preprocessing. Split by whole trajectory and test open-loop forecasts. These establish whether observables carry useful state information before joint optimization can reshape the cell.
4. **Then test the learned 14+2 lift.** Compare independent neural and Koopman rollouts, preserve the exact phase block, verify loss gradients reach the cell, and compare with a standard history-to-latent deep Koopman baseline. The manifesto proposes horizons 32/64/128/256 samples and one-period NRMSE as primary; freeze choices on validation before touching test data. [A02]
5. **Make the retention decision from evidence.** Proceed if held-out multistep prediction or accuracy-versus-cost improves reproducibly without collapsed features or numerical artifacts. Modify to better state/observables or a documented local model if closure is the bottleneck. Abandon the Koopman training component if it adds no forecast, interpretation, or cost benefit over matched alternatives after the agreed validation budget. Report that negative result.

No new numerical success threshold is asserted as already agreed. The manifesto's proposed useful-horizon threshold (NRMSE 0.2) and comparison/seed plan require a frozen protocol and feasible budget. Chaotic forecasts should have finite, reported useful horizons.

## Appendix: search and verification

**Search scope:** targeted primary-source audit on 14 October 2026, starting from supplied references; author repositories, arXiv full texts, publisher pages/version notes, and Crossref metadata. Queries included Maksymov QT-DNN/source code, QT oscillators/source code, EDMD, finite Koopman invariant subspaces/multiple fixed points, learned dictionaries/Duffing, DMD theory, HAVOK, and Koopman computational neuroscience. Followed the QT papers' data-availability links and compared source loops with paper claims. This is not a systematic all-literature novelty search or an exhaustive audit of every author repository.

**Verification actually performed:** source-file reading at pinned commits; equation/unit comparison; AST-isolated activation/derivative checks described in §2.1; noiseless rotation DMD check; coherence/state-closure counterexample; project-file hashes; citation/RIS consistency checks. No complete QT training, waveform reproduction, Duffing data generation, learned-lift training, or performance experiment was run. The small checks resolve specific mathematical questions, not the empirical project outcome.

**Reproducibility details for the small checks:** use float64 NumPy; R11 functions `T`, `diffT`, `Softmax` only; source physical constants; `V_b=30`, `ell=1`, energies `[3,15,27,30,33,60]`; central differences `h=1e-4`; rotation matrix at angle 0.17 with 100 samples from `(1,0)`; two-state unitary `cos(0.2)I-i sin(0.2)H`. These calculations are specified completely enough to rerun without executing downloaded training programs.

**Deliverable coverage:** §§1–4 establish existing architecture, equations, demonstrations, gaps, code and contribution limits; §5 defines extractable state; §6 explains DMD/EDMD/Koopman and proposes observables; §7 supplies ten core papers and all supporting sources; §8 challenges the approach; §9 gives the recommendation and reasoning. All cited sources are represented in the companion RIS. Empirical implementation and shared-library import are not represented as completed research results.
