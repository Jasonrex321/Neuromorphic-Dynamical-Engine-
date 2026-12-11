# Minimal biological dynamics — Phase 0

**Status: draft recommendation; abstract-level literature review and exploratory simulations complete; full-text verification and calibration pending.** Tracks [issue #2](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/issues/2).

The question: what is the smallest biologically motivated dynamical extension that plausibly produces competing perceptual states and switching?

The short answer: two populations with leak, mutual inhibition, slow adaptation, and colored noise. They should operate in a noise–adaptation balanced regime on the high-input ("escape") side of the competition model's operating range.

### Evidence labels

| Label | Meaning |
| --- | --- |
| **[pub]** | Published finding, checked against the abstract or bibliographic record |
| **[mem]** | Published claim recalled but not yet verified; check before relying on it |
| **[sim]** | Our exploratory simulation (see [Simulation record](#simulation-record)) |
| **[inf]** | Our inference |

Literature checks so far are abstract-level only. Full-text review remains open; see [Open items](#open-items).

## 1. Minimal proposed dynamical model

Two populations, one per interpretation of the ambiguous stimulus (for example, Necker cube "viewed from above" / "viewed from below"):

```text
tau   dV_i/dt = -V_i + I_i(t) - w_inh * y_j - g * a_i + n_i(t)        i ≠ j,  i, j ∈ {1, 2}
tau_a da_i/dt = -a_i + y_i
tau_n dn_i    = -n_i dt + sigma * sqrt(2 * tau_n) dW_i                 Ornstein–Uhlenbeck; stationary s.d. = sigma
y_i           = f(V_i)

Control gain:    f(x) = 1 / (1 + exp(-(x - theta) / k))
QT comparison:   f = source-verified QT transmission function (pending issue #1)
Stimulus:        I_1 = I_0 + Delta,   I_2 = I_0 - Delta                  push–pull bias
Readout:         percept becomes i when y_i - y_j > 0.5; otherwise the previous label is kept (hysteresis)
```

Changes from the provisional outline:

| Outline term | Draft decision | Reason |
| --- | --- | --- |
| `V_rest,i` | Absorbed into `I_i` | Only the sum enters the dynamics |
| General `W_ij` | Cross-inhibition `w_inh` only; no self-term | Winner-take-all and realistic switching occur without self-excitation (§3) |
| `eta_i(t)` placeholder | OU process with correlation time `tau_n` | Noise law changes the statistics materially (§3) |
| Stimulus unspecified | Push–pull `I_0 ± Delta` | Needed for Levelt III–type behavior without extra normalization (§6) |
| Readout unspecified | Hysteresis threshold on `y_1 − y_2` | Avoids counting noise flicker in mixed states as switches |

## 2. Variable glossary

| Symbol | Meaning | Draft reference value (normalized units) |
| --- | --- | --- |
| `V_i` | Membrane-like population state (dimensionless) | — |
| `y_i` | Population output / firing rate, in [0, 1] | — |
| `a_i` | Slow adaptation variable; proxy for spike-frequency adaptation or synaptic depression | — |
| `n_i` | Colored noise input | — |
| `tau` | Population (membrane) time constant | 10 ms |
| `tau_a` | Adaptation time constant; sets the dwell-time scale | 1 s (calibrate in 1–3 s) |
| `tau_n` | Noise correlation time | 100 ms |
| `w_inh` | Cross-inhibition strength | 1.0 |
| `g` | Adaptation strength | 0.5 |
| `sigma` | Noise standard deviation | 0.12–0.15 |
| `I_0` | Common drive (stimulus strength or salience) | 1.2 (escape regime) |
| `Delta` | Bias toward interpretation 1 (depth cue, shading, attention) | 0 for an unbiased stimulus |
| `theta`, `k` | Logistic threshold and slope | 0.2, 0.05 |
| `f` | Gain: logistic (control) or verified QT transmission | — |

**Closed state.** The model's Markov state is `(V, a, n)`, not `(V, a)`. The OU noise variable carries memory. This bears on the candidate `X(t)` in [QT_KOOPMAN_PHASE0.md](QT_KOOPMAN_PHASE0.md): either include `n`, or treat it as an unobserved forcing input.

## 3. Mechanism classification

| Mechanism | Classification | Justification |
| --- | --- | --- |
| Leak / membrane decay | **Essential** | Biological: passive membrane decay; standard in population rate models [pub P17]. Computational: [sim] with leak removed, `V` runs away and locks (0 switches in 800 s). A 5× weaker leak changes mean dominance from 0.79 s to 2.57 s, so it sets the timescale and keeps the state bounded. |
| Mutual (cross) inhibition | **Essential** | Biological: competing populations inhibit each other; Klink et al. 2008 argue bistability in a non-binocular stimulus (structure-from-motion) reflects cross-inhibition [pub]. Wilson 2007 lists competitive inhibition as a minimal condition [pub]. Computational: [sim] with `w_inh = 0`, both populations stay co-active (73% of time mixed), so there are no exclusive percepts. At `w_inh = 0.3`, dominance is flickery (mean 0.25 s). |
| Adaptation (slow negative feedback) | **Essential** at moderate strength | Biological: self-adaptation of the dominant population is a minimal condition in Wilson 2007 [pub]. Cumulative perceptual history predicts shorter future dominance (Pastukhov & Braun 2011), though it explains only ~10% of reversal-timing variance [pub]. Computational: [sim] with noise alone (`g = 0`), dwell times are exponential-like (CV 0.8–1.0). The mean is hypersensitive to noise: 58 s → 9 s as `sigma` goes 0.12 → 0.15. |
| Noise | **Essential** | Biological: finite-population and synaptic fluctuations; noise-induced alternations in Moreno-Bote et al. 2007 [pub]. Computational: [sim] with adaptation alone (`sigma = 0`), switching is perfectly periodic (CV = 0.00) or absent, unlike right-skewed experimental distributions. Shpiro et al. 2009 find that matching both mean and CV requires a **noise–adaptation balance** near the regime boundary [pub]. |
| Noise law (white vs colored; `tau_n`) | **Essential to specify** | [sim] At equal s.d., near-white noise (`tau_n` = 10 ms) lowers CV from 0.45 to 0.31. Slow noise (`tau_n` = 0.5 s) raises mean dominance from 0.79 s to 1.39 s. Results are not comparable unless the noise process is stated. |
| Attractor framing | **Useful** (interpretation) | Oscillator and attractor behavior are two regimes of one competition model with noise and adaptation [pub Shpiro 2009]. This supplies the vocabulary for regime maps and for interpreting Koopman/DMD modes. |
| Input normalization or push–pull input | **Useful** | Alternation rate is maximal at, and symmetric around, equidominance; Moreno-Bote et al. 2010 reproduce this with cross-inhibition plus input normalization [pub]. [sim] With one-sided input changes, the rate maximum is not at equidominance; with push–pull input, the rate falls as bias grows. |
| Recurrent self-excitation | **Optional** | [sim] Winner-take-all and gamma-like switching occur without it. At the same input, `w_self = 0.3` mainly lengthens dominance (0.79 s → 2.10 s), acting as another operating-point knob. Wilson 2007 adds recurrent excitation and facilitation for rivalry memory [pub]; neither is needed for basic switching. |
| Separate excitatory and inhibitory populations | **Optional** | [inf] In a two-unit model, inhibition can be lumped into `w_inh`. An explicit inhibitory population matters for studying inhibitory adaptation (Theodoni et al. 2011, P11). |
| Spatial kernel / neural field | **Unnecessary** for Phase 1 | [inf] Needed for traveling dominance waves (Amari-type fields, P18), not for a two-percept readout. |
| Two-stage rivalry hierarchy | **Unnecessary** | Wilson 2003 feeds a monocular competition stage into a binocular stage [pub]. That structure is specific to binocular rivalry and has no Necker-cube analogue [inf]. |
| Higher-order / hypergraph interactions | **Unnecessary** (deferred) | Team decision of 2026-10-04 ([ROADMAP.md](ROADMAP.md)). |

## 4. Strong references

Catalog IDs refer to [phase0_papers.csv](docs/literature/phase0_papers.csv). **New** = in the shared Zotero collection only. The repository catalog is a frozen Phase 0 seed list (see the [reading guide](docs/literature/PHASE0_READING_GUIDE.md)).

| # | Reference | ID | Use in this document |
| --- | --- | --- | --- |
| 1 | Wilson & Cowan (1972). Excitatory and inhibitory interactions in localized populations of model neurons. *Biophys J*. [doi:10.1016/S0006-3495(72)86068-5](https://doi.org/10.1016/S0006-3495(72)86068-5) | P17 | Leaky rate-model foundation |
| 2 | Laing & Chow (2002). A spiking neuron model for binocular rivalry. *J Comput Neurosci* 12:39–53. [doi:10.1023/A:1014942129705](https://doi.org/10.1023/A:1014942129705) | P04 | Spiking-to-rate reduction; duration distribution; no successive-duration correlation; input-strength effects |
| 3 | Wilson (2007). Minimal physiological conditions for binocular rivalry and rivalry memory. *Vision Res* 47:2741–2750. [doi:10.1016/j.visres.2007.07.007](https://doi.org/10.1016/j.visres.2007.07.007) | New | Competitive inhibition plus self-adaptation as minimal conditions; Levelt II and IV |
| 4 | Shpiro, Curtu, Rinzel & Rubin (2007). Dynamical characteristics common to neuronal competition models. *J Neurophysiol* 97:462–473. [doi:10.1152/jn.00604.2006](https://doi.org/10.1152/jn.00604.2006) | New | Non-monotonic duration vs input; Levelt IV only at higher input |
| 5 | Curtu, Shpiro, Rubin & Rinzel (2008). Mechanisms for frequency control in neuronal competition models. *SIAM J Appl Dyn Syst* 7(2):609–649. [doi:10.1137/070705842](https://doi.org/10.1137/070705842) | New | Release (increasing branch) vs escape (decreasing branch) |
| 6 | Moreno-Bote, Rinzel & Rubin (2007). Noise-induced alternations in an attractor network model of perceptual bistability. *J Neurophysiol* 98:1125–1139. [doi:10.1152/jn.00116.2007](https://doi.org/10.1152/jn.00116.2007) | P06 | Noise-driven attractor mechanism |
| 7 | Shpiro, Moreno-Bote, Rubin & Rinzel (2009). Balance between noise and adaptation in competition models of perceptual bistability. *J Comput Neurosci* 27:37–54. [doi:10.1007/s10827-008-0125-3](https://doi.org/10.1007/s10827-008-0125-3) | P05 | Recommended operating regime |
| 8 | Seely & Chow (2011). Role of mutual inhibition in binocular rivalry. *J Neurophysiol* 106:2136–2150. [doi:10.1152/jn.00228.2011](https://doi.org/10.1152/jn.00228.2011) | P10 | Constraints on inhibition; conclusions pending full text |
| 9 | Brascamp, Klink & Levelt (2015). The 'laws' of binocular rivalry: 50 years of Levelt's propositions. *Vision Res* 109:20–37. [doi:10.1016/j.visres.2015.02.019](https://doi.org/10.1016/j.visres.2015.02.019) | P07 | Modified propositions; their applicability to other bistable phenomena |
| 10 | Klink, van Ee & van Wezel (2008). General validity of Levelt's propositions reveals common computational mechanisms for visual rivalry. *PLoS ONE* 3(10):e3473. [doi:10.1371/journal.pone.0003473](https://doi.org/10.1371/journal.pone.0003473) | New | Transfer from binocular rivalry to non-binocular bistable stimuli |
| 11 | Moreno-Bote, Shpiro, Rinzel & Rubin (2010). Alternation rate in perceptual bistability is maximal at and symmetric around equi-dominance. *J Vis* 10(11):1. [doi:10.1167/10.11.1](https://doi.org/10.1167/10.11.1) | New | Levelt III benchmark; input normalization |
| 12 | Pastukhov & Braun (2011). Cumulative history quantifies the role of neural adaptation in multistable perception. *J Vis* 11(10):12. [doi:10.1167/11.10.12](https://doi.org/10.1167/11.10.12) | New | Behavioral evidence for adaptation; serial dependence |
| 13 | Huguet, Rinzel & Hupé (2014). Noise and adaptation in multistable perception: noise drives when to switch, adaptation determines percept choice. *J Vis* 14(3):19. [doi:10.1167/14.3.19](https://doi.org/10.1167/14.3.19) | New | Separate roles of noise and adaptation; extension beyond two states |
| 14 | Kornmeier & Bach (2012). Ambiguous figures — what happens in the brain when perception changes but not the stimulus. *Front Hum Neurosci* 6. [doi:10.3389/fnhum.2012.00051](https://doi.org/10.3389/fnhum.2012.00051) | New | Necker-cube timing: ~50 ms disambiguation; decision ≥340 ms before manual report |
| 15 | Araki, Tsuruoka & Urakawa (2019). A neural network model for exogenous perceptual alternations of the Necker cube. *Cogn Neurodyn*. [doi:10.1007/s11571-019-09565-6](https://doi.org/10.1007/s11571-019-09565-6) | P55 | Necker-specific comparator (not yet reviewed) |

## 5. Existing bistable-perception models

| Model | Switching mechanism | Reported fit | Relation to our model |
| --- | --- | --- | --- |
| Laing & Chow 2002 (P04) | Spiking network reduced to a rate model; slow negative feedback plus noise | Duration distribution, no serial correlation, input-strength effects | Closest reduction path |
| Wilson 2007 | Inhibition + self-adaptation (+ recurrent excitation, facilitation) | Levelt II and IV; rivalry memory | Same core; we omit self-excitation and facilitation |
| Moreno-Bote et al. 2007 (P06) | Bistable attractor; alternations are noise-induced and absent without noise | Levelt propositions (per a 2008 seminar abstract by the first author) | Our small-`g` limit |
| Shpiro et al. 2009 (P05) | Continuum from noise-driven to adaptation-driven | Mean, CV, and serial correlation of dominance | Recommended regime |
| Huguet et al. 2014 | Inhibition + adaptation + noise, three populations | Tristable plaid transition probabilities | Route to more than two percepts |
| Gigante et al. 2009 (P08) | Stochastic integration at two levels | Perceptual-history effects | Alternative mechanism; comparator only |
| Leptourgos et al. 2020 (P14) | Circular inference | Bistable switching as inference | Alternative mechanism; comparator only |
| Araki et al. 2019 (P55) | Adaptation + competition + external perturbation | Exogenous Necker alternations | Necker-specific comparator |

Most quantitative modeling targets binocular rivalry. Two sources support transfer to Necker-type stimuli: Klink et al. 2008 (structure-from-motion) and Brascamp et al. 2015, who state that the modified propositions apply to a broad range of bistable phenomena. Direct Necker-cube validation remains our responsibility.

## 6. Expected qualitative behavior

Every claim in this section is [sim] unless labeled otherwise. Units are normalized; one seed per condition.

### Regime map (symmetric input `I = 0.6`)

The deterministic oscillation onset is at `g ≈ 0.60`.

| Adaptation `g` | `sigma = 0` | `sigma = 0.12` | `sigma = 0.15` |
| --- | --- | --- | --- |
| 0 (noise only) | No switching | Mean 58 s, CV 0.97 | Mean 9.4 s, CV 0.80 |
| 0.2 | No switching | Mean 2.6 s, CV 0.58, gamma shape 3.0 | Mean 1.65 s, CV 0.60, gamma shape 2.8 |
| 0.5 (sub-threshold) | No switching | Mean 0.77 s, CV 0.45, gamma shape 4.9 | Mean 0.63 s, CV 0.53, gamma shape 3.5 |
| 0.8 (oscillatory) | Mean 1.10 s, **CV 0.00** | Mean 0.42 s, CV 0.48 | Mean 0.39 s, CV 0.53 |

Right-skewed, gamma-like distributions (shape ≈ 3–5, CV ≈ 0.45–0.6) appear only when noise and adaptation are both present. This agrees with Shpiro et al. 2009 [pub]. Experimental distributions are commonly fitted by gamma functions; one source reports a shape of roughly 3–4 (Cao et al. 2016, cited second-hand) [pub].

### Dominance vs common input (Levelt IV)

Mean dominance traces an inverted U over common input `I`, with its peak near `I ≈ 0.9–1.1` (0.9–1.0 with noise, 1.1 without).

| Branch | Input range | Behavior |
| --- | --- | --- |
| Release | Low input | Durations increase with input, which **violates** Levelt IV |
| Escape | High input | Durations decrease with input, which **satisfies** Levelt IV |
| Co-activation | Very high input | Both populations active; mixed fraction 0.48 at `I = 1.6` (noisy run) |

This reproduces Shpiro et al. 2007 and Curtu et al. 2008 [pub]. **Use an escape-regime operating point (`I_0 ≈ 1.2`).**

### One-sided input change (Levelt II)

The regime determines which percept's durations change:

| Regime | Effect of raising `I_1` alone (`I_2` fixed) |
| --- | --- |
| Release (`I = 0.6`) | The manipulated percept's own durations change: T1 0.76 → 1.18 s as `I_1` goes 0.60 → 0.70; T2 flat (~0.75–0.80 s) |
| Escape (`I = 1.2`) | The other percept's durations change: T2 1.72 → 0.80 s as `I_1` goes 1.10 → 1.30; T1 flat (~1.14 s). Matches classic Levelt II, in which raising one stimulus mainly shortens the other percept's dominance [mem] |

Neither regime alone produces "the stronger percept's durations change most", which is our reading of Brascamp et al.'s modified Proposition II [mem]. Whether to require it is an open calibration decision.

### Predominance (Levelt I)

Predominance rises with a population's own input in both regimes.

### Alternation rate vs bias (Levelt III)

With push–pull bias, alternation rate falls as |`Delta`| grows: 0.88 → 0.78 /s in the escape regime and 1.31 → 1.19 /s in the release regime. With one-sided changes, the rate maximum is not at equidominance. This is consistent with Moreno-Bote et al. 2010 [pub].

### Serial correlation

Lag-1 correlation of successive dominance durations is +0.2 to +0.3 at equidominance. The literature is mixed:
- Weak positive serial dependence: Pastukhov & Braun 2011 [pub]; van Ee 2009 [mem].
- No correlation: Laing & Chow 2002 [pub].

Our value may be too high; compare against Necker-cube data.

### Timescale

With `tau_a = 1 s`, model means are about 1 s. Necker-cube dwell times are typically several seconds [mem], so increase `tau_a` and re-tune `g` and `sigma` during calibration.

## 7. Parameters to specify

| Group | Parameters | Calibration target |
| --- | --- | --- |
| Time constants | `tau`, `tau_a`, `tau_n` | Mean dominance; transition duration |
| Coupling | `w_inh` (`w_self` if retained) | Exclusive dominance; mixed-state fraction |
| Adaptation | `g` | CV / gamma shape; serial correlation |
| Noise | `sigma`, `tau_n`, noise law, independent vs shared across populations | CV; sensitivity to input |
| Gain | `theta`, `k` (logistic), or QT barrier height, width, and input-to-energy map | Winner-take-all condition; Levelt IV branch |
| Stimulus | `I_0`, `Delta`, mapping from Necker cues to `Delta` | Levelt I–IV signs |
| Readout | Switch threshold (0.5), mixed-state rule, response latency | Comparison with button-press reports |
| Numerics | Integrator, `dt`, trial length, burn-in, seeds, initial conditions | Convergence under `dt` halving; seed variance |

## 8. Major modeling assumptions

1. Each interpretation is one homogeneous population. This is a mean-field abstraction, not a neuron-level claim.
2. The stimulus enters as two scalar drives with push–pull bias. The mapping from Necker-cube cues to `Delta` is not validated.
3. Binocular-rivalry mechanisms transfer to the Necker cube. Support is indirect (Klink 2008; Brascamp 2015).
4. `(V, a, n)` is a closed Markov state. Adaptation is a single exponential process.
5. The hysteresis readout stands in for a perceptual report. Motor and decision latency (≥340 ms; Kornmeier & Bach 2012) is not modeled.
6. Matching switching statistics does not identify the biological mechanism. Several mechanisms in §5 fit similar statistics.
7. Simulation results are exploratory: single seeds, no confidence intervals, not fitted to data.

## 9. First implementation recommendation

**Implement first:** the §1 model with logistic gain and the §2 reference values:
- leak, cross-inhibition, adaptation, OU noise;
- no self-excitation;
- push–pull input;
- escape-regime operating point (`I_0 ≈ 1.2`, `g ≈ 0.5`, `sigma ≈ 0.12–0.15`).

**First ablations:**

| Comparison | Purpose |
| --- | --- |
| `g = 0` (noise only) vs `sigma = 0` (adaptation only) vs balanced | The canonical alternative mechanisms |
| Release (`I_0 ≈ 0.6`) vs escape (`I_0 ≈ 1.2`) operating point | Levelt II/IV diagnostics |
| Logistic vs QT gain | The project's central comparison, after issue #1 verifies the QT form |

**QT gain caveat** [inf]:
- In the textbook rectangular-barrier form, transmission is **non-monotonic above the barrier** for thick barriers. Resonance dips begin near E/V₀ ≈ 2.1 (λ = 3) and ≈ 1.3 (λ = 6), where λ = a√(2mV₀)/ħ. Below the barrier it rises monotonically.
- The winner-take-all condition (roughly `w_inh · max f′ > 1`) and the release/escape analysis assume a monotonic gain.
- Before the comparison, either restrict the input-to-energy map to the monotonic segment, or treat the non-monotonicity as an explicit experimental variable. Confirm this against the published QT transmission law, not the textbook form.

## Simulation record

The exploratory simulations behind the [sim] statements are **not yet in the repository**. They are standalone scripts (Python 3.11+, NumPy) to be added under a reviewed implementation PR, or attached to issue #2.

| Setting | Value |
| --- | --- |
| Integrator | Euler–Maruyama, `dt` = 1 ms, outputs recorded every 10 ms |
| Run length | 800–1500 s per condition (120 s for the deterministic boundary scan); 5 s burn-in; first and last (censored) phases dropped |
| Seeds | Fixed per experiment (0–4) |
| Statistics | Mean, CV, lag-1 correlation, moment-matched gamma shape (mean² / variance) |

| Experiment | Content |
| --- | --- |
| 1 | Deterministic boundary; `g` × `sigma` regime map |
| 2 | Single-mechanism ablations |
| 3 | Levelt I–IV sweeps |
| 4 | Escape regime; push–pull vs one-sided bias |
| QT shape | Textbook barrier-transmission monotonicity check |

## Open items

| Issue checklist item | Status |
| --- | --- |
| Neural leak / membrane dynamics | Reviewed (abstract-level) and simulated |
| Adaptation | Reviewed and simulated |
| Recurrent excitation | Reviewed and simulated |
| Lateral / mutual inhibition | Reviewed and simulated |
| Attractor models | Reviewed and simulated |
| Noise-driven switching | Reviewed and simulated |
| Bistable perception | Reviewed and simulated |
| Necker cube / ambiguous-stimulus models | Partial: Kornmeier & Bach 2012 and Araki et al. 2019 need full-text review |
| Levelt-type switching behavior | Reviewed and simulated; modified Proposition II unresolved |
| Mechanism classification | Draft complete (§3) |
| Add relevant papers to Zotero | Done: the eight new references in §4, plus Wilson 2003 |

Before review:

- Full-text checks:
  - Brascamp et al. 2015 modified propositions (exact wording);
  - Moreno-Bote 2007 and Shpiro 2009 parameter tables;
  - Seely & Chow 2011 conclusions.
- Collect Necker-cube dwell-time norms: mean, CV, lag-1 correlation.
- Rerun the simulations with multiple seeds and confidence intervals, check convergence under `dt` halving, and calibrate `tau_a` to Necker timescales.
- Decide with the team whether the modified Levelt II is a required target. Feed the agreed model into [PHASE1_SPECIFICATION.md](PHASE1_SPECIFICATION.md).
