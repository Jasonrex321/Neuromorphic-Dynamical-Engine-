# Reading notes: which paper supports which modelling choice

Phase 0, Team Owen + Pranav. **Draft** of the shared note, covering Owen's two papers and the shared paper.

| ID | Paper | Version read | Page numbers used below |
| --- | --- | --- | --- |
| P17 | Wilson & Cowan (1972), [Excitatory and Inhibitory Interactions in Localized Populations of Model Neurons](https://doi.org/10.1016/s0006-3495(72)86068-5), *Biophysical Journal* 12, 1–24 | Journal scan | Journal pages (same as PDF pages) |
| P04 | Laing & Chow (2002), [A Spiking Neuron Model for Binocular Rivalry](https://doi.org/10.1023/a:1014942129705), *J. Comput. Neurosci.* 12, 39–53 | Journal article PDF | Journal pages (PDF page = journal page − 38) |
| P05 | Shpiro, Moreno-Bote, Rubin & Rinzel (2009), [Balance between noise and adaptation in competition models of perceptual bistability](https://doi.org/10.1007/s10827-008-0125-3), *J. Comput. Neurosci.* 27, 37–54 | [NIH author manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC2913428/), 26 pages | Manuscript pages 1–26, **not** journal pages |

**How far to trust these notes.** The three PDFs were read in full by an AI assistant, one reader per paper. A second AI pass re-read the pages marked ✔ below and found the quotes and equations as written here. Citations without ✔ were read once. **No person has checked any of this yet.** The team rule is that AI is not proof: open the PDF at the page given before relying on a line. Pranav's papers (P06, P07) are not covered.

Labels used: **Published** = the paper says it. **Our inference** = we worked it out; the paper does not say it.

## The three questions, in plain English

### What makes the choices compete?

Each choice pushes the other down. In the model this is the term `- inhibition * y2` in the rule for Choice 1 (and the mirror image for Choice 2). The more active one choice is, the harder it holds the other below the level where it would switch on.

- **Published.** Shpiro et al. describe exactly this layout: two populations where "the dominant population exerts a strong inhibitory influence on the competing one, so that the latter is suppressed" (P05 p. 2 ✔). Their Eq. 1 has the inhibition term `−β u2` (P05 p. 3 ✔).
- **Published.** Laing & Chow's reduced model has two populations with "cross-inhibition", the term `−β u2 g2` (P04 p. 45, Eqs. 1–2 ✔).
- **Published.** Wilson & Cowan show that inhibition is subtracted from a population's input before the S-shaped response is applied (P17 p. 10, Eqs. 11–12 ✔). They study one population made of an excitatory and an inhibitory part, not two competing choices.

### What makes the winner tired?

A slow variable (`a1`, `a2`) creeps up while a choice is active and is subtracted from that choice's input. It builds up 80 times more slowly than the choice reacts (`tired_time` 4.0 against `fast_time` 0.05). When it has built up enough, the winner can no longer hold the other choice down.

- **Published.** Shpiro et al. use the same rule: `τa da/dt = −a + u`, subtracted as `−γ a` (P05 p. 3, Eq. 1 ✔). They call it spike-frequency adaptation. Their slow time is 200 times their fast time (P05 p. 4 ✔).
- **Published.** Laing & Chow use two slow processes, adaptation and synaptic depression, and report: "We find that synaptic depression alone is not sufficient to cause switching: we need a slow hyperpolarizing current as well" (P04 p. 48). In their reduced model adaptation is subtracted inside the response function (P04 p. 45, Eqs. 1 and 3 ✔).
- **Not in P17.** Wilson & Cowan have a refractory term, but it multiplies the response (P17 p. 10, Eqs. 11–12 ✔) and lasts only a few milliseconds (P17 p. 3; 3 ms in Fig. 3, p. 10 ✔). It is not our slow tiredness.

### What makes the switching times irregular?

Without randomness, the model switches like a clock. The small smooth random signal (`n1`, `n2`) nudges each choice's input, so each switch comes a little early or late.

- **Published.** Shpiro et al.: in an oscillator-type model without noise, "the dominance duration ... does not fluctuate over time, and the coefficient of variation (CV) is equal to zero" (P05 p. 2 ✔). Their noise is "an exponentially filtered white noise" (P05 p. 4, Eq. 3 ✔).
- **Published, and different from our model.** In Laing & Chow the irregularity does **not** come from added noise. Their spiking network "had no external noise" (P04 p. 42 ✔) and is chaotic. Their reduced two-population model is regular; they note its missing irregularity "could be mimicked by including stochastic forcing terms" (P04 p. 45 ✔). That is what our recipe does.
- **Not in P17.** Wilson & Cowan's model is deterministic (P17 p. 2).

## Evidence table

| Our modelling choice | Supported by | Where | Label |
| --- | --- | --- | --- |
| One number stands for a whole population of neurons | Wilson & Cowan: local redundancy justifies "characterizing spatially localized neural populations by a single variable" | P17 p. 2 | Published |
| `-v` leak with a time constant (`fast_time`) | Wilson & Cowan `τ dE/dt = −E + …`; Shpiro `du/dt = −u + …` | P17 p. 10, Eq. 11 ✔; P05 p. 3, Eq. 1 ✔ | Published |
| S-shaped activity function `1 / (1 + exp(-v / slope))` | Wilson & Cowan logistic curve; "No particular significance is to be attached to the choice of the logistic curve". Shpiro `f(x) = 1/(1 + exp(−(x − θ)/k))` with `θ = 0`, `k = 0.1` | P17 p. 11, Eq. 15 ✔; P05 p. 4 ✔ | Published |
| `slope = 0.12` | Close to Shpiro's `k = 0.1`. The exact value 0.12 is not from any of the three papers | P05 p. 4 ✔ | Our inference |
| Each choice directly inhibits the other; no self-excitation | Shpiro's direct-inhibition model: "We, therefore, do not include recurrent excitation" | P05 p. 3, Eq. 1 ✔; p. 4 ✔ | Published |
| Slow subtractive tiredness `da/dt = (−a + y) / tired_time` | Shpiro Eq. 1; Laing & Chow Eq. 3 | P05 p. 3 ✔; P04 p. 45 ✔ | Published |
| Smooth random signal with `sqrt(2 * dt / noise_time)` | Shpiro Eq. 3: `dn/dt = −n/τn + σ sqrt(2/τn) η(t)`. Stepping this with Euler's method gives the recipe's update with `σ = 1`, so our `noise_size` plays the role of their `σ` | P05 p. 4, Eq. 3 ✔ | Published equation; the stepped form is our inference |
| Random signal enters as extra input | Shpiro: noise term `n` inside the response function, with the input | P05 p. 3, Eq. 1 ✔ | Published |
| Euler steps with `dt` one tenth of the fast time | Shpiro: "forward Euler's method with the integration time step of 0.1" of their time unit; "Further decrease of the integration time step does not change the result" | P05 p. 6 ✔ | Published. Our own halved-step check agrees (see RESULTS) |
| Input `base_input ± bias` | Inputs `I1`, `I2` appear in all three papers. An unequal-input (bias) test is **not** in Shpiro, where `I1 = I2` throughout. Laing & Chow do vary one input | P05 p. 4 ✔; P04 p. 46, Eq. 9 ✔ | Published for inputs; bias test is ours |
| Winner rule with a 0.20 margin and a "no clear winner" state | Not in the papers. Shpiro use plain `u_i > u_j` | P05 p. 5 ✔ | Ours |
| CV = SD / mean with N − 1 | Shpiro Eq. 6 | P05 p. 5 ✔ | Published |

## How our recipe differs from the papers

**From Shpiro et al. (the closest match).**

- *State variable.* Their state is a firing rate with the S-curve inside the rule: `du/dt = −u + f(input)` (P05 p. 3 ✔). Ours is a voltage-like `v` that adds up the input, with the S-curve applied afterwards. The paper does not discuss our form. *Our inference:* the random signal in our model is smoothed once more by `fast_time` before it reaches the S-curve.
- *Settings.* Theirs: inhibition `β = 1`, adaptation strength scanned from 0 to 1, slow/fast time ratio 200, noise/fast time ratio 10 (P05 p. 4 ✔). Ours: inhibition 2.0, tiredness 1.5, ratios 80 and 1.6. Their maps of which settings give which behaviour cannot be read off for our settings.
- *Run length.* They simulate 5000 s per setting, "at least 250 switches" (P05 p. 5 ✔). One of our runs has about 65.

**From Laing & Chow.**

- Their main model is 120 spiking neurons. Only their reduced model (P04 p. 45, Eqs. 1–6 ✔) looks like ours.
- The reduced model uses an on/off step function, not an S-curve, and includes self-excitation `α` and a second slow process (P04 p. 45 ✔).
- *Our inference:* written in their symbols, our settings are `α = 0`, `β = 2.0`, `φa = 1.5`, `I = 0.70`. Their dwell-time formula (P04 p. 46, Eq. 9 ✔) needs `I > β`, which ours does not satisfy, so the formula cannot be used for our model. In their example the suppressed population switches on "when its adaptation has worn off by a sufficient amount" (P04 p. 46 ✔). In ours, the plots suggest the winner fades first. Do not cite Laing & Chow for how bias changes dwell times in our model.

**From Wilson & Cowan.**

- They model one population split into excitatory and inhibitory parts with four couplings (P17 p. 10 ✔). Two-choice competition is not in the paper.
- Their conditions for multiple stable states and for oscillation rely on self-excitation (P17 p. 12, Eq. 17; p. 17, Eq. 20), which we do not have.
- Cite P17 for: population averages, the S-curve, a leak with a time constant, subtractive inhibition, added external input. Not for: competition between choices, slow tiredness, randomness, or any of our numbers.

## Numbers to compare against

| Quantity | Published value | Where | Our model (starter settings) |
| --- | --- | --- | --- |
| CV of dwell times in people | "varies between 0.4 and 0.6" | P05 p. 3 ✔ | 0.19 |
| Mean dwell time in people | 1–10 s (binocular rivalry); 5–10 s (ambiguous depth) | P05 p. 2 ✔ | 2.99 model time units; no seconds conversion agreed |
| Does one dwell predict the next? | "successive durations appear to be statistically independent" | P05 p. 3 ✔ | Not measured |
| Shape of the dwell histogram | "skewed Gaussian, typically fit by gamma or log-normal functions"; "unimodal and skewed, with a long tail at long durations" | P05 p. 2 ✔; P04 p. 42 ✔ | Single peak; skew not tested |
| Effect of more noise | Shorter mean dwell, higher CV | P05 p. 9 ✔ | Same direction (see CHANGE_LOG) |
| Laing & Chow spiking model | Mean about 2.9 s, CV about 0.39, calculated by us from their gamma fit (`λ = 2.3593`, `r = 6.7381`) | P04 p. 42, Fig. 4 caption ✔ | — |

## What these papers warn about

- Shpiro et al. conclude that models matching human statistics "operate at the boundary between the oscillator and attractor regimes" (P05 p. 3 ✔), in a region reported to lie "primarily in the noise-driven attractor regime" (P05 p. 16). Our starter settings behave as an oscillator (see RESULTS).
- Shpiro et al. call their own models "idealized" (P05 p. 13).
- Laing & Chow: "the relationship between 'stimulus strength' and 'current input' is not at all clear" (P04 p. 47). Other ambiguous figures, such as the Necker cube, are only said to behave similarly; that is not tested (P04 p. 50).
- Wilson & Cowan warn of "spurious oscillations often found when a differential dynamical system is treated by finite difference equations" (P17 p. 2). This is why the time-step check was run.
- All three papers are about perception or neural populations. Calling the two populations "choices" is our team's wording.

## Open questions for the team

1. How many seconds is one model time unit?
2. Is "less irregular than people" (CV 0.19 against 0.4–0.6) acceptable for Phase 0, given the finished list only asks for "not perfectly regular"?
3. Does it matter for the next stage that tiredness, not randomness, drives the switching?
4. P07 (Levelt's propositions): what should happen to each choice's dwell time when only one input changes? Our bias test changes both.
