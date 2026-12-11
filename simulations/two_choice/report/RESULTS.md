# Two-choice model: results

Phase 0, Team Owen + Pranav. Simulator and plots: Owen. Independent rerun and plot explanations: Pranav (not done yet).

**Evidence status.** Everything here is **our simulation result** at the stated settings, not a published finding and not a claim about the brain. The simulator, the runs and this write-up were produced with AI assistance. Per the team rules, a person must rerun the code and check each statement against the plots before any of it counts.

## Short version

At the starter settings, with no setting changed, the model does all four things on the "when you are finished" list.

| Check | Result | Evidence |
| --- | --- | --- |
| Usually one choice wins at a time | Yes. A clear winner 98.3% of the time; both choices above 0.5 at 0 of 40,010 saved moments | Plots 1 and 2 |
| Bias makes the matching choice win more | Yes. Bias +0.10: Choice 1 wins 60.0% of the time, Choice 2 38.4%. Bias −0.10: 39.5% and 58.9%. The favoured choice won more in 10 of 10 seeds at every non-zero bias | Plot 4 |
| Removing competition, tiredness or randomness changes the behaviour in an understandable way | Yes. No competition: no clear winner 74.8% of the time. No tiredness: no switches at all. No randomness: clock-like switching | Plot 5 |
| With randomness on, the time between switches is not perfectly regular | Yes. Dwell times ranged from 1.45 to 4.90 (CV 0.19). Without randomness, 46 of 47 dwells were 4.05 or 4.10 (CV 0.01) | Plot 3 |

Three things the team should know before building on this (details under "Things to be careful about"):

1. The switching is irregular, but **less irregular than human data**: CV 0.19 against a reported 0.4 to 0.6.
2. At these settings **tiredness causes the switching**. Randomness only changes when each switch happens.
3. Time units are not defined, so mean dwell times cannot yet be compared with seconds.

## How these numbers were made

- Code: `model.py`, `measure.py`, `run_all.py` in the folder above. The code version is on the first line of [tables.md](tables.md) and in every row of `runs.csv`.
- Settings: the starter settings, except where a row or plot names a change. Every run's settings and seed are in `runs.csv`.
- Seeds: 1 to 10 for multi-seed results. Time plots show seed 7.
- All numbers below come from [tables.md](tables.md). Fractions of time are averages over the ten seeds. Dwell times are pooled over the ten seeds (643 dwells).
- Time is in model time units. Dwell times are measured to the nearest 0.05.

## Build order

![Build order: competition only, then tiredness, then randomness](figures/build_order.png)

| Step | What was on | What happened |
| --- | --- | --- |
| 1 | Competition only | Choice 1, which starts slightly ahead, switched Choice 2 off and stayed on for the whole run. 0 switches |
| 2 | + tiredness | Regular switching. 48 switches. After the first two dwells every dwell was 4.05 or 4.10, which is the 0.05 measuring step. CV 0.01 |
| 3 | + randomness | Irregular switching. About 65 switches per run. Mean dwell 2.99, SD 0.56, CV 0.19 |

## Plot 1: which choice wins over time

![Plot 1: activity, tiredness and winner over time](figures/plot1_who_wins.png)

Full model, seed 7. One choice is on while the other is near zero. The winner's tiredness climbs, its activity sags, and then the other choice takes over. The band at the bottom shows dwells of unequal length.

## Plot 2: the two choices are not high at the same time

![Plot 2: Choice 1 activity against Choice 2 activity](figures/plot2_rarely_both_high.png)

Ten seeds, 40,010 saved moments. Both activities were above 0.5 at none of them. Only Choice 1 was above 0.5 for 42.5% of the time and only Choice 2 for 42.2%.

Both were *below* 0.5 for 15.3% of the time. Most of that is not a tie: there was no clear winner only 1.7% of the time. It is the winner fading below 0.5 near the end of its dwell while the other is still near zero.

## Plot 3: how long each winner stays active

![Plot 3: histograms of dwell times](figures/plot3_dwell_times.png)

| | Dwells | Mean | SD | CV | Shortest | Longest |
| --- | --- | --- | --- | --- | --- | --- |
| With randomness, Choice 1 | 320 | 2.98 | 0.56 | 0.19 | | |
| With randomness, Choice 2 | 323 | 3.01 | 0.56 | 0.19 | | |
| With randomness, both | 643 | 2.99 | 0.56 | 0.19 | 1.45 | 4.90 |
| Without randomness, both | 47 | 4.08 | 0.04 | 0.01 | 4.05 | 4.30 |

Per seed, the CV ranged from 0.15 to 0.23 (62 to 68 dwells each).

Randomness did not just scatter the dwell times around the regular value. It made them shorter: 97% of dwells with randomness were shorter than the 4.05 of the regular case.

## Plot 4: bias makes the favoured choice win more

![Plot 4: share of time each choice wins against bias](figures/plot4_bias.png)

| Bias | Choice 1 wins | Choice 2 wins | No clear winner | Mean dwell, Choice 1 | Mean dwell, Choice 2 |
| --- | --- | --- | --- | --- | --- |
| −0.10 | 39.5% | 58.9% | 1.7% | 2.47 | 3.73 |
| −0.05 | 44.5% | 53.7% | 1.7% | 2.72 | 3.32 |
| 0 | 49.2% | 49.1% | 1.7% | 2.98 | 3.01 |
| +0.05 | 54.3% | 44.0% | 1.7% | 3.29 | 2.70 |
| +0.10 | 60.0% | 38.4% | 1.6% | 3.76 | 2.46 |

The spread across seeds was about 1 percentage point. The favoured choice's dwells got longer and the other choice's dwells got shorter. The number of switches per run barely changed (62.5 to 65.3).

## Plot 5: the time plot with one ingredient removed

![Plot 5: no competition, no tiredness, no randomness, full model](figures/plot5_ingredients_removed.png)

| Version | Choice 1 wins | Choice 2 wins | No clear winner | Both above 0.5 | Switches per run | What it shows |
| --- | --- | --- | --- | --- | --- | --- |
| No competition (`inhibition = 0`) | 12.6% | 12.6% | 74.8% | 18.9% | 231.6 | Both choices hover near 0.5 and wobble separately. Nothing makes one win |
| No tiredness (`tiredness = 0`) | 100% | 0% | 0% | 0% | 0 | Whoever starts ahead wins forever, in 10 of 10 seeds |
| No randomness (`noise_size = 0`) | 49.9% | 49.0% | 1.1% | 0% | 48 | Switching like a clock |
| Full model | 49.2% | 49.1% | 1.7% | 0% | 65.3 | One winner at a time, irregular switching |

So competition is what makes one choice win, tiredness is what makes the winner lose, and randomness is what makes the timing irregular.

## One setting at a time

All 18 values in the recipe's ranges still gave irregular switching with one winner at a time. Summary in [CHANGE_LOG.md](CHANGE_LOG.md); full table in section 5 of [tables.md](tables.md).

## Time-step check

Halving the time step (`dt = 0.0025`) gave the same statistics. Without randomness: 48 switches and mean dwell 4.08 at both step sizes. With randomness: mean 2.99, CV 0.19 at both; SD 0.56 and 0.57. So the results do not depend on the step size. Table in section 6 of [tables.md](tables.md).

## Things to be careful about

**1. Irregular, but less irregular than people.**
The CV of dwell times was 0.19. Shpiro et al. (2009) report that for human bistable perception the CV "varies between 0.4 and 0.6" (author manuscript p. 3). Inside the recipe's ranges only `noise_size = 0.20` reached 0.40. The "finished" list asks only for "not perfectly regular", which the model meets. Matching human variability is a separate, harder target that this project was not asked to hit.

**2. Tiredness drives the switching here; randomness does not.**
With randomness off the model still switched. With tiredness off it never switched, even with randomness on. Shpiro et al. call this kind of model an "oscillator", where "noise is inessential" (p. 2), and they argue that models matching human statistics "operate at the boundary between the oscillator and attractor regimes" (p. 3). *Our inference:* the starter settings sit on the oscillator side of that boundary. This would matter to the team if a later stage needs switching that depends on randomness.

**3. Randomness shortened the dwells.**
Mean dwell fell from 4.08 to 2.99. Shpiro et al. report the same direction in their models: "Noise in the models, however, leads to a decrease in the mean dominance duration" (p. 9). They also say CVs are "relatively low" in the oscillator regime, where the system "behaves as a noisy relaxation oscillator" (p. 9), which fits point 1. *Our guess, not tested:* a random push can end a dwell early once the winner has faded, but rarely extends one.

**4. "On" does not mean "fully on".**
The winner's activity sags to around 0.5 before it loses (Plot 1, Plot 2). The winner rule still calls it the winner because the other choice is near zero.

**5. In the no-tiredness run, Choice 1 wins only because it starts ahead.**
`v1` starts at 0.10 and `v2` at −0.10. Swapping the starting values was not tested.

**6. The bias test moves both inputs at once.**
`input1` goes up and `input2` goes down together. So this test cannot tell us whether a choice's own input or the other choice's input controls its dwell time. That question is the subject of Levelt's propositions (reading P07) and is open here.

**7. Time units are undefined.**
The recipe gives no seconds-per-unit. Mean dwell (about 3 units) cannot be compared with human dwell times (1 to 10 s in Shpiro et al., p. 2) until the team picks a conversion. CV has no units, so point 1 stands either way.

**8. Each run has only about 65 dwells.**
Per-seed CVs vary from 0.15 to 0.23. The pooled figure (643 dwells) is steadier. Shpiro et al. use at least 250 switches per setting (p. 5).

**9. Not measured.**
Whether one dwell's length predicts the next (serial correlation) and the shape of the dwell-time histogram were not tested. The recipe did not ask for them.

## Not done

- No person has rerun this yet.
- Pranav's papers (P06, P07) were not read for this write-up.
- The plain-English shared note is a draft: [READING_NOTES.md](READING_NOTES.md).
- No QT activation, no Duffing data, no extra biology. By design.
