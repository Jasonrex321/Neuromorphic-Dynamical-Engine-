# Extended study: every tunable part searched, then one final test

This study asked whether the gated recurrent unit (GRU) and Direct Physics differ when both have every tunable part searched on development data and both alert rules are held to the same false-alert cap. It also asked whether a combined score of the two helps. See [Terms and measurements](../../TERMS.md) for the scoring rules.

The study searched the GRU's training data, sensor-noise mix, range of oscillator settings, network settings and number of seeds. It searched the number of Direct Physics forecasts and the sensor noise its state estimator assumes. It searched a wider family of alert rules for the GRU, Direct Physics and a combined score. All tuning used development data. The final choices were then frozen in [`protocol.json`](protocol.json). A person read the protocol before the final test ran once on new trajectories.

## Main result

The primary comparison was stated before the test: the GRU minus Direct Physics, each with the alert rule chosen at a cap of four uncredited alerts per 100 drive periods (`gru_cap4` and `physics_cap4`). It used nominal sensor noise and the nine in-range oscillator settings of the earlier tests, with new seeds. There were 2,880 trajectories, 23,040 drive periods and 5,887 eligible switches.

| Method and frozen rule | Timely warnings out of 5,887 | Share | Uncredited alerts per 100 drive periods | Median lead in samples | Settings within five alerts |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRU (`gru_cap4`) | 5,745 | 97.6% | 2.24 | 10 | 9 of 9 |
| Direct Physics, 16 forecasts (`physics_cap4`) | 5,718 | 97.1% | 3.46 | 10 | 8 of 9 |

| GRU minus Direct Physics | Difference | 95 percent interval |
| --- | ---: | --- |
| Timely recall, percentage points | +0.46 | +0.10 to +0.82 |
| Uncredited alerts per 100 drive periods | -1.22 | -1.38 to -1.07 |

The intervals come from 10,000 paired bootstrap draws of trajectories, stratified by setting (seed 20261211). By the frozen criteria, the GRU gave more timely warnings and fewer uncredited alerts. Both intervals exclude zero. The recall difference is small: 27 more timely warnings out of 5,887. The GRU had more timely warnings at seven of the nine settings.

Everything else in this report is exploratory. The protocol lists more than 100 intervals that are not adjusted for multiple comparisons, so some of them will exclude zero by chance. They describe the results and do not support claims.

## How the study was run

1. **Scaled search.** The [scaled search](../scaled-search/README.md) screened 1,584 GRU settings with differential evolution and gave the starting network settings for this study.
2. **Data.** `data.py` built new trajectory pools with every simulation and estimator setting exposed. The training pools had 88 oscillator settings within 0.9 spreads of nominal and 44 settings within 1.4 spreads, with 32 trajectories per setting, at nominal and high sensor noise. The development splits had 12 settings for threshold calibration and 12 for selection, with 48 trajectories each, and six settings one coordinate at 1.3 spreads from nominal (`dev_out`), with 64 trajectories each. The selection split also had a copy with high noise and a 5 percent damping bias (`shift`) and a copy with high noise only (`high`). The settings come from scrambled Sobol sequences ([`pools.json`](pools.json)).
3. **Development stages.** `experiments.py` trained 355 networks in 278 development cells (training data, noise mix, setting range, network settings, seeds) and logged each in [`results.jsonl`](results.jsonl). The 35 cells outside the network screening were then re-ranked with the full alert rule family ([`rerank.json`](rerank.json)). The stages are listed below.
4. **Alert rules.** For each method and each cap of 2, 3, 4 and 5 uncredited alerts per 100 drive periods, `alerts.py` searched the rule family ([`alert_search.json`](alert_search.json)).
5. **Freeze and review.** `experiments.py` wrote `protocol.json` and the driver `run_all.sh` stopped. A person read the protocol. `final_test.py` runs only with `--confirm` set to the SHA-256 of `protocol.json` (`dd143ad4436d289114b5e524f652df98226800b037bb409fad9d4c2fbc6c7343`). It generated the test trajectories and scored every frozen rule once.

The objective on development data was 0.65 times the timely recall on the selection split, plus 0.35 times the recall on its shifted copy. It subtracted 0.045 times the uncredited alerts per 100 drive periods above five (weighted 0.65 and 0.35 over the same two splits) and 0.1 times the Brier score on the selection split. The threshold of each rule was set on the calibration split, at the most timely warnings within the rule's cap. The high-noise copy and `dev_out` were reported but were not part of the objective.

### Alert rule family

A rule has a threshold and five settings. `alpha` smooths the score exponentially (1 means no smoothing). An alert starts when at least `k` of the last `n` scores reach the threshold. It stops when the score falls below the threshold minus `gap`. After an alert stops, `cooldown` samples pass before a new alert can start. With no smoothing, `k` equal to `n` and no cooldown, the rule is the start and stop rule of the earlier tests, and `alerts.py` gives the same counts as the earlier code.

For each method and cap, the search scored the earlier grid of gaps and persistence values, about 6,000 random rules and a differential evolution refinement. It then kept the rule whose objective was highest in the lower quartile when the rule settings and the threshold were nudged at random. It also reported how often that rule would have won on 50 stratified resamples of the development trajectories. The combined score was a weighted mean of the GRU score and one Direct Physics variant, either of the probabilities or of their log-odds. The search chose the variant, the weight and the form.

### Development results

All values are objectives on development data. A higher value is better.

| Stage | What changed | Result |
| --- | --- | --- |
| Training data | 11 to 88 settings, 8 to 32 trajectories per setting, two network settings | 0.893 to 0.915. Size made little difference. The searched network was about 0.01 better than the default network. |
| Noise mix | Share of training trajectories also given at high noise: 0, 25, 50 or 100 percent | 0.915, 0.916, 0.917, 0.917 |
| Setting range | 44 settings within 0.9 or within 1.4 spreads, 32 trajectories each | 0.915 and 0.916. On `dev_out`, the wider range gave 826 against 823 timely warnings of 859, with 3.29 against 3.97 uncredited alerts. |
| Network settings | Differential evolution over 242 single-seed trainings, then the best 6 with three seeds | Best 0.922 with the earlier rule grid |
| Re-ranking | The 35 cells of the data, noise, range and final network stages rescored with the full rule family at a cap of four | Best 0.928: 88 settings, 8 trajectories each, no high-noise share, 37 units, 13 past readings, direct forecast inputs, one layer. The best eight cells were within 0.002. |
| Ensemble | 8 seeds of the chosen cell | 1, 2, 4 and 8 seeds gave 0.9248, 0.9272, 0.9267 and 0.9268. The freeze used two seeds. |
| Direct Physics | 16, 64 or 256 forecasts; assumed sensor noise 10, 17.5 or 25 percent | 0.911 to 0.919 with the earlier rule grid |

| Cap | GRU | Direct Physics | Combined |
| ---: | ---: | ---: | ---: |
| 2 | 0.9158 | 0.9220 | 0.9183 |
| 3 | 0.9275 | 0.9272 | 0.9275 |
| 4 | 0.9275 | 0.9298 | 0.9298 |
| 5 | 0.9275 | 0.9303 | 0.9301 |

On development data, Direct Physics had the higher objective at a cap of four. The test result went the other way on both measures. The objective also counts the shifted copy and the Brier score, so it does not measure the same thing as the primary comparison.

### Frozen rules

| Rule | Score | Threshold | `alpha` | `k` of `n` | `gap` | `cooldown` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `gru_cap4` | GRU, mean of two seeds | 0.1435 | 1 | 7 of 14 | 0.0017 | 2 |
| `physics_cap4` | Direct Physics, 16 forecasts, assumed noise 17.5% | 0.375 | 1 | 7 of 10 | 0.048 | 2 |
| `combined_cap4` | 0.34 GRU + 0.66 Direct Physics (16 forecasts, 17.5%) | 0.2123 | 1 | 9 of 13 | 0.0204 | 0 |

The GRU rules at caps of 3, 4 and 5 differ only in a gap below 0.002 and gave the same counts. At a cap of three, the combined rule put a weight of 0.997 on the GRU and gave the same counts as the GRU. The protocol also freezes the rules at the other caps, rules that require a median lead of at least ten samples, and four earlier rules for comparison: the scaled search's rules (`scaled_gru` and `physics_scaled`) and the fairness test's rules (`gru_tuned` and `physics_tuned`).

## Final test

The test used the nine in-range settings of the earlier tests with 320 new trajectories each (seeds 915100 to 915108), and the six out-of-range settings of `dev_out` with 160 new trajectories each (seeds 915200 to 915205). Each set was scored at four conditions: nominal sensor noise (10 percent of the position scale), high noise (25 percent), reported damping 5 percent too high, and damping that drifts from 90 to 110 percent over each trajectory.

### All conditions (exploratory)

| Condition | Eligible switches | GRU timely | Direct Physics timely | Combined timely | Uncredited per 100 periods: GRU, physics, combined | Settings within five: GRU, physics, combined |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Nominal noise, in range (primary) | 5,887 | 5,745 (97.6%) | 5,718 (97.1%) | 5,730 (97.3%) | 2.24, 3.46, 3.32 | 9, 8, 9 of 9 |
| Nominal noise, out of range | 2,139 | 2,084 (97.4%) | 2,055 (96.1%) | 2,077 (97.1%) | 2.27, 3.89, 3.48 | 6, 5, 5 of 6 |
| High noise, in range | 5,887 | 5,157 (87.6%) | 5,181 (88.0%) | 5,221 (88.7%) | 6.23, 6.95, 5.89 | 1, 1, 1 of 9 |
| High noise, out of range | 2,139 | 1,905 (89.1%) | 1,911 (89.3%) | 1,900 (88.8%) | 6.41, 7.01, 6.04 | 1, 1, 1 of 6 |
| Damping bias, in range | 5,887 | 5,662 (96.2%) | 5,724 (97.2%) | 5,729 (97.3%) | 1.53, 2.15, 2.14 | 9, 9, 9 of 9 |
| Damping bias, out of range | 2,139 | 2,065 (96.5%) | 2,076 (97.1%) | 2,075 (97.0%) | 1.39, 2.19, 2.23 | 6, 6, 6 of 6 |
| Damping drift, in range | 5,846 | 5,649 (96.6%) | 5,646 (96.6%) | 5,679 (97.1%) | 2.40, 3.48, 3.22 | 9, 8, 9 of 9 |
| Damping drift, out of range | 2,121 | 2,042 (96.3%) | 2,031 (95.8%) | 2,051 (96.7%) | 2.63, 4.06, 3.68 | 6, 6, 6 of 6 |

All rules use a cap of four. The rates are averages over the condition. The last column counts the settings whose rate was at most five.

| GRU minus Direct Physics, cap of four | Recall, percentage points | Uncredited alerts per 100 drive periods |
| --- | --- | --- |
| Nominal noise, in range (primary) | +0.46 (+0.10 to +0.82) | -1.22 (-1.38 to -1.07) |
| Nominal noise, out of range | +1.36 (+0.72 to +1.99) | -1.63 (-1.95 to -1.32) |
| High noise, in range | -0.41 (-0.90 to +0.08) | -0.72 (-0.90 to -0.55) |
| High noise, out of range | -0.28 (-1.07 to +0.52) | -0.60 (-0.92 to -0.29) |
| Damping bias, in range | -1.05 (-1.48 to -0.64) | -0.62 (-0.77 to -0.48) |
| Damping bias, out of range | -0.51 (-1.19 to +0.14) | -0.79 (-1.04 to -0.56) |
| Damping drift, in range | +0.05 (-0.33 to +0.42) | -1.08 (-1.24 to -0.92) |
| Damping drift, out of range | +0.52 (-0.15 to +1.18) | -1.43 (-1.74 to -1.12) |

The GRU gave fewer uncredited alerts in every condition. Its recall was higher at nominal noise and lower with the damping bias. At high noise, every method was above five uncredited alerts per 100 drive periods at all but one setting.

### Other comparisons at nominal noise, in range (exploratory)

| Comparison | Recall, percentage points | Uncredited alerts per 100 drive periods |
| --- | --- | --- |
| GRU minus Direct Physics, cap of 2 | -1.36 (-1.83 to -0.90) | -0.07 (-0.23 to +0.08) |
| GRU minus Direct Physics, cap of 3 | +0.48 (+0.15 to +0.80) | -0.24 (-0.36 to -0.12) |
| GRU minus Direct Physics, cap of 5 | +0.78 (+0.32 to +1.23) | -1.41 (-1.61 to -1.22) |
| Combined minus GRU, cap of 4 | -0.25 (-0.68 to +0.18) | +1.08 (+0.90 to +1.27) |
| Combined minus Direct Physics, cap of 4 | +0.20 (-0.19 to +0.59) | -0.14 (-0.30 to +0.02) |
| New GRU rule minus the fairness test's GRU rule | +2.43 (+1.88 to +2.99) | -0.17 (-0.35 to +0.00) |
| New physics rule minus the fairness test's physics rule | +1.12 (+0.60 to +1.64) | +0.66 (+0.44 to +0.89) |
| Scaled search: GRU minus Direct Physics 64 | -0.73 (-1.17 to -0.31) | -0.21 (-0.38 to -0.04) |
| Fairness test rules: GRU minus Direct Physics 64 | -0.85 (-1.39 to -0.32) | -0.39 (-0.56 to -0.22) |

The rules that require a median lead of ten samples gave the same counts as the cap-four rules. The combined score did not clearly improve on the better of its two parts at a cap of four. The earlier rules from the fairness test and the scaled search gave Direct Physics 64 the higher recall on these trajectories. The gain for the GRU came from the new network and the wider rule family together. This study did not separate the two.

### Matched alert rates (diagnostic)

This diagnostic kept the shape of each cap-four rule and swept the threshold on the test data. It reports the most timely warnings at or under each alert rate. It chose the threshold on test data, so it describes these trajectories only.

| Alert rate at most | GRU | Direct Physics | Combined |
| ---: | ---: | ---: | ---: |
| 2 | 5,708 | 5,548 | 5,671 |
| 2.5 | 5,749 | 5,704 | 5,733 |
| 3 | 5,749 | 5,704 | 5,733 |
| 4 | 5,755 | 5,718 | 5,733 |
| 5 | 5,755 | 5,718 | 5,733 |

## Checks

- **Retraining.** `check_retrain.py` retrained the first frozen seed (941001) from scratch in a new process. The weights and the development probabilities were identical to the frozen checkpoint. See [`retrain_check.json`](retrain_check.json).
- **Independent rescoring.** `rescore.py` rescored the final test with a second implementation of the alert counting, written from the definitions. It does not use `alerts.py`, the earlier scoring code or Numba. It loops over time and handles all trajectories at once. All 152 rule and condition pairs gave the same per-trajectory counts as `final_test.py`, and the primary interval was the same. See [`rescore.json`](rescore.json). Small changes to a rule (for example, the GRU threshold up by 0.001) changed the counts, so the comparison can detect a difference.
- **Replay.** `verify.py` checks the file checksums, the protocol and source hashes, and replays all counts with `alerts.py` from the saved scores. It then runs the independent rescoring.
- **Smoke test.** Before the freeze, `final_test.py` ran end to end on 60 trajectories in a separate folder, and it refused a wrong `--confirm` value. No test data were written to this folder.

`scores.npz` keeps the GRU scores, Direct Physics 64 with the 10 percent estimator, and the per-trajectory counts. It did not keep the other Direct Physics variants or the switch arrays. `archive_inputs.py` copied these from the cached test data into `test_inputs.npz` after the test. It changes no result.

## Limits

- All data are simulated.
- The nine in-range settings are those of the earlier confirmation and fairness tests, with new seeds. The six out-of-range settings are the same six settings as the development split `dev_out`, with new seeds. Development results on `dev_out` were seen (the range stage reported them), but the objective did not use them.
- **Development was adaptive.** The code changed during the run after development results had been seen. No change used test data. In order:
  1. The first training run stopped on a missing high-noise training set. The separate augmentation set was turned off for all networks, and the noise stage set the high-noise share instead (commit 43fbaea).
  2. After the training data, noise, range and network stages had run, the full alert rule family was added (commit c8a75c7).
  3. A trial physics rule reached a higher objective at a cap of five. The search was then changed to fixed caps of 2, 3, 4 and 5, with the primary comparison at a cap of four for every method. The threshold was added to the robustness nudges, the resampling check was added, and every trained cell was re-ranked with the full rule family (commit 9d8111c). The re-ranking changed the chosen network. With the earlier rule grid, the network stage had chosen 11 settings with 32 trajectories each, a 50 percent high-noise share, 107 units and two layers.
  4. The primary comparison, the decision criteria and the stop for review were added before the freeze (commit 2f31182).
- **Tuning effort was unequal.** The GRU had the scaled search (1,584 screened settings and 24 retrained with four seeds), then 355 trainings in this study over training data, noise mix, setting range, network settings and seeds. Direct Physics has no trained weights. It had nine variants (number of forecasts and assumed sensor noise) and the alert rule search. The alert search scored 35,256 rules for the GRU, 47,447 for Direct Physics (over all nine variants) and 46,347 for the combined score.
- The ensemble size was chosen by the highest objective, but 2, 4 and 8 seeds were within 0.0005 of each other.
- The rule choice was not stable on resamples. On 50 resamples of the development trajectories, the chosen cap-four rule was among the five best rules once for the GRU and never for Direct Physics. For Direct Physics, one other rule won all 50 resamples. The rules were chosen for robustness to nudges, not for the highest objective.
- The primary comparison holds both methods to the same cap on calibration data. The two rules then gave different alert rates on test data (2.24 and 3.46). At a cap of three, where the rates were closer (2.24 and 2.48), the recall difference was +0.48 percentage points (+0.15 to +0.80).
- No method met the limit of five uncredited alerts per 100 drive periods at high noise.
- The study ran on one computer with four processor cores.

## Files

| File | Contents |
| --- | --- |
| `data.py` | Builds the trajectory pools and development splits; [`pools.json`](pools.json) lists the settings |
| `experiments.py` | Development stages and the freeze |
| `alerts.py` | Alert rule family, scoring, and the rule search |
| `run_all.sh` | Driver that ran the scaled search, the data and the development stages, then stopped |
| `final_test.py` | Generates the test trajectories and scores the frozen rules once |
| `protocol.json` | Frozen networks, rules, trajectories, primary comparison, criteria, limits and planned checks |
| `results.json` | Counts, per-setting results, paired intervals, diagnostic curves and package versions |
| `scores.npz` | Saved scores and per-trajectory counts of the final test |
| `test_inputs.npz`, `test_inputs.json` | Direct Physics variants and row arrays used by the rescoring, with the checksums of the cached test data they came from |
| `checkpoints/` | The two frozen GRU seeds |
| `results.jsonl`, `rerank.json`, `ensemble_size.json`, `physics_dev.json`, `alert_search.json` | Development records |
| `check_retrain.py`, `retrain_check.json` | Retraining check |
| `rescore.py`, `rescore.json` | Independent rescoring |
| `archive_inputs.py` | Copies the extra test inputs from the data cache |
| `verify.py` | Checks files and replays the final test from the saved scores |
| `*.log` | Console output of each step |

The data cache (`data/`, about 5 GB) is not in the repository. `data.py` and `final_test.py` rebuild it from the seeds.

## Rerun

To check the saved results:

```text
python -B verify.py
```

To repeat the study, run it from a copy of this folder without `protocol.json`, `results.json`, `scores.npz`, `results.jsonl` and the JSON development records:

```text
./run_all.sh
python -B final_test.py --confirm <SHA-256 of the new protocol.json>
python -B archive_inputs.py
python -B rescore.py
python -B check_retrain.py
```

The development stages took about 90 minutes and the final test about 10 minutes on four cores. The versions used were Python 3.13.18, NumPy 2.3.5, SciPy 1.16.3, PyTorch 2.14.0 and Numba 0.62.1.
