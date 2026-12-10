# Fairness test with both alert rules tuned

The earlier tests compared a tuned alert rule for the gated recurrent unit (GRU) with the published rule for Direct Physics 64. This test gave both methods the same kind of tuning. The test used new trajectories. See [Terms and measurements](../../TERMS.md) for the scoring rules.

The idea for this test came from a look at the earlier test set, so it is not independent of that set. It used the same nine oscillator settings as the earlier confirmation, with new seeds (913100 to 913108). Each setting had 80 trajectories, which gave 720 trajectories, 5,760 drive periods and 1,466 eligible switches. Sensor noise was the nominal level, which is 10 percent of the training position standard deviation.

## Procedure

1. `freeze.py` set both alert rules on the calibration split and wrote `protocol.json`. It generated no test data.
2. `run_test.py` generated the trajectories and scored the frozen rules once. It stops if `results.json` already exists.

The tuned rules use a start threshold, a stop threshold lower by `gap`, and `persistence` consecutive scores before an alert starts. Each start threshold was the one that gave the most timely warnings on the calibration split while staying within four uncredited alerts per 100 drive periods. The gap and persistence came from one shared grid on the earlier selection splits.

## Results

| Alert rule | Timely warnings out of 1,466 | Share | Uncredited alerts per 100 drive periods | Median lead in samples |
| --- | ---: | ---: | ---: | ---: |
| GRU, tuned (`gru_tuned`) | 1,406 | 95.9% | 2.19 | 12 |
| Direct Physics 64, tuned (`physics_tuned`) | 1,397 | 95.3% | 2.88 | 14 |
| GRU, original rule (`gru_original`) | 1,353 | 92.3% | 2.69 | 12 |
| Direct Physics 64, published rule (`physics_published`) | 1,191 | 81.2% | 1.58 | 15 |
| Selective rule, single forecast (`deck_single_forecast`) | 1,407 | 96.0% | 2.31 | 12 |
| Selective rule, Chebyshev (`deck_chebyshev`) | 1,408 | 96.0% | 2.34 | 12 |

All rules stayed under the limit of five uncredited alerts per 100 drive periods at each of the nine settings.

Paired differences use 10,000 bootstrap draws of trajectories, stratified by setting (seed 20261205). The intervals are 95 percent percentile intervals.

| Comparison | Change in timely recall, percentage points | Change in uncredited alerts per 100 drive periods |
| --- | --- | --- |
| GRU tuned minus Direct Physics 64 tuned | +0.61 (-0.40 to +1.63) | -0.69 (-1.06 to -0.35) |
| Direct Physics 64 tuned minus published | +14.05 (+12.29 to +15.80) | +1.30 (+0.78 to +1.82) |
| GRU tuned minus original | +3.62 (+2.43 to +4.87) | -0.50 (-0.95 to -0.05) |
| Selective Chebyshev minus selective single forecast | +0.07 (-0.14 to +0.28) | +0.03 (-0.05 to +0.12) |

The interval for the recall difference between the two tuned methods includes zero. This test does not show a clear difference in timely recall. The interval for uncredited alerts is below zero, so the GRU gave fewer uncredited alerts. Direct Physics 64 gave a median lead that was two samples longer. Per setting, the GRU had the higher recall at seven of nine settings. Direct Physics 64 was higher at settings 5 and 6 (`fair_4` and `fair_5`).

At matched alert rates of 2, 2.5 and 3 per 100 drive periods, the GRU gave 1,400, 1,410 and 1,418 timely warnings. Direct Physics 64 gave 1,374, 1,384 and 1,397. This sweep is a diagnostic. It chose the test threshold on the test data.

The Chebyshev score was used at 4.20 percent of the available forecast origins.

## Independent checks

- A new run on 10 December 2026 generated the trajectories again. It gave the same counts, paired intervals, and matched-rate values. That run used PyTorch 2.14.0, SciPy 1.16.3, and Numba 0.62.1.
- Wolfram Mathematica solved the nine cases in `mathematica_cases.wl`. All switch samples matched. See `check_switches.wl`.

## Files

| File | Contents |
| --- | --- |
| `protocol.json` | Frozen rules, trajectories, seeds and analysis plan |
| `results.json` | Counts, paired intervals, matched-rate diagnostic and package versions |
| `scores.npz` | Scores, switch indicators and per-trajectory counts |
| `truth_checks.json` | For each setting, the maximum state difference between a coarse and a fine solver tolerance, and the number of well classifications that differed between them (none) |
| `mathematica_cases.wl` | One trajectory per setting, for independent checks of the switch times |
| `check_switches.wl` | Mathematica script that solves these cases and compares the switch samples |

## Rerun

Run the scripts from a copy of this folder with `results.json`, `scores.npz` and `truth_checks.json` removed. Pass the path of the [evolution folder](../) as the argument.

```text
python -B freeze.py ..
python -B run_test.py ..
```

Rerunning `freeze.py` overwrites `protocol.json` and changes its hash and timestamp. The versions used were Python 3.13.18, NumPy 2.3.5, SciPy 1.18.1, PyTorch 2.15.0 and Numba 0.68.1.
