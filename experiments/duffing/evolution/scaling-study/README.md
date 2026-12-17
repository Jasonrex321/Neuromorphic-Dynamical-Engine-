# GRU scaling study (design, not yet run)

This study asks whether a larger training set, a larger network or longer training changes the difference between the gated recurrent unit (GRU) and Direct Physics. It also asks whether that difference depends on the long-run regime of the test setting or on its distance from the GRU's training range. See [Terms and measurements](../../TERMS.md) for the scoring rules.

Status: code and test settings are in this folder. No network has been trained and no test data exist. The study runs on Google Colab with [`scaling_study_colab.ipynb`](scaling_study_colab.ipynb).

## Why this design

The paper draft reports that the GRU had lower recall than Direct Physics at the four in-well settings, on two test sets. Two of those settings are also the farthest outside the GRU's training range, so the draft cannot say whether the deficit comes from the regime or from extrapolation. The extended study also found that a larger training set made little difference on development data (11 to 88 settings, 8 to 32 trajectories each). This study tests both points on new, larger designs, with the test settings chosen so that regime and range are crossed.

A screen of 1,024 settings inside 0.9 spreads of nominal found 89 in-well settings (9 percent), 649 chaotic and 286 other. The in-well settings lie mostly at low drive amplitude and high drive frequency. In-well settings near nominal are uncommon, which is part of why the earlier test sets mixed regime with range.

## Test settings (frozen)

`select_settings.py` chose the test settings from their long-run dynamics only, before any training. It uses `regimes.py`, which integrates the state and tangent equations with fixed-step RK4 from 24 initial states per setting, drawn from the same distribution as the test trajectories, and classifies each setting:

- **in-well**: every initial state has a largest Lyapunov exponent below 0.01 and no switch in the last 200 drive periods (after 600 transient periods).
- **chaotic**: at least 90 percent of initial states have an exponent above 0.02, and every one keeps switching.
- **other**: everything else (cross-well periodic orbits, coexisting attractors, borderline cases). Not used.

The location of a setting is its largest normalized coordinate `|a| = max_j |(p_j - nominal_j) / spread_j|`. Interior means `|a| <= 0.8`, inside every training range of this study. Exterior means `1.5 <= |a| <= 1.9`, outside the 0.9 and 1.4 ranges and inside the 2.0 range.

| Cell | Candidates | Settings | Trajectories each | Seeds |
| --- | ---: | ---: | ---: | --- |
| Interior, in-well | 41 | 6 | 400 | 963000-963005 |
| Interior, chaotic | 543 | 6 | 400 | 963100-963105 |
| Exterior, in-well | 138 | 6 | 400 | 963200-963205 |
| Exterior, chaotic | 326 | 6 | 400 | 963300-963305 |
| Fairness-test settings (bridge to the paper) | | 9 | 320 | 963500-963508 |

Each chosen setting kept its label when rerun with twice the substeps, 1,000 transient periods, 48 initial states and a new seed, had at least 0.8 scored switches per trajectory, and is at least 0.25 from every fairness-test setting and from the other chosen settings. The settings are in [`test_settings.json`](test_settings.json).

Checks of `regimes.py`:

- It gives the regime labels of the paper for all nine fairness-test settings (four chaotic, four in-well, `fair_8` other).
- Wolfram Mathematica (`NDSolve`, explicit Runge-Kutta, 12-digit goals, renormalized tangent vector each period, 400 transient and 200 measured periods, three initial states) gave the same labels for the first setting of each cell: exponents -0.10 and -0.063 with no late switches for the two in-well settings, and 0.087 to 0.166 with 76 to 117 late switches for the two chaotic settings. See [`mathematica_check.json`](mathematica_check.json).

## Training runs

All networks use the extended study's GRU (`scaled-search/search.py`): 13 past readings, direct forecast inputs, two-class head, the same loss and the best-epoch rule on the development selection split. Training uses new trajectories at nominal sensor noise.

| Arm | Sizes | Training trajectories | Training range | Maximum epochs | Seeds |
| --- | --- | --- | --- | --- | ---: |
| Data ladder | S, M, L | 704, 2,816, 11,264, 45,056 | 0.9 | 40, stop after 10 without improvement | 5 |
| Training range | M | 11,264 and 45,056 | 1.4 and 2.0 | 40, same stop | 5 |
| Training length | L | 45,056 | 0.9 | 10 and 120, no early stop | 5 |
| Learning rate | S, M, L | 11,264 | 0.9 | 40 | 1 |

Sizes: S is the extended study's network (37 units, one layer, batch 512). M has 128 units in two layers (batch 1,024). L has 384 units in three layers (batch 2,048). The smallest data point (88 settings, 8 trajectories each) matches the extended study's chosen training set. Larger sets add Sobol settings and trajectories per setting.

Each size gets the same three learning rates (10^-3.1, 10^-2.6, 10^-2.1), chosen by development recall. Other optimizer settings are the extended study's.

## Fair comparison

- **Same scoring and cap.** Every score, GRU or physics, gets the same alert rule family (start threshold, gap, persistence), the same search over it, and the same cap of four uncredited alerts per 100 drive periods on the same calibration split. Gap and persistence are chosen by recall on the selection split.
- **Physics tuning.** Direct Physics does not learn from data, so its tuning is a choice among variants on the same development data: 16 or 64 forecasts at an assumed sensor noise of 10 or 17.5 percent, and the tuned Direct Physics of the [physics-tuning study](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/tree/claude/vibrant-pasteur-sw7u9p/experiments/duffing/evolution/physics-tuning), whose settings came from a search of about 1,560 candidates. The notebook fetches that code from its branch. Without it, the study runs with the four fixed variants and records this in the protocol.
- **Held-out test.** The development splits use 24 settings each inside 0.9 spreads (seeds 962000 and up). Test trajectories are generated only by the test stage, which runs once and only with the SHA-256 of `protocol.json`.
- **Seeds.** Each run trains five seeds. Each seed has its own frozen rule. The primary unit is the single network. Five-seed ensembles are exploratory.
- **Intervals.** Two-level paired bootstrap, 10,000 draws: trajectories resampled within each test setting (the same draws for every method) and seeds resampled within each run.

## Primary contrasts (fixed in advance)

`D(run, cells)` is the mean over the run's seeds of GRU recall minus physics recall, in percentage points, with the physics variant that had the highest development recall. The same contrasts are reported for uncredited alerts per 100 drive periods.

| ID | Contrast | Question |
| --- | --- | --- |
| H1 | `D(best GRU run, interior) - D(S at 704, interior)` | Does scaling change the gap inside the training range? |
| H2 | `D(best GRU run, interior in-well) - D(best GRU run, interior chaotic)` | Is there a regime effect inside the range? |
| H3 | `D(M, 45,056, range 2.0, exterior in-well) - D(M, 45,056, range 0.9, exterior in-well)` | Does a wider training range remove an out-of-range in-well deficit? |

The best GRU run is the run in the 0.9 range with the highest mean development recall over seeds. The three primary intervals are 98.33 percent (Bonferroni for three). A contrast is reported as a difference only if its interval excludes zero. An interval that contains zero is reported as no clear difference, not as equivalence. Everything else is exploratory: scaling curves per cell and size, ensembles, the fairness-test settings, matched-rate diagnostics and leads.

## Compute

Measured in this container (4 CPU cores):

- Simulating and building all data: about 0.33 hours for the 135,168 training and 2,304 development trajectories, and 0.04 hours for the 12,480 test trajectories.
- Training on CPU would take about 2,300 hours, almost all of it for size L. Training needs the GPU.

The L4 GPU time was not measured here. Run the notebook's `estimate` cell first. It times one epoch of each size on the GPU and prints hours per arm. A rough count of floating-point operations puts size L at 10 to 25 GPU-hours for the full plan and sizes S and M at a few hours, but small recurrent networks often run well below the GPU's peak, so use the measured value. The notebook's training cell runs sizes S and M first (`--sizes S,M`), then size L. The largest training set needs about 3.5 GB of GPU memory and about 8 GB of system memory.

Interruptions: training writes a state file after every epoch to Google Drive, and a rerun continues from it. A resumed run gives the same weights as an uninterrupted run (checked on CPU). On the GPU, cuDNN can give small differences between runs; the checkpoint hashes in the protocol fix what was tested.

## How results would enter the paper

- Report the study as a separate, later test with its own frozen protocol. It does not replace the fairness test or the second test set, and the paper's primary comparison stays as it is.
- Report H1 to H3 with their intervals, and the uncredited-alert contrasts next to the recall contrasts. Label everything else exploratory.
- If H1 contains zero, write that within the range tried (704 to 45,056 trajectories, up to 384 units in three layers, up to 120 epochs) the gap did not change by more than the interval's bounds. Do not write that scaling cannot help.
- If H2 excludes zero, the in-well deficit appears inside the training range, which supports a regime effect. If H3 excludes zero, a wider training range reduces the out-of-range deficit, which supports an extrapolation effect. Both can hold.
- Do not fit a scaling law to four data points.
- State that the GRU received far more training compute than physics, and that physics tuning was a choice among fixed variants. The question is whether more data and compute change the gap, not which method is better in general.
- State the limits: simulated data, nominal noise only, interior in-well and chaotic settings in different parts of the range (so H2 also contains a location difference), and alert rates at exterior settings that the calibration did not control.

## Files

| File | Contents |
| --- | --- |
| `regimes.py` | Long-run regime classification (Lyapunov exponent, late switches) |
| `select_settings.py` | Chooses and freezes the test settings; wrote `test_settings.json` |
| `test_settings.json` | The 24 test settings, their regime checks and the candidate counts |
| `mathematica_check.json` | Independent regime check of one setting per cell |
| `study.py` | All stages: estimate, data, lr, train, freeze, test, analyze |
| `scaling_study_colab.ipynb` | Colab runner with Google Drive outputs |

## Run

On Colab, open the notebook and run the cells in order. Elsewhere:

```text
export SCALING_OUT=/path/for/results SCALING_CACHE=/path/for/data
python -B study.py estimate
python -B study.py data
python -B study.py train --sizes S,M
python -B study.py train
python -B study.py freeze
python -B study.py test --confirm <sha256 of protocol.json>
python -B study.py analyze
```

`SCALING_SMOKE=1` runs every stage on a tiny version in a few minutes. It was run end to end in this container, and the bootstrap was checked against a plain loop implementation.
