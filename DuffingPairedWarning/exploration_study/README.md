# Predicting well transitions in a damped, driven Duffing oscillator

The main experiment measures whether recent noisy displacement and the observed drive provide enough information to warn before the oscillator enters the opposite well. A coupled-oscillator probe tests which parts of this workflow carry to a system with an unobserved degree of freedom. Hidden damping, missing readings, timestamp offsets and frequency ramps are controlled stresses.

## Measurement and design

- A warning starts when a score rises through its threshold. It can receive credit for the first subsequent entry into the measured opposite well if that entry is 4–16 samples away. There are 16 samples per drive period. Each true entry can receive credit once. Events with a full warning window enter the recall denominator.
- The target operating limit is 5 uncredited warning episodes per 100 monitored drive periods. Calibration targets 4 to leave headroom. Calibration, development selection and confirmation use separate trajectory seeds and oscillator settings. A pooled pass can coexist with individual-setting failures.
- The known drive amplitude, observed drive phase/frequency and recent noisy position are available at the decision instant. The observer estimates position and velocity, and the adaptive observer also estimates damping. Its forecasts use draws from the estimated distribution rather than true initial conditions. The true-current-damping comparison deliberately reveals that coefficient and uses it throughout its trailing estimation window and forecast. It remains an information diagnostic.
- The ordinary trials use constant, drifting and jumping damping. Measurement stresses use 20% noise in training-scale units, 12% independent missing readings or samples received up to 0.42 nominal tick ahead of their grid time. The first two noise levels are supplied to the observer. The timestamp follow-up explicitly receives the jittered time and updates at it. The coupled control keeps the second displacement and velocity hidden.
- The frequency ramps cross or stay above a previously located period-doubling point near frequency 1.28310034 at amplitude 0.26 and damping 0.20. Crossings and controls share both ramp directions, both rates and paired initialization seeds. The forecasting model gets the current frequency and extrapolates it as constant. The cited well-entry counts refer to transient trajectories under these ramps.
- A 17-class first-entry readout distinguishes each of the 16 possible lead ticks and no entry. A compact feed-forward network receives inferred physics features only. The other heads test raw history plus physics inputs, raw history alone and longer recurrent windows. The physics features use a 16-reading observer in every arm.

## Main confirmation

Rates are uncredited alerts per 100 monitored periods.

| Method | Timely entries, out of 482 | Rate | Settings at or below 5, out of 12 |
|---|---:|---:|---:|
| Fixed nominal damping physics | 0 | 0.00 | 12 |
| Adaptive physics alone | 326 | 2.89 | 10 |
| Bank of nine damping hypotheses | 353 | 4.17 | 8 |
| True-current-damping information control | 425 | 3.94 | 8 |
| Feed-forward, physics features only, selected on development | 437 | 5.32 | 5 |
| Feed-forward, physics features plus 16 readings | 432 | 4.57 | 7 |
| Gated recurrent, 16 readings only | 249 | 5.73 | 7 |
| Gated recurrent, physics features plus 16 readings | 418 | 4.40 | 7 |
| Gated recurrent, physics features plus 32 readings | 421 | 4.34 | 7 |
| Gated recurrent, physics features plus 64 readings | 422 | 4.86 | 7 |

Fixed nominal physics selected an infinite threshold from the candidate thresholds, so it issued zero alerts under this budget. The damping bank gained 5.6 percentage points of recall over adaptive physics, with a paired 95% interval of 3.5–7.9. It had similar damping root-mean-square error. The true-current-damping control gained 20.5 percentage points, with a paired interval of 16.8–24.1. The value of model diversity and the value of recovering damping are distinct.

The 16-reading combined recurrent head lagged the matched combined feed-forward head by 2.9 percentage points, paired interval −5.3 to −0.4. The former exceeded the observation-only recurrent head by 35.1 percentage points. Extending recurrence from 16 to 32 or 64 readings added only three or four timely detections, and both paired intervals included zero. The earlier hidden-damping evaluation found a positive recurrent gain on a different set of settings. Taken together, these runs support testing recurrence under each deployment domain.

The previous first-entry reference study caught 739/798 at 4.43 with a 64-path forecast when damping was specified. The model starts those paths from a state distribution estimated from noisy displacement. That earlier experiment also measured single-physics-forecast and Chebyshev recurrent configurations at 710/798 and 708/798, both at 2.38. Those comparisons and their different damping assumptions belong to the archived reference run.

## Stress and transfer

| Test | Timely / eligible | Rate | Interpretation |
|---|---:|---:|---|
| Ordinary, selected readout | 437/482 | 5.32 | Missed the pooled limit |
| Twice the sensor noise, selected readout | 382/482 | 5.15 | Missed the pooled limit |
| Earlier timestamps treated as on-grid, selected readout | 422/482 | 4.92 | Pooled pass, 6/12 settings passed |
| Frequency ramps through the period-doubling point, selected readout | 42/50 | 1.56 | All four ramp settings passed |
| Same-side frequency ramps, selected readout | 36/43 | 2.34 | All four ramp settings passed |
| Coupled oscillator, selected single-oscillator readout applied directly | 380/486 | 8.10 | Missed the pooled limit |

The crossing and same-side runs had different sets of true well-entry events. Interpret these counts as local robustness under the chosen ramp conditions.

On a separate set of 563 eligible entries, a three-reading hold across missing samples cut the fixed-threshold rate from 20.20 to 4.11. Hits changed from 492 to 489. The paired change in uncredited episodes was −16.09 per 100 periods, with a 95% interval of −18.17 to −14.12. The hold preserves an existing episode during the gap and issues new warnings only when a reading is present. Retraining one readout on a mixture of nominal, noisy and missing-reading examples improved the gap hit count over the matched nominal single fit by six, increased the alert rate, and substantially hurt the high-noise result. The data support the gap policy more directly than this augmentation recipe.

In a separate irregular-timing test, using the supplied timestamps improved recalibrated adaptive physics from 141/514 at 4.22 to 352/514 at 3.99. The learned readout gained 21 hits, though both configurations slightly exceeded the pooled limit. Thresholds were fitted on separate trajectories for each method. This establishes a role for timestamp-aware state updates under the simulated offset distribution.

In fresh coupled-system confirmation, the development-selected recurrent readout with a recalibrated threshold achieved 404/527 at 3.53. The local feed-forward comparator achieved 383/527 at 2.43. The gain was 4.0 percentage points, with a paired 95% interval of 2.0–6.1, and cost 1.10 additional uncredited warnings per 100 periods. Recurrent retraining on coupled trajectories reached 389/527 at 2.72. The probe uses one weak coupling strength, one type of hidden oscillator and simulated examples of the target domain for calibration.

## Runtime and avenue decisions

| Avenue | Outcome in this experiment |
|---|---|
| First entry objective and forecast-informed readout | Retained. Forecast features strongly improved recall over the observation-only recurrent fit. |
| Additional state uncertainty or a physics-constrained observer | Retained as a research avenue. The damping bank improved warning recall, and supplying current damping identified a larger remaining gain. |
| Additional recurrent history, selective state-space models and attention | The 16/32/64-reading test gave weak evidence for extra memory in the ordinary Duffing domain. This screen deferred S4, S5, Mamba, recurrent highway networks and attention. The coupled check gives a specific domain in which learned history merits further examination. |
| Continuous-time updates and controlled differential models | Tested the causal timestamp mechanism directly using the known equation. It improved the adaptive physics arm. A learned differential model remains an option for systems with inadequate governing equations. |
| Physics-informed neural gates and hypernetworks | Tested the physics-feature principle and explicit damping identification. A learned correction to the equation or a hypernetwork is a separate hypothesis. |
| Neural operators and symbolic equation recovery | Deferred for this benchmark. The target is a low-dimensional event and the synthetic governing equation is specified. The coupled probe retains the scalar warning target. |
| Sampling and integration | Tested 16/32/64/128 paths and 2/4/8 integration substeps. Four substeps matched eight in the 128-path risk benchmark. A nested 16→64 policy was faster on batches and slower for one origin in these measurements. |
| Readout size and precision | Single-fit feed-forward gave 434 timely alerts at 4.63 versus the two-fit 432 at 4.57 on ordinary confirmation. Float32 storage of prepared paths changed zero entry labels in the 64-context check. Arithmetic, pruning and accelerator deployment remain outside this benchmark. |
| Compiled observer and forecast | Replayed one complete fresh setting against archived NumPy on 2,304 origins. Adaptive risk was identical, learned risk differed by at most 0.00000006, and alarm states and episode counts agreed. |

Warm CPU medians for a single origin were 4.66 to 0.030 milliseconds for estimation and 4.67 to 0.167 milliseconds for 64-path propagation with the central forecast. For 64 origins, the same comparisons were 6.53 to 1.68 milliseconds and 25.31 to 4.99 milliseconds. The batch compiled path used early exit once first entry was established. The single-origin comparison used complete paths. These are component timings on one CPU, excluding initialization, data loading and application I/O. A CUDA device was unavailable.

## Reproduce the stored audit

Run from the extracted project directory with Python and NumPy. For re-training, install SciPy, Numba and PyTorch as recorded in the primary protocol.

```powershell
python -B exploration_study/verify_exploration.py runs/exploration_v1
python -B exploration_study/verify_followups.py runs
```

To regenerate into new output directories on Windows PowerShell:

```powershell
$env:PYTHONPATH = (Get-Location).Path + ';' + (Resolve-Path adaptation_study).Path
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python -B exploration_study/run_exploration.py runs/exploration_rebuild
python -B exploration_study/robustness_followup.py runs/exploration_rebuild runs/robustness_rebuild
python -B exploration_study/transfer_followup.py runs/exploration_rebuild runs/transfer_rebuild
python -B exploration_study/timestamp_followup.py runs/exploration_rebuild runs/timestamp_rebuild
python -B exploration_study/replay_reference.py runs/exploration_rebuild runs/exploration_rebuild/reference_replay.json
```

The archives contain the threshold and selection locks, trajectory-level warning counts, monitoring scores, checkpoints and machine-readable results. Intervals sample trajectories within each fixed setting, so they do not quantify variability over an open population of oscillator settings. The independent replay reconstructs first entries and one-use episode credits from the saved data. The prior protocols, source and ramp-point evidence identify the historical checks.
