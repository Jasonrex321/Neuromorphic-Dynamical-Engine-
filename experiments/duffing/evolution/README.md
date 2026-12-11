# Evolution and alert rule experiments

The tests use simulated positions of a Duffing oscillator. See [Terms and measurements](../TERMS.md) for the scoring rules.

## What the searches changed

Differential evolution and the genetic algorithm searched for settings. They tested network size, the number of past readings, the physics inputs, and training settings. Adam updated the network weights in each training run.

A separate differential evolution search set the parameters of the selective alert rule. This rule uses two previously trained gated recurrent units. One uses a single physics forecast. The other uses Chebyshev forecasts. Their weights stay fixed during the search.

The rule uses the single-forecast score at each available sample. It adds the Chebyshev score when the single-forecast score is in a set range. It also adds the Chebyshev score when the forecast position is close to the opposite-well threshold. In these conditions, the rule uses a weighted mean of the two scores.

The selected rule starts an alert after three consecutive scores reach the start threshold. A lower threshold stops the alert. See the [selected settings](evidence/frozen_selection.json) for the numerical values.

## Main result

The [extended study](#extended-study) is the largest direct comparison of the network and Direct Physics. It searched every tunable part of both methods on development data and tested the frozen choices once. The [fairness test](#fairness-test) is the earlier direct comparison. The other tests are development tests.

## Results from the second nominal-noise test

This test used 360 trajectories at nine oscillator settings. Each method used the same 768 eligible switches.

| Method | Timely warnings | Uncredited alerts per 100 drive periods | Median lead in samples |
| --- | ---: | ---: | ---: |
| Original network with Chebyshev forecasts | 702 | 2.99 | 12 |
| Original network with a single physics forecast | 711 | 2.81 | 12 |
| Direct Physics 64, single threshold | 614 | 2.01 | 15 |
| Original network with Chebyshev forecasts and only a tuned alert rule | 743 | 2.15 | 12 |
| Tuned rule with selective Chebyshev forecasts | 746 | 2.57 | 12 |
| Same rule with a single physics forecast | 744 | 2.78 | 12 |

Direct Physics 64 did not have a tuned alert rule in this test. Do not use the difference between 746 and 614 to rank the methods. The original network with only a tuned alert rule gave nearly the same number of timely warnings as the selective rule, with fewer uncredited alerts. Thus the gain over 702 came mainly from the alert rule.

Selective Chebyshev used the Chebyshev score at 4.25 percent of the available forecast origins. The paired 95 percent interval for the increase in timely warning recall was 0.00 to 0.65 percentage points.

The high-noise test used the same trajectories. Both tuned rules gave 679 timely warnings and 7.29 uncredited alerts per 100 drive periods. This rate is above the limit of five. Only two of the nine settings met the limit. See the [test results and paired intervals](evidence/confirmation_results.json).

## Extended study

The [extended study](extended-study/README.md) searched the network's training data, noise mix, setting range, network settings and seeds, and the number of Direct Physics forecasts and its assumed sensor noise. It searched a wider family of alert rules for both methods and for a combined score, at caps of 2, 3, 4 and 5 uncredited alerts per 100 drive periods. The frozen rules were scored once on 3,840 new trajectories. The [scaled search](scaled-search/README.md) of 1,584 network settings gave its starting network settings.

The primary comparison used the cap of four, nominal noise and the nine in-range settings: 2,880 trajectories with 5,887 eligible switches.

| Method with the cap-four rule | Timely warnings | Uncredited alerts per 100 drive periods | Median lead in samples |
| --- | ---: | ---: | ---: |
| Network | 5,745 | 2.24 | 10 |
| Direct Physics, 16 forecasts | 5,718 | 3.46 | 10 |

The recall difference was +0.46 percentage points (95 percent interval +0.10 to +0.82). The alert difference was -1.22 per 100 drive periods (-1.38 to -1.07). By the frozen criteria, the network gave more timely warnings and fewer uncredited alerts. The recall difference is small. In the exploratory conditions, the network gave fewer uncredited alerts in all eight, but lower recall with a damping bias. No method met the limit of five at high noise. The development was adaptive and the tuning effort was unequal. See the [limits](extended-study/README.md#limits).

## Fairness test

The [fairness test](fairness-test/README.md) tuned the alert rule for both the single-forecast network and Direct Physics 64. It scored both on 720 new trajectories with 1,466 eligible switches.

| Method with tuned alert rule | Timely warnings | Uncredited alerts per 100 drive periods | Median lead in samples |
| --- | ---: | ---: | ---: |
| Single-forecast network | 1,406 | 2.19 | 12 |
| Direct Physics 64 | 1,397 | 2.88 | 14 |

The recall difference was +0.61 percentage points (95 percent interval -0.40 to +1.63). The test showed no clear difference in recall. The network gave fewer uncredited alerts.

## Results from the noise follow-up

The follow-up used 288 trajectories at eight oscillator settings. The two noise levels used the same trajectories.

| Sensor noise | Alert rule | Timely warnings out of 571 | Uncredited alerts per 100 drive periods | Median lead in samples |
| --- | --- | ---: | ---: | ---: |
| Nominal | Selective Chebyshev | 529 | 2.69 | 12 |
| Nominal | Chebyshev with a mean score and a noise adjustment | 532 | 1.74 | 11 |
| High | Selective Chebyshev | 484 | 7.07 | 12 |
| High | Single physics forecast with a smoothed score | 450 | 2.99 | 10 |

The table shows a different second rule at each noise level. The smoothed single-forecast rule has a cost at nominal noise: it gave 489 timely warnings and 0.61 uncredited alerts per 100 drive periods.

The smoothed single-forecast rule met the limit of five uncredited alerts per 100 drive periods at all eight high-noise settings. The selective rule met this limit at one setting. In a separate test, the state estimator used the known sensor noise. The high-noise result was 481 timely warnings and 7.25 uncredited alerts per 100 drive periods.

See the [alert results](evidence/alert_refinement.json) and the [state estimator results](evidence/sensor_covariance.json).

## Network training and physics parameters

The study used 76 network training trials and 288 alert rule trials. It also tested random search, pruning, and eight-bit arithmetic. Pruning removes selected units from a trained network. The searches did not give a clear gain over the original network.

On the first nominal-noise test, the differential evolution training finalist gave 552 timely warnings for 591 eligible switches. The genetic algorithm finalist gave 512. The original Chebyshev network gave 556. The best search finalist gave 559. See the [warning results](evidence/warning_results.json).

In the longest calibration test (96 samples), differential evolution gave smaller errors in the damping and drive amplitude estimates than the local search with several starting points. It did not give more timely warnings: 411 for differential evolution and 414 for the local search, with 523 eligible switches. See the [long calibration results](evidence/likelihood_fit.json) and the [shorter calibration results](evidence/parameter_results.json).

A separate test searched for settings where the original Chebyshev network fails. It then used new trajectories at the three worst settings from each search method. Direct Physics 64 used a single threshold.

| Source of the three settings | Eligible switches | Original Chebyshev network, timely warnings | Direct Physics 64, timely warnings |
| --- | ---: | ---: | ---: |
| Random search | 459 | 449 | 421 |
| Differential evolution | 127 | 84 | 117 |

Neither method was better at all the difficult settings. See the [search for difficult settings](evidence/failure_search.json).

## Computation time

The state estimator uses sensor readings and the physics equations to estimate position and velocity. In the test windows, the compiled and reference estimators gave the same forecast counts for Direct Physics 64.

| Method | Median time with the reference estimator, milliseconds | Median time with the compiled estimator, milliseconds |
| --- | ---: | ---: |
| Gated recurrent unit with Chebyshev forecasts | 4.71 | 0.94 |
| Gated recurrent unit with selective Chebyshev forecasts | 4.53 | 0.74 |
| Direct Physics 64 | 3.92 | 0.23 |

Each run calculates one score from a prepared measurement window. The time includes the state estimate. The test uses one central processing unit. See the [computation time records](evidence/latency_and_parity.json) and the [state estimator check](evidence/compiled_observer.json).

## Files

| Item | Location |
| --- | --- |
| Summary of warning scores | [Warning summary](warning_summary.csv) |
| Simulated measurements and forecast inputs | [Data directory](data/) |
| Test scores, settings, and search records | [Evidence directory](evidence/) |
| Trained network weights | [Checkpoint directory](evidence/checkpoints/) |
| Reference source and network weights | [Reference directory](release/DuffingPairedWarning/) |
| File checksums | [Checksum list](SHA256SUMS.txt) |
| Extended study and scaled search | [Extended study](extended-study/README.md), [Scaled search](scaled-search/README.md) |

## Reproduce a test

Use Python 3.13 and the packages in [requirements.txt](requirements.txt). The test used PyTorch 2.14.0 for the central processing unit.

1. Open a copy of this directory.
2. Run `python -m pip install -r requirements.txt`.
3. Run the command for the applicable test.

| Task | Command |
| --- | --- |
| Check the files and reproduce the main warning scores | `python -B verify_study.py` |
| Generate simulation data | `python -B build_data.py` |
| Repeat the shorter search for network and alert settings | `python -B search_gru.py --quick` |
| Repeat the search for physics parameters and difficult settings | `python -B search_physics.py` |
| Compare the compiled and reference state estimators | `python -B observer_study.py` |
| Repeat the computation time and pruning tests | `python -B deployment_audit.py` |
| Repeat the second nominal-noise test and its high-noise test | `python -B confirm.py` |
| Repeat calibration at two sensor noise levels | `python -B noise_policy.py` |
| Repeat the later alert and state estimator tests | `python -B followup.py --observer` |
| Check the extended study and replay its final test | `python -B extended-study/verify.py` |

A repeat run can replace files in the working copy. The computer and its workload can change the measured times.
