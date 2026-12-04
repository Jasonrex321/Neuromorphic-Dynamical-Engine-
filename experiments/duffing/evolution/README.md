# Evolution and alert rule experiments

These experiments use simulated positions of a Duffing oscillator. The tests measure timely warnings and uncredited alerts. See [Terms and measurements](../TERMS.md) for the definitions that apply to all studies.

## Alert rules

Differential evolution is a search method for numerical settings. It changes groups of candidate settings and compares their performance. A genetic algorithm is a search method that combines and changes candidate settings. These searches tested network design, training settings, and alert rules.

The gated recurrent unit (GRU) uses earlier readings to calculate a warning score. Adam updates the network weights during training. The trained network uses fixed weights during warning tests.

Selective Chebyshev uses a single physics forecast first. It uses a Chebyshev forecast when the score or the distance from the well is in a selected range. The alert rule requires three consecutive scores above the start threshold. A lower stop threshold ends the alert.

### Second nominal test

This test used 360 trajectories at nine settings. Each row uses the same eligible switches.

| Method | Timely warnings / entries | Uncredited alerts per 100 periods |
| --- | ---: | ---: |
| Original GRU with Chebyshev | 702 / 768 | 2.99 |
| Original GRU with a single physics forecast | 711 / 768 | 2.81 |
| Direct Physics 64 | 614 / 768 | 2.01 |
| Tuned rule with selective Chebyshev | 746 / 768 | 2.57 |
| Same rule with a single physics forecast | 744 / 768 | 2.78 |

The selective rule used Chebyshev at 4.25 percent of forecast origins. The difference between 746 and 744 gives the effect of selective Chebyshev at these settings.

### Noise follow-up

This test used 288 trajectories at eight settings. The high-noise run used the same trajectories with more sensor noise.

| Noise level | Method | Timely warnings / entries | Uncredited alerts per 100 periods |
| --- | --- | ---: | ---: |
| Nominal | Existing selective rule | 529 / 571 | 2.69 |
| Nominal | Chebyshev with a mean score and a noise adjustment | 532 / 571 | 1.74 |
| High | Existing selective rule | 484 / 571 | 7.07 |
| High | Single forecast with a smoothed score | 450 / 571 | 2.99 |

The smoothed rule was below five uncredited alerts per 100 periods at all eight high-noise settings. The existing selective rule met this limit at one setting. With nominal noise, the mean-score rule gave a median warning one sample later.

### Search results

The study used 76 GRU training trials and 288 tests of alert rules. It also compared random search, pruning, and eight-bit arithmetic. Pruning removes selected units from a trained network. Eight-bit arithmetic stores some values at lower numerical precision.

On the first nominal test, the differential evolution training finalist gave 552 timely warnings for 591 entries. The original Chebyshev network gave 556 timely warnings and fewer uncredited alerts. The data files include the training, pruning, and fixed-blend comparisons.

## Physics and computation time

The state estimator uses a measurement and the physics equations to estimate position and velocity. The compiled estimator gives the same Direct Physics 64 forecast counts in the tested windows.

| Method | Median time with the reference estimator | Median time with the compiled estimator |
| --- | ---: | ---: |
| GRU with Chebyshev | 4.71 milliseconds | 0.94 milliseconds |
| GRU with selective Chebyshev | 4.53 milliseconds | 0.74 milliseconds |
| Direct Physics 64 | 3.92 milliseconds | 0.23 milliseconds |

Each timing run uses a prepared measurement window. The time includes the state estimate and score. The tests use one central processing unit.

When damping and drive amplitude were unknown, differential evolution decreased the two parameter errors in the long calibration test. It gave 411 timely warnings for 523 entries. The search with several local starting points gave 414 timely warnings.

A separate search found three difficult settings for the original Chebyshev network. The network gave 84 timely warnings for 127 entries at these settings. Direct Physics 64 gave 117 timely warnings. The test used new trajectories at the selected settings.

## Results and files

| Item | Location |
| --- | --- |
| Pooled scores for the main warning tests | [Warning summary](warning_summary.csv) |
| Main study measurements and forecast inputs | [Data directory](data/) |
| Test scores, protocols, and search records | [Evidence directory](evidence/) |
| New trained network weights | [Checkpoint directory](evidence/checkpoints/) |
| Original source and network weights | [Reference directory](release/DuffingPairedWarning/) |
| File checksums | [Checksum list](SHA256SUMS.txt) |

A checkpoint is a saved set of model weights. An array file with an `.npz` extension contains numerical arrays. A checksum helps detect a change in a file.

## Repeat a test

Use Python 3.13. The measured runs used NumPy 2.3.5, SciPy 1.16.3, PyTorch 2.14.0 for the central processing unit, and Numba 0.62.1.

1. Open a copy of this directory.
2. Install the packages in [requirements.txt](requirements.txt).
3. Run the command for the test that you want to repeat.

| Task | Command |
| --- | --- |
| Check the archived files and replay a warning score | `python -B verify_study.py` |
| Regenerate simulation data | `python -B build_data.py` |
| Repeat network and alert rule searches | `python -B search_gru.py --quick` |
| Repeat searches for physics parameters and difficult cases | `python -B search_physics.py` |
| Compare the compiled and reference state estimators | `python -B observer_study.py` |
| Repeat the speed tests and pruning tests | `python -B deployment_audit.py` |
| Repeat the second nominal and high-noise tests | `python -B confirm.py` |
| Repeat alert calibration with two sensor noise levels | `python -B noise_policy.py` |
| Replay the later alert and sensor noise tests | `python -B followup.py --observer` |

A repeat run can replace files in the working copy. The saved results give the test conditions and settings. Hardware and computer load can change the timing results.

