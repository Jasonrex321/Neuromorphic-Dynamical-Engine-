# Duffing transition warnings

The experiment predicts entry into the opposite well of a driven Duffing oscillator. The input is a sequence of noisy position readings. See [Terms and measurements](TERMS.md) for the warning rule and the meaning of each measure.

## Damping drift comparison

Damping controls the loss of energy. Damping drift is a gradual change in its value.

Direct Physics 64 is the speed and warning lead reference. A gated recurrent unit (GRU) uses earlier readings and physics forecasts to calculate a score. Each method uses a threshold from separate calibration trajectories. The calibration limit was four uncredited alerts per 100 drive periods.

| Method | Moderate drift, timely warnings / entries | Stronger drift, timely warnings / entries | Uncredited alerts per 100 periods, moderate / stronger |
| --- | ---: | ---: | ---: |
| Direct Physics 64 | 635 / 798 | 585 / 830 | 3.58 / 3.42 |
| GRU with 16 direct physics forecasts | 716 / 798 | 735 / 830 | 3.61 / 4.49 |
| GRU with Chebyshev forecasts | 719 / 798 | 724 / 830 | 3.68 / 4.07 |
| Direct Physics 64 with adaptive damping | 183 / 798 | 188 / 830 | 2.34 / 2.57 |

Direct Physics 64 gave median warning leads of 15 and 14 samples in these tests. The two learned methods changed rank across alert limits. The Chebyshev comparison and the joint refinement study used the same test trajectories.

## State refinement

- The first pilot used a fixed correction and a learned correction. Both reduced timely warnings from 625 to 614 out of 701. See the [state refinement experiment](state-refinement/README.md).
- Joint training adjusted the neural network and the state correction. It increased timely warnings from 342 to 423 out of 798 against its matching baseline. Direct Physics 64 gave 635 timely warnings for these entries. See the [joint refinement experiment](joint-refinement/README.md).
- The [Chebyshev comparison](chebyshev/README.md) used the same network design, training seeds, and test trajectories for the two types of forecast.

## Alert rules and computation time

The later experiments use separate test settings. See the [evolution guide](evolution/README.md) for the full results.

- Differential evolution searched for alert settings. The tuned rule gave 746 timely warnings for 768 entries on the second nominal test.
- The same rule with one physics forecast gave 744 timely warnings. Selective Chebyshev gave two more timely warnings in this test.
- The compiled state estimator decreased the median Chebyshev pipeline time from 4.71 to 0.94 milliseconds on the test computer.
- Under high sensor noise, a smoothed alert rule reduced uncredited alerts. It also reduced the number of timely warnings.

## Repeat the experiments

Use the procedure in the directory for each experiment. The [evolution guide](evolution/README.md) includes the source, data, and commands for the later studies.

Use the [earlier exploration directory](earlier-exploration/) for the shared source and archived exploration results. Use the [team handoff release](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/releases/tag/duffing-team-handoff-v1) for the earlier solver and the clean switch test.
