# Duffing transition warnings

This experiment uses simulated position readings to predict entry into the opposite well. The tests use separate trajectories for calibration and evaluation. See [Terms and measurements](TERMS.md) for the scoring rules.

## Main result

In the [extended study](evolution/extended-study/README.md), every tunable part of both methods was searched on development data. Both alert rules were held to the same cap of four uncredited alerts per 100 drive periods on calibration data. On 2,880 new trajectories with 5,887 eligible switches at nominal noise, the neural network gave 5,745 timely warnings and Direct Physics with 16 forecasts gave 5,718. The recall difference was +0.46 percentage points (95 percent interval +0.10 to +0.82). The network gave 2.24 uncredited alerts per 100 drive periods, against 3.46 (difference -1.22, interval -1.38 to -1.07). By the criteria stated before the test, the network gave more timely warnings and fewer uncredited alerts. The recall difference is small, and the development was adaptive.

In the earlier [fairness test](evolution/fairness-test/README.md), each method had a tuned threshold, gap and persistence. The neural network and Direct Physics 64 gave timely warnings for 1,406 and 1,397 of 1,466 switches. That test showed no clear difference in recall. The network gave fewer uncredited alerts. Direct Physics 64 warned two samples earlier at the median.

The other tests on this page were made during development. In most of them, Direct Physics 64 had a single alert threshold and no persistence or hysteresis. Do not use those tests to rank the network against Direct Physics 64.

## Model and measurements

The reference solver calculates displacement and velocity from these equations.

```text
dx/dt = v
dv/dt = x - x^3 - gamma * v + A * cos(omega * t + phi)
```

Here, `x` is displacement, `v` is velocity, and `t` is time. All quantities in these equations have no units. See [Units](TERMS.md#units) for the conversion to a physical oscillator. The damping coefficient is `gamma`. The drive amplitude is `A`. The drive angular frequency is `omega`. The initial drive phase is `phi`.

The simulations add noise to the reference position samples. The predictor uses the noisy samples. The scoring procedure uses the reference samples to identify switches.

## Damping drift

Damping controls the loss of energy. Damping drift is a gradual change in its value. The limit during calibration was four uncredited alerts per 100 drive periods.

| Method | Timely warnings, moderate drift | Timely warnings, stronger drift | Uncredited alerts per 100 periods, moderate drift | Uncredited alerts per 100 periods, stronger drift |
| --- | ---: | ---: | ---: | ---: |
| Direct Physics 64 | 635 / 798 | 585 / 830 | 3.58 | 3.42 |
| Gated recurrent unit with 16 direct physics forecasts | 716 / 798 | 735 / 830 | 3.61 | 4.49 |
| Gated recurrent unit with Chebyshev forecasts | 719 / 798 | 724 / 830 | 3.68 | 4.07 |
| Direct Physics 64 with adaptive damping | 183 / 798 | 188 / 830 | 2.34 | 2.57 |

The alert limit applies to calibration data. Some rates on the test data are above four. The adaptive damping result depends strongly on its threshold: a threshold selected from the test data gave 514 timely warnings under moderate drift. That value is a diagnostic only.

Direct Physics 64 gave median warning leads of 15 and 14 samples. The [Chebyshev comparison](chebyshev/README.md) uses the same oscillator settings and test trajectories as the [joint refinement study](joint-refinement/README.md).

## State refinement

The [state refinement experiment](state-refinement/README.md) tested two corrections to the state estimate. When the damping was hidden from the predictor, both corrections decreased timely warnings from 625 to 614 for 701 eligible switches.

The [joint refinement experiment](joint-refinement/README.md) used a correction during training. Timely warnings increased from 342 to 423 for 798 eligible switches. Direct Physics 64 gave 635 timely warnings for the same switches.

## Alert rules and computation time

The [evolution study](evolution/README.md) uses different test trajectories. It gives the results for the searches, physics parameter estimates, alert rules, and compiled state estimator.

On the second nominal-noise test, the tuned alert rule with selective Chebyshev gave 746 timely warnings for 768 eligible switches. The same alert rule with a single physics forecast gave 744. At the higher noise level, both gave 679 timely warnings with 7.29 uncredited alerts per 100 drive periods. This rate is above the limit of five.

The [fairness test](evolution/fairness-test/README.md) tuned the alert rule for both the gated recurrent unit and Direct Physics 64 and scored them on new trajectories. The tuned rules gave 1,406 and 1,397 timely warnings for 1,466 eligible switches. The recall difference was +0.61 percentage points (95 percent interval -0.40 to +1.63). The gated recurrent unit gave 2.19 uncredited alerts per 100 drive periods, against 2.88.

On a subsequent high-noise test, a single-forecast rule with a smoothed score decreased the rate of uncredited alerts from 7.07 (selective Chebyshev rule) to 2.99 per 100 drive periods. Timely warnings decreased from 484 to 450 for 571 eligible switches.

## Reproduce a test

Use the procedure for the applicable experiment. The [earlier exploration guide](earlier-exploration/README.md) gives the location of the shared source and earlier results. The [team handoff release](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/releases/tag/duffing-team-handoff-v1) contains the reference solver and the clean switch test.
