# Duffing switch warnings

## Research question

Can noisy position readings give an early warning of a switch in a driven, damped Duffing oscillator? We test this question with simulated data.

The oscillator has two wells of potential energy. A periodic force drives the motion. Damping removes energy. A switch occurs when the oscillator enters the opposite well.

The predictor uses position readings up to the current sample. It gives a warning score for entry into the opposite well. A warning is timely if it starts 4 to 16 samples before entry. One drive period has 16 samples.

## Answer

Yes, for this simulated system at the nominal sensor noise. With a tuned alert rule, both methods gave a timely warning for 95 to 96 percent of switches.

- The test showed no clear difference in timely warnings between the neural network and the direct physics forecast.
- The neural network gave fewer uncredited alerts.
- The direct physics forecast warned earlier and used less computation time.
- The Chebyshev forecasts gave no measurable gain over a single physics forecast.
- At the higher sensor noise, the selective Chebyshev rule and its single-forecast version gave more uncredited alerts than the limit of five.

## Main result

The [fairness test](experiments/duffing/evolution/fairness-test/README.md) tuned the alert rule for both methods. It then scored both on 720 new trajectories with 1,466 eligible switches. The sensor noise was nominal.

| Method with tuned alert rule | Timely warnings out of 1,466 | Share | Uncredited alerts per 100 drive periods | Median lead in samples |
| --- | ---: | ---: | ---: | ---: |
| Gated recurrent unit with a single physics forecast | 1,406 | 95.9% | 2.19 | 12 |
| Direct Physics 64 | 1,397 | 95.3% | 2.88 | 14 |

| Network minus Direct Physics 64 | Difference | 95 percent interval |
| --- | ---: | --- |
| Timely recall, percentage points | +0.61 | -0.40 to +1.63 |
| Uncredited alerts per 100 drive periods | -0.69 | -1.06 to -0.35 |

The recall interval includes zero. This result does not show that the two methods are equal. The network had the higher recall at seven of nine oscillator settings. Direct Physics 64 had the higher recall at the other two.

Direct Physics 64 makes forecasts from 64 possible starting states. A gated recurrent unit uses earlier readings to calculate a score.

## What the tests showed about each part

| Part | Result |
| --- | --- |
| Alert rule | Tuning had the largest effect. Direct Physics 64 increased from 1,191 to 1,397 timely warnings on the fairness test, with more uncredited alerts (1.58 to 2.88). The network increased from 1,353 to 1,406. |
| Selective Chebyshev | On the fairness test, it gave 1,408 timely warnings. The same rule with a single forecast gave 1,407. The recall difference was +0.07 percentage points (-0.14 to +0.28). |
| Chebyshev or direct forecasts as network inputs | [Neither was better at both damping drift levels](experiments/duffing/chebyshev/README.md). |
| Correction of the state estimate | [Fixed corrections did not increase timely warnings](experiments/duffing/state-refinement/README.md). |
| Correction during training | [Timely warnings increased under damping drift](experiments/duffing/joint-refinement/README.md), but stayed much lower than for Direct Physics 64. |

### Correction to the earlier comparison

An earlier test with 768 eligible switches compared a tuned network rule (746 timely warnings) with the published Direct Physics 64 rule (614). That comparison was not fair, because only the network had a tuned alert rule. Use the fairness test to compare the two methods.

On the earlier test, the original network with Chebyshev forecasts gave 702 timely warnings with 2.99 uncredited alerts per 100 drive periods. With only a tuned alert rule, it gave 743 with 2.15. The selective Chebyshev rule gave 746 with 2.57.

## Sensor noise

Nominal noise has a standard deviation of 10 percent of the reference position scale. High noise uses 25 percent.

| High-noise test | Timely warnings | Share | Uncredited alerts per 100 drive periods |
| --- | ---: | ---: | ---: |
| Tuned rule with selective Chebyshev, earlier trajectories | 679 / 768 | 88.4% | 7.29 |
| Tuned rule with a single forecast, earlier trajectories | 679 / 768 | 88.4% | 7.29 |
| Single forecast with a smoothed score, follow-up trajectories | 450 / 571 | 78.8% | 2.99 |

The two parts of this table use different trajectories. We did not test the tuned Direct Physics 64 rule at high noise.

## Computation time

With the compiled state estimator, the median time to calculate one score was:

| Method | Milliseconds |
| --- | ---: |
| Direct Physics 64 | 0.23 |
| Gated recurrent unit with a single physics forecast | 0.71 |
| Gated recurrent unit with selective Chebyshev | 0.74 |

These times come from one central processing unit thread on one computer.

## Limits

- All data are simulated. We did not test a physical oscillator.
- The idea for the fairness test came from a look at the earlier test set.
- The fairness test used the same nine oscillator settings as the earlier test, with new random seeds.
- The fairness test used only the nominal sensor noise.

## Experiment files

| Item | Location |
| --- | --- |
| Methods, equations, comparisons, and test limits | [Experiment guide](experiments/duffing/README.md) |
| Test that tuned both alert rules | [Fairness test](experiments/duffing/evolution/fairness-test/README.md) |
| Code, saved results, and test commands | [Evolution study](experiments/duffing/evolution/README.md) |
| Technical terms, units, and result fields | [Terms and measurements](experiments/duffing/TERMS.md) |
| Reference solver, reference data, and clean switch test | [Duffing team handoff release](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/releases/tag/duffing-team-handoff-v1) |
| Project sources and citation file | [Bibliography](docs/literature/BIBLIOGRAPHY.md) |
| Earlier two-choice simulation | [Two-choice competition model](simulations/two_choice/README.md) |
| Open questions and earlier research | [Research roadmap](ROADMAP.md) |

The repository name comes from an earlier research plan about neuromorphic models. The current study is the Duffing study above.
