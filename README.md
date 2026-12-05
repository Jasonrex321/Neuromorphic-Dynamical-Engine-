# Duffing switch warnings

## Research objective

Can noisy position readings give an early warning of a switch in a driven, damped Duffing oscillator? We test this question with simulated data.

The oscillator has two wells of potential energy. A periodic force drives the motion. Damping removes energy. A switch occurs when the oscillator enters the opposite well.

The predictor uses position readings up to the current sample. It gives a warning score for entry into the opposite well. A warning is timely if it starts 4 to 16 samples before entry.

## Results

The second nominal-noise test had 768 eligible switches in 360 trajectories. The methods used the same test trajectories.

| Method | Timely warnings | Uncredited alerts per 100 drive periods | Median lead in samples |
| --- | ---: | ---: | ---: |
| Direct Physics 64 | 614 | 2.01 | 15 |
| Original gated recurrent unit with Chebyshev forecasts | 702 | 2.99 | 12 |
| Tuned alert rule with a single physics forecast | 744 | 2.78 | 12 |
| Tuned alert rule with selective Chebyshev forecasts | 746 | 2.57 | 12 |

Direct Physics 64 makes forecasts from 64 possible starting states. A gated recurrent unit uses earlier readings to calculate a score. A Chebyshev polynomial estimates how nearby starting states move.

Differential evolution selected the settings for the tuned alert rule. The rule used the Chebyshev score at 4.25 percent of available forecast origins. With the same rule and only one physics forecast, the test gave two fewer timely warnings. With high sensor noise, both versions gave 679 timely warnings in the same 768 switches.

## Experiment files

| Item | Location |
| --- | --- |
| Methods, comparisons, and test limits | [Experiment guide](experiments/duffing/README.md) |
| Code, saved results, and test commands | [Evolution study](experiments/duffing/evolution/README.md) |
| Technical terms and result fields | [Terms and measurements](experiments/duffing/TERMS.md) |
| Reference solver, reference data, and clean switch test | [Duffing team handoff release](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/releases/tag/duffing-team-handoff-v1) |
| Project sources and citation file | [Bibliography](docs/literature/BIBLIOGRAPHY.md) |
| Open questions and earlier research | [Research roadmap](ROADMAP.md) |
