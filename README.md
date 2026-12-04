# Duffing switch warnings

## Research objective

Predict when a driven Duffing oscillator enters the opposite well. Use noisy position measurements to make each prediction.

A Duffing oscillator is a model of a system with nonlinear motion. This experiment uses two stable positions. Each stable position is in a well of potential energy. A periodic force adds energy. Damping removes energy.

The research question is simple. Which method gives a timely warning when the measurements or model parameters have errors?

## How the experiment works

1. Generate reference trajectories with a numerical solver.
2. Add simulated sensor noise to the position measurements.
3. Estimate position and velocity from the available measurements.
4. Predict a switch with the physics model or with a neural network.
5. Count timely warnings and uncredited alerts on separate test trajectories.

A warning is timely if it starts 4 to 16 samples before entry into the opposite well. A sample is one sensor reading. The scoring procedure gives at most one credit for each entry. It also counts alerts that do not qualify for credit.

## What we found

- Direct Physics 64 uses the physics equations to make 64 forecasts. It is the reference method for warning lead and computation time.
- A gated recurrent unit is a neural network that uses information from earlier measurements. It gave more timely warnings than Direct Physics 64 in the two published damping drift tests.
- A Chebyshev polynomial gives an approximation of how nearby states move. In one test, selective use of this approximation added two timely warnings to the same alert rule.
- A rule that uses several consecutive scores can decrease the number of uncredited alerts. High sensor noise still causes a trade-off between timely warnings and uncredited alerts.

## Start here

| Item | Location |
| --- | --- |
| Experiment methods, results, and limits | [Duffing transition warnings](experiments/duffing/README.md) |
| Terms and measurements | [Duffing glossary](experiments/duffing/TERMS.md) |
| Alert rules, state estimator, and raw results | [Evolution and alert rule experiments](experiments/duffing/evolution/README.md) |
| Reference solver, data, and clean switch test | [Duffing team handoff release](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/releases/tag/duffing-team-handoff-v1) |
| Current research tasks and earlier work | [Research roadmap](ROADMAP.md) |

