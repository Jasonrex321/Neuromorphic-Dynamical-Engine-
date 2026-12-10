# Duffing research roadmap

## Current objective

Predict entry into the opposite well of a driven Duffing oscillator. Use noisy position readings. Measure timely warnings, warning lead, uncredited alerts, and computation time.

## Completed tests

- Check reference trajectories and switch times.
- Compare direct physics forecasts and neural network warnings.
- Test changes to the state estimate and the training procedure.
- Compare direct forecasts and Chebyshev forecasts.
- Test network settings, alert rules, and physics parameter estimates.
- Measure the time to make a score with the compiled state estimator.
- Compare the network and Direct Physics 64 with a tuned alert rule for each.

See the [experiment guide](experiments/duffing/README.md) for the results and the [evolution study](experiments/duffing/evolution/README.md) for the test files.

## Open questions

- Can a warning rule give more timely warnings at the same alert rate when sensor noise increases?
- How does the tuned Direct Physics 64 rule perform at high sensor noise?
- At which oscillator settings does Direct Physics 64 give more timely warnings, and why?
- How much do the results change when the oscillator or the sensor changes?
- Do the results hold for measurements from a physical oscillator?

Use separate trajectories for calibration and testing. Calculate the same measures for each method. Give each method the same kind of alert rule.

## Earlier research

The earlier plan examined changes in visual perception, neural network units with a quantum-tunneling activation function, and Koopman analysis. The current study does not use these parts. See the [earlier research plan](PHASE1_SPECIFICATION.md), the [earlier benchmark results](QT_KOOPMAN_PHASE0.md), and the [literature guide](docs/literature/PHASE0_READING_GUIDE.md).
