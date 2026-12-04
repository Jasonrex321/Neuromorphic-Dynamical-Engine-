# Duffing research roadmap

## Current objective

Predict the next entry into the opposite well of a driven Duffing oscillator. Use noisy position readings as input. Measure warning lead and the number of uncredited alerts.

## Completed work

- Generate and check reference trajectories.
- Compare physics forecasts with neural network warnings.
- Test changes to the state estimate and the training procedure.
- Compare direct forecasts with Chebyshev forecasts.
- Measure the effect of new alert rules and compile the state estimator.
- Record results for different sensor noise levels and damping changes.

See the [experiment guide](experiments/duffing/README.md) for the measured results. See the [evolution guide](experiments/duffing/evolution/README.md) for code, data, and test commands.

## Open research questions

- Can a warning rule catch more switches under high sensor noise at the same alert limit?
- When does Direct Physics 64 give better warnings than the neural network?
- How much do the warning results change when the sensor or the oscillator is different?

Use separate calibration and test trajectories to answer these questions. Record computation time, alert rate, and warning lead for each method.

## Earlier research

The earlier plan examined a model of changes in visual perception. It also examined methods to describe nonlinear motion with linear operators. The [earlier specification](PHASE1_SPECIFICATION.md) and the [literature guide](docs/literature/PHASE0_READING_GUIDE.md) record that work.

