# State refinement experiment

An extended Kalman filter estimates position and velocity from 16 displacement readings. The fixed correction makes one regularized Gauss-Newton step. The Chebyshev forecast moves its samples to the corrected state. It uses the covariance from the original estimate.

The learned correction uses a gain from zero to one. It learns the gain from the hidden state of a gated recurrent unit. The direction of the correction and the network weights stay fixed during gain training. Adam adjusts the gain.

The test uses 320 separate trajectories. The known-damping test gives the predictor the true constant damping. The hidden-damping test gives it a nominal value of 0.20. Both use the same trajectories and measurement noise.

The [saved results](results.json) include timely warnings, state errors, uncredited alerts, and entry-time errors. The entry-time error applies when the central forecast and the reference trajectory both show entry in the forecast window.

## Results

| Method | Damping known: timely warnings of 701 | Damping hidden: timely warnings of 701 |
| --- | ---: | ---: |
| Single forecast, no correction | 663 | 625 |
| Single forecast, fixed correction | 658 | 614 |
| Single forecast, learned correction | 659 | 614 |
| Chebyshev forecast, no correction | 655 | 610 |
| Chebyshev forecast, fixed correction | 647 | 605 |

The corrections did not increase timely warnings in these tests. Some of them decreased the rate of uncredited alerts.

## Reproduce the test

1. Install NumPy, SciPy, and PyTorch.
2. Open this directory in a terminal that supports Bash syntax.
3. Run the command.

```bash
PYTHONPATH=../earlier-exploration python run_refinement.py ../earlier-exploration rerun.json
```

The program checks the numerical gradients and warning rules. It also checks that later measurements do not change earlier predictions.

See [Terms and measurements](../TERMS.md) for the state correction and warning rules.
