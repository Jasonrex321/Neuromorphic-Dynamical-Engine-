# Chebyshev and direct forecast comparison

The two methods use the same gated recurrent unit design, measurement history, and training seeds. Both use Adam for training. The state estimator uses fixed damping for both methods.

One method solves the equations for each of 16 sampled states. The other method uses a Chebyshev polynomial to estimate forecasts for the sampled states. Both methods also use a forecast from the estimated state.

The test uses the moderate and stronger damping drift trajectories from the joint refinement study. It uses separate calibration trajectories. The results give warning scores at three alert limits.

## Results

These results use the calibration limit of four uncredited alerts per 100 drive periods.

| Method | Timely warnings, moderate drift | Alerts per 100 periods, moderate drift | Timely warnings, stronger drift | Alerts per 100 periods, stronger drift |
| --- | ---: | ---: | ---: | ---: |
| Network with Chebyshev forecasts | 719 / 798 | 3.68 | 724 / 830 | 4.07 |
| Network with 16 direct forecasts | 716 / 798 | 3.61 | 735 / 830 | 4.49 |

Neither method was better at both drift levels. The Chebyshev forecasts gave no clear gain over the direct forecasts.

## Reproduce the test

1. Install NumPy, SciPy, PyTorch, and Numba.
2. Open this directory in a terminal that supports Bash syntax.
3. Run the command.

```bash
PYTHONPATH=../earlier-exploration:../earlier-exploration/adaptation_study:../joint-refinement \
  python refresh_duffing.py rerun.json --cache ./fresh_cache
```

The program creates the data cache and saves the results. See the [saved results](results.json) and [Terms and measurements](../TERMS.md).
