# Chebyshev and direct forecast comparison

The two methods use the same gated recurrent unit design, measurement history, and training seeds. Both use Adam for training. The state estimator uses fixed damping for both methods.

One method solves the equations for each of 16 sampled states. The other method uses a Chebyshev polynomial to estimate forecasts for the sampled states. Both methods also use a forecast from the estimated state.

The test uses the moderate and stronger damping drift trajectories from the joint refinement study. It uses separate calibration trajectories. The results give warning scores at three alert limits.

## Reproduce the test

1. Install NumPy, SciPy, PyTorch, and Numba.
2. Open this directory in a terminal that supports Bash syntax.
3. Run the command.

```bash
PYTHONPATH=../earlier-exploration:../earlier-exploration/adaptation_study:../joint-refinement \
  python refresh_duffing.py rerun.json --cache ./fresh_cache
```

The program creates the data cache and saves the results. See the [saved results](results.json) and [Terms and measurements](../TERMS.md).
