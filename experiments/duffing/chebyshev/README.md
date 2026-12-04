# Chebyshev and direct forecast comparison

Both methods use the same gated recurrent unit design, measurement history, and training seeds. Both use Adam for training. The state estimator uses the same fixed damping value for both methods.

One method integrates the physics equations for each of 16 sampled states. The other method uses a Chebyshev polynomial to estimate the paths for these states. Each method also uses the forecast from the estimated state.

The test uses the moderate and stronger damping drift trajectories from the joint refinement study. The calibration trajectories are separate. The result files contain scores at three alert limits.

## Repeat the experiment

1. Install NumPy, SciPy, PyTorch, and Numba.
2. Open this directory in a shell that supports the command syntax below.
3. Run the command.

```bash
PYTHONPATH=../earlier-exploration:../earlier-exploration/adaptation_study:../joint-refinement \
  python refresh_duffing.py rerun.json --cache ./fresh_cache
```

The runner creates the data cache and saves the results. See the [archived results](results.json) and [Terms and measurements](../TERMS.md).
