# Chebyshev and direct forecast comparison

Read [Terms and measurements](../TERMS.md) before you use this procedure.

Both learned methods use the same gated recurrent unit (GRU), measurement history, and training seeds. Both use Adam, the adaptive moment estimation optimizer. Both use an observer with fixed nominal damping.

The methods differ in how they forecast the 16 sampled states. One method integrates the equations for each state. The other uses a Chebyshev polynomial to estimate the sample paths. Each method also uses a central forecast. See [the summary](../README.md) for the results.

The test uses the moderate and stronger damping drift trajectories from the joint refinement study. Calibration uses separate trajectories. The result files give scores at three alert caps. Each pair gives the frozen-threshold test score and the best result on the tested threshold grid.

## Repeat the experiment

1. Extract the Duffing Exploration Study archive. See [the summary](../README.md) for the archive.
2. Install NumPy, SciPy, PyTorch, and Numba.
3. Open the directory that contains this file.
4. Replace `/path/to/exploration` with the extracted source directory.
5. Run the command.

```bash
PYTHONPATH=/path/to/exploration:/path/to/exploration/adaptation_study:../joint-refinement \
  python refresh_duffing.py rerun.json --cache ./fresh_cache
```

The runner creates the cache directory and saves the results to the specified file. The archived results are in [results.json](results.json).
