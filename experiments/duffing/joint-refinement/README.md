# Joint refinement experiment

Read [Terms and measurements](../TERMS.md) before you use this procedure.

Two matched gated recurrent units (GRUs) use the last 16 displacement readings and the drive settings. Each network estimates position, velocity, damping, and damping uncertainty. Both train with AdamW, which is the Adam optimizer with a separate weight-decay update.

One method adds one regularized Gauss–Newton correction. It integrates backward to predict the last 11 readings. It uses the differences between predictions and measurements to adjust the state. The training process calculates gradients through the correction. Each forecast assumes constant damping during its forecast window.

Both methods forecast three weighted damping samples. The first-entry loss measures the predicted probability of the observed entry time. State and displacement losses also guide training. The training objective does not use the true damping value directly.

The tests cover moderate drift, stronger drift, and constant damping. The study uses three paired training seeds and 384 test trajectories per condition. The conditions share the random draws for starting state and measurement noise. Each condition uses a separate calibration set.

## Repeat the experiment

1. Extract the Duffing Exploration Study archive. See [the summary](../README.md) for the archive.
2. Install NumPy, SciPy, and PyTorch.
3. Install a C compiler that can build a Unix-style shared library.
4. Open the directory that contains this file.
5. Replace `/path/to/exploration` with the extracted source directory.
6. Run the first command to repeat the joint experiment.
7. Run the second command to repeat the Direct Physics 64 control.

```bash
PYTHONPATH=/path/to/exploration python run_joint.py rerun.json --cache ./fresh_cache
PYTHONPATH=/path/to/exploration python physics_control.py physics64_rerun.json --cache ./fresh_cache
```

The runner checks the numerical gradients and the warning rules. It compares the first group of reference trajectories at two error tolerances. The control reuses the moderate-drift cache from the first command.
