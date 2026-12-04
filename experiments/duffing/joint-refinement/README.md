# Joint refinement experiment

Two matched gated recurrent units use 16 displacement readings and the drive settings. The networks estimate position, velocity, damping, and damping uncertainty. Both use AdamW for training.

One method adds a regularized Gauss-Newton correction. It integrates backward to estimate the last 11 readings. It uses measurement residuals to correct the state. Training uses gradients through the correction. Each forecast uses constant damping during its forecast window.

Both methods use three weighted damping samples to make forecasts. The first-entry loss measures the estimated probability of the observed entry time. State and displacement losses also guide training. The loss uses no direct measurement of damping.

The study uses three paired training seeds and 384 test trajectories per condition. It tests moderate drift, stronger drift, and constant damping. The conditions use the same random values for starting state and measurement noise. They use separate calibration sets.

## Reproduce the test

1. Install NumPy, SciPy, and PyTorch.
2. Install a C compiler that can build a Unix shared library.
3. Open this directory in a terminal that supports Bash syntax.
4. Run the first command to repeat the joint experiment.
5. Run the second command to repeat the Direct Physics 64 control.

```bash
PYTHONPATH=../earlier-exploration python run_joint.py rerun.json --cache ./fresh_cache
PYTHONPATH=../earlier-exploration python physics_control.py physics64_rerun.json --cache ./fresh_cache
```

The program checks the numerical gradients and warning rules. It compares the first group of reference trajectories at two error tolerances. The control uses the moderate-drift cache from the joint experiment.

See the [saved results](results.json), [Direct Physics 64 control](physics64_moderate.json), and [Terms and measurements](../TERMS.md).
