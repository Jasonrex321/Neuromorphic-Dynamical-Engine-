# Contribute to the Duffing study

## Make a change

1. Select a research question.
2. Create a branch for the change.
3. Record the method and the results.
4. Do the applicable checks.
5. Open a pull request.

## Record a test

Record the oscillator equations, parameter values, time step, and sensor noise. Record the random seeds and alert thresholds. A random seed gives a repeatable sequence of random values.

Use separate trajectories for training, calibration, and testing. Use the same test trajectories for each method in a direct comparison. Record timely warnings, warning lead, uncredited alerts, and computation time. Include results that show a decrease in performance.

Keep the source code, test settings, and data that support the results. Put temporary files and local software environments outside the repository.

## Write documentation

Use [ASD-STE100 Simplified Technical English](https://www.asd-ste100.org/). Use the same technical term for the same item. Give the full term before its abbreviation. Write one instruction in each procedural sentence.

Give the test conditions with each result. Add a link to the data or reference. Use [Terms and measurements](experiments/duffing/TERMS.md) for the names of methods and measures.

## Check a change

1. Run `python scripts/check_docs.py` from the repository root.
2. Run the check for the changed experiment.
3. Record the commands and results in the pull request.

The documentation check examines links and the literature catalog. The experiment checks examine the saved files and warning results.
