# Contribute to the Duffing study

## Make a change

1. Select an issue with a specific research question.
2. Create a branch for the change.
3. Record the method and the result.
4. Run the documentation and experiment checks.
5. Open a pull request with the results and reproduction steps.

## Record an experiment

Record the oscillator equations, parameters, time step, and sensor noise. Record the random seeds and alert thresholds. A random seed gives a repeatable sequence of random values.

Use separate trajectories for training, calibration, and testing. Use the same test trajectories for each method in a direct comparison. Record timely warnings, warning lead, uncredited alerts, and computation time. Keep results from tests that give poor performance.

Use the [experiment guide](experiments/duffing/README.md) for the current comparisons. Use [Terms and measurements](experiments/duffing/TERMS.md) for the names of the methods and measures.

## Write documentation

Use ASD-STE100 Simplified Technical English. Use the same term for the same item. Give the full term before its abbreviation. Use short sentences. Use one instruction per sentence in a procedure.

Give the source for a published result. Identify each result from this project. Give the assumptions and test conditions for each result.

## Store experiment files

Keep source code, test settings, and the evidence that supports the reported results. Put generated caches and local software environments outside the committed files. Keep credentials and restricted data outside the repository.

Use the [earlier literature guide](docs/literature/PHASE0_READING_GUIDE.md) for the source list from the original research plan.

## Check a change

1. Run `python scripts/check_docs.py` from the repository root.
2. Run the check for the changed experiment.
3. Record the command and the result in the pull request.

The documentation check examines links and the earlier literature catalog. The experiment checks examine the saved data and warning results.
