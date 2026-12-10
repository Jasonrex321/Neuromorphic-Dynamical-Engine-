# Earlier Duffing exploration

This directory contains shared source code and earlier results. The state refinement, joint refinement, and Chebyshev experiments use this source code.

The earlier tests used higher sensor noise, missing readings, and irregular sample times. The tests also examined changes in periodic motion and motion in two coupled oscillators.

The [runs directory](runs/) contains the test settings and results. The array files contain measurements, predictions, or scores. The checkpoint files contain trained network weights.

## Check the saved results

1. Install the packages in [requirements.txt](../evolution/requirements.txt).
2. Open a terminal in this directory.
3. Run `python -B exploration_study/verify_exploration.py runs/exploration_v1`.
4. Run `python -B exploration_study/verify_followups.py runs`.

The saved records use Windows path separators. Thus the commands in steps 3 and 4 run on Windows, but fail on Linux and macOS with a missing file error.

See the [experiment guide](../README.md) for the later tests. See [Terms and measurements](../TERMS.md) for the warning rules.
