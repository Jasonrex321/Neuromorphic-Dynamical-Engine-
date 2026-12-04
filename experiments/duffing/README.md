# Duffing transition warnings

The Duffing oscillator is a model of a system that moves between two stable positions. These positions are in two wells of potential energy. Damping removes energy from the motion. A periodic driving force adds energy to the motion.

The warning methods use noisy position measurements to predict entry into the opposite well. Read [Terms and measurements](TERMS.md) for the model, the warning rules, and the meaning of each result.

## Current comparison

I kept the regular pipeline. Direct Physics 64 is our speed and lead-time reference. For the tested drift conditions, I prefer the gated recurrent unit (GRU) with 16 direct forecasts. A GRU is a neural network that can retain information from earlier measurements.

The [Chebyshev refresh](chebyshev/README.md) compares the same GRU architecture and training seeds with Chebyshev or direct forecast features. The results below use the calibration cap of four uncredited alerts per 100 drive periods. Realized holdout rates can exceed that calibration cap.

| Method | Moderate drift, timely / eligible | Stronger drift, timely / eligible | Uncredited alerts per 100 periods, moderate / stronger | Median time on a central processing unit (milliseconds) |
|---|---:|---:|---:|---:|
| Direct Physics 64 | 635 / 798 | 585 / 830 | 3.58 / 3.42 | 0.25 |
| GRU + 16 direct physics forecasts | 716 / 798 | 735 / 830 | 3.61 / 4.49 | 0.68 |
| GRU + Chebyshev | 719 / 798 | 724 / 830 | 3.68 / 4.07 | 0.88 |
| Direct Physics 64 with adaptive damping | 183 / 798 | 188 / 830 | 2.34 / 2.57 | 0.23 |

Both GRUs improved timely recall over Direct Physics 64 at these operating points. Direct Physics 64 warned earlier, with median leads of 15 and 14 samples across the two conditions. Chebyshev and direct features traded places across alert budgets. The adaptive result is specific to the estimator and threshold protocol that we tested. The refresh reused the held-out trajectories from the joint refinement experiment, so the two studies do not provide independent confirmation.

## Refinement experiments

- [State refinement pilot](state-refinement/README.md). The fixed correction and learned gain both reduced timely warnings under hidden damping from 625 to 614 out of 701.
- [Joint refinement](joint-refinement/README.md). Joint training improved moderate-drift warnings from 342 to 423 out of 798 relative to its matched GRU. Direct Physics 64 caught 635 of those same 798 entries. I retained refinement as an experimental result.

## Reproduce

Each experiment directory contains the runner, results, and its command. Download and extract the companion [Duffing Exploration Study](https://chatgpt.com/library?file_id=libfile_f047df1660088191be1f8c24a3c25d6d&account_id=personal) for the shared observer, forecast and scoring code. For the refresh, point the joint-experiment import path at the checked-in `joint-refinement` directory. The first run regenerates the required reference trajectories.

The earlier clean-switch Julia solver and reference data are in the [team handoff release](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/releases/tag/duffing-team-handoff-v1).

The checked-in result files contain the archived runs. New runs include the calibration thresholds in the test sweep. Read [Terms and measurements](TERMS.md) for the scope of this change.
