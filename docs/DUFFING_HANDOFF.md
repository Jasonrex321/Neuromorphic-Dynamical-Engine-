# Duffing team handoff

I built the Julia solver and data package so the team could compare models against the same physical experiment. Everything starts from the driven Duffing equation

```text
x'     = v
v'     = x - x^3 - 0.2 v + A cos(theta)
theta' = 1.2
```

I used a double-well system because it gives us a transition we can label directly from the simulated position. I defined the left core as `x <= -0.4` and the right core as `x >= +0.4`. Between the cores I retain the last visited well. This makes a switch an entry into the opposite core. A brief excursion across zero can return to the original well without producing an opposite-core entry.

## Why I built it this way

| Decision | My reason |
| --- | --- |
| Qualify two Julia solvers against a refined reference | Solver success only tells me the integration completed. I wanted evidence that the sample values and forecast windows met the accuracy checks. DP8 is a practical default. The independent IRK realization and refined references let us test solver sensitivity. |
| Keep data and code versions identifiable | I record the parameters, split IDs, environment and SHA-256 digests so a teammate can check exactly which data and code produced a result. |
| Keep amplitude and trajectory families distinct | Amplitude changes the transition rate. Overlapping windows share most of their information, so I split whole initial-state families and keep the paired solver versions in the same partition. |
| Put training windows and the full raw reference in separate downloads | The four accepted HDF5 training files together take about 5.38 MB. The raw HDF5 archive is about 952.5 MB and contains diagnostic tails. I want everyone to be able to export examples without downloading the raw archive first. |
| Keep separate position and switch metrics | A low position error can still miss the transition a user is waiting for. In our clean comparison, tanh had the lower position error and the physics model had the lower switch error. |

## Get the data and run the checks

1. Open the [Duffing handoff release](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/releases/tag/duffing-team-handoff-v1). Extract `duffing-handoff-source-v1.zip` into a new folder. Use this copy of the source when checking the original source hashes.
2. Extract `duffing-pilot-training-v1.zip` at the repository root. The expected result is `DuffingNumIntegrate/data/accepted-pilot/ACCEPTED.json` alongside the original manifest and all four training files. The release also supplies `SHA256SUMS.txt`.
3. On Windows, open `DuffingNumIntegrate/START HERE.cmd` with Docker Desktop running. In **Use the data**, select a drive amplitude and solver. Create a training export. Or use Python 3.11+ from the repository root:

   ```sh
   python -m pip install -r DuffingNumIntegrate/engine/DuffingReference/requirements-readback.txt
   python DuffingNumIntegrate/app/cli.py --export 0.3 --solver dp8
   ```

4. For the full audit, download `raw.h5` into `DuffingNumIntegrate/data/accepted-pilot/` and run:

   ```sh
   python DuffingNumIntegrate/app/cli.py --check
   python -m unittest discover -s DuffingNumIntegrate/tests -v
   ```

5. To inspect the clean benchmark, extract `duffing-phase2-evidence-v1.zip` at the repository root. Then run the Python audit below. It checks the saved artifacts against the locked digests and recomputes the clean headline scores from the saved predictions.

   ```sh
   python scripts/check_duffing_benchmark.py
   ```

The Julia model fit, source fixture reproduction, and independent Mathematica checks have their own commands in the [benchmark README](../Phase_0_Reading_Pack/Phase1_Review/phase2_reservoir/README.md). I keep third-party reference inputs linked to their upstream sources.

## What the data means

**Accepted solver pilot.** I qualified 32 starting cases and exported 1,378 paired window identities, with one realization per solver for each identity. A history has 256 samples of position, drive cosine, and drive sine. The targets are the next 256 positions. The reader keeps clean velocity available for numerical diagnostics. The accepted manifest identifies the windows that passed. Raw tails outside those windows are diagnostic records.

**Clean model benchmark.** We generated a separate 320-trajectory dataset with 128 training, 64 validation, and 128 test trajectories at `A = 0.30`. The model sees 16 readings spaced by one-sixteenth of the drive period and the known phase. The forecast has 16 points over the next period. There were 506 eligible test windows, 139 switch windows, and 102 test trajectories with a switch window. I keep the accepted pilot and this benchmark separate because they have different purposes and sample counts.

| Clean model | Balanced switch error | Position RMSE |
| --- | ---: | ---: |
| Duffing equation with estimated velocity | 1.50% | 0.0967 |
| Tanh reservoir | 1.85% | 0.0603 |
| Tunnelling-inspired reservoir | 8.88% | 0.1532 |

Balanced switch error averages the miss rate on switch windows and the false alarm rate on stay windows, with trajectory-level averaging. QT increased that error by 7.03 percentage points. The paired 95% interval for the increase was 5.05 to 9.12 points. The prespecified rule closed the QT branch for this benchmark. The conditional `A = 0.35` transfer experiment did not run.

I want the next comparison to answer whether the tanh model can trigger an action in time from imperfect measurements. I propose that we [agree on the warning protocol](WARNING_EXPERIMENT.md) before looking at a new holdout. Owen and Pranav can use the data and label checks. Jack and Bryson can use the common model interface and scoring rules. I will bring the results and independent checks together for the presentation.
