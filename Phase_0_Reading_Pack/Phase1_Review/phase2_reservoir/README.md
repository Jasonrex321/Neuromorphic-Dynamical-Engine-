
# Duffing switch forecasting

Given 16 position readings and the known drive phase, does a tunneling-inspired activation reduce one-period switch-prediction error compared with a standard tanh reservoir?

Owen and Pranav own the shared data and independent numerical checks. Bryson and Jack own the model fits and scores. The teams cross-review the event labels, inputs and frozen model settings before using the result.

## Locked primary result

At amplitude 0.30, the QT reservoir had 8.88% balanced switch error and tanh had 1.85%. QT increased error by 7.03 percentage points. The 95% paired trajectory-bootstrap interval for that increase was 5.05 to 9.12 points. The test contained 506 windows drawn from 128 trajectories and 139 switch windows. Under the prespecified rule, this closes the QT branch for this benchmark. The 0.35 transfer stage was conditional on advancement.

| Model | Balanced switch error | Position RMSE |
| --- | ---: | ---: |
| Duffing equation with estimated velocity | 1.50% | 0.0967 |
| Tanh reservoir | 1.85% | 0.0603 |
| QT reservoir | 8.88% | 0.1532 |
| Sigmoid direct | 28.40% | 0.4064 |
| Sigmoid rollout-fit Koopman | 30.24% | 0.4210 |
| Persistence | 50.00% | 0.8140 |

Mathematica agreed on event labels and window eligibility for all 192 validation and test trajectories. The largest position difference was 3.44 × 10⁻¹⁰. The upstream QT script and Julia both gave a Mackey–Glass MSE of 4.20692 × 10⁻⁵ over 500 samples and 0.022416 over 2,000 samples. The paper reports 4.2 × 10⁻⁵ for 2,000 samples. The 1% test compared Julia with the captured upstream script output. [Published paper](https://arxiv.org/html/2503.07681v1#S5.SS4)

See the JSON artifacts under runs/primary for the lock, verification and every held-out prediction.

I packaged the frozen run and the Phase 1 comparison fixture in
`duffing-phase2-evidence-v1.zip` on the
[handoff release](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/releases/tag/duffing-team-handoff-v1).
Extract it at the repository root. Run `python scripts/check_duffing_benchmark.py`
from that root to check the stored artifacts and recompute the clean scores
before refitting. I link the upstream Mackey-Glass inputs below for anyone who
wants to rerun the original reference gate.

## Reproduce the benchmark

The two Julia environments pin Julia 1.12.6 and the dependencies in their respective manifests. Use the existing DuffingReference solver beside the reading pack. From this directory, set the following once, replacing the Julia location if needed.

~~~powershell
$julia = "$env:USERPROFILE\.julia\juliaup\julia-1.12.6+0.x64.w64.mingw32\bin\julia.exe"
$env:JULIA_DEPOT_PATH = Join-Path $PWD '.depot'
& $julia --project=. -e 'using Pkg; Pkg.instantiate()'
& $julia --project='..\..\..\DuffingNumIntegrate\engine\DuffingReference' -e 'using Pkg; Pkg.instantiate()'
~~~

For a new Mackey–Glass fixture, download the original QT script and dataset into the reference folder and run the capture script with the NumPy/SciPy installation that supplies the MKL runtime. This run used NumPy 2.3.5 and SciPy 1.16.3. The capture records SHA-256 hashes for the upstream script, data and fixture. [QT script](https://raw.githubusercontent.com/IvanMaksymov/Quantum-Tunnelling-Neural-Networks-Tutorial/main/QT_ESN_tutorial_paper_final.py) · [Mackey–Glass data](https://mantas.info/wp/wp-content/uploads/simple_esn/MackeyGlass_t17.txt)

~~~powershell
& "$env:USERPROFILE\anaconda3\python.exe" .\reference\capture.py
$run = '.\runs\replication'
.\run.ps1 -Stage reference -Run $run
.\run.ps1 -Stage archive-check -Run $run
.\run.ps1 -Stage generate -Run $run
.\run.ps1 -Stage verify -Run $run
.\run.ps1 -Stage fit -Run $run
.\run.ps1 -Stage score -Run $run
~~~

The reference stage defaults to the MKL runtime in Anaconda. Set -ReferenceMkl to the equivalent DLL from your fixture environment. The QT reference reproduces SciPy's symmetric ridge solver, NumPy's BLAS layout and its Windows math functions. The 2,000-step free-running MSE is sensitive to those details. The Duffing comparison uses the pinned SciML ESNCell and Julia BLAS for both activations. [ReservoirComputing.jl v0.12.44](https://github.com/SciML/ReservoirComputing.jl/releases/tag/v0.12.44)

The verified run used Mathematica 15.0.1 through the Wolfram kernel connection. If your terminal cannot launch the configured kernel, evaluate the following in a local Mathematica session with the two absolute paths.

~~~wolfram
Block[{$ScriptCommandLine = {"X:/path/to/verify.wl", "X:/path/to/run"}},
  Get[First[$ScriptCommandLine]]]
~~~

If the primary result is advance, generate and verify the 0.35 data in a fresh directory, then score with -TrainingRun pointing to the primary run. That score uses the frozen fits and the primary run's selected conventional comparator.

## Inspect a run

- dataset.json records the split IDs, coverage counts and source hashes.
- verification.json records the independent state and event agreement per trajectory.
- reference.json records the captured and Julia Mackey–Glass errors.
- archive-check.json records direct and one-step sigmoid Koopman parity with the Phase 1 fixtures. The rollout-fit control uses Optim.jl L-BFGS and a finite-difference gradient check on the ported objective.
- lock.json records the validation selections, the full reservoir grid and hashes of the frozen inputs and fits.
- results.json gives trajectory-weighted switch errors, the paired interval and per-step RMSE. predictions.json contains the positions and event labels needed to recompute the scores. RMSE uses finite rollouts, while nonfinite rollouts count as switch-classification errors.

The event requires reaching the opposite threshold on the sampled forecast grid. The results address one-period forecasts in a classical two-well oscillator. [Maksimovic & Maksymov, §5.4](https://arxiv.org/html/2503.07681v1#S5.SS4) · [Lukoševičius, *A Practical Guide to Applying Echo State Networks*](https://mantas.info/get-publication/?f=Practical_ESN.pdf) · [Li et al., §IV.A](https://arxiv.org/pdf/1707.00225) · [Lu, Hunt & Ott](https://arxiv.org/abs/1805.03362)

