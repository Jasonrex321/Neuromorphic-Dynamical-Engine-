# Duffing reference-data pipeline

Package-backed Julia DP8 and adaptive eight-stage Gauss–Legendre IRKGL16 for
reproducible QTDNN/Koopman pilot data. Vern9 supplies independently refined
BigFloat references. This package does not train a neural model or establish a
Koopman benefit.

The [solver roadmap](docs/ROADMAP.md) prioritizes the remaining coverage,
performance, storage, and release work using the completed pilot evidence.

## Scientific contract

All quantities are nondimensional; state order is `[x, v]`, with `v = dx/dt`:

```text
dx/dt = v
dv/dt = -delta*v + alpha*x - beta*x^3 + A*cos(omega*t + phase0)
```

`delta` is damping, `alpha` and `beta` are the displayed linear/cubic
coefficients, and `A`/`omega` are forcing amplitude/angular frequency. The origin
is `t0=0`; `phase0` is forcing phase there. These parameters have no implied
equivalence to neuronal leakage or adaptation.

The numerical IVP is defined by the actual effective binary input values.
Intended decimal and symbolic inputs are retained separately. Reference solves
lift effective Float64 inputs exactly into BigFloat; intended-input sensitivity
is reported separately. A tolerance is a local control setting, not a global
accuracy guarantee.

## Installation and commands

Use Julia **1.12.x** and Python with the versions in
[requirements-readback.txt](requirements-readback.txt). The PowerShell wrapper
finds Julia on PATH or in the user's Juliaup installation and uses an isolated
workspace depot. It does not change system configuration.

From the repository root:

```powershell
.\DuffingReference\scripts\run.ps1 setup
.\DuffingReference\scripts\run.ps1 test
.\DuffingReference\scripts\run.ps1 qualify -ConfigPath .\DuffingReference\config\training-pilot.toml -OutputPath .\DuffingReference\artifacts\qualification
.\DuffingReference\scripts\run.ps1 all -ConfigPath .\DuffingReference\config\training-pilot.toml
```

Supply `-JuliaPath`, `-DepotPath`, or `-OutputPath` when needed. `setup` uses
`Pkg.instantiate()` against the saved Manifest; it never updates packages.
On other systems use the equivalent Julia invocation:

```sh
julia --startup-file=no --compiled-modules=existing --threads=1 --math-mode=ieee --check-bounds=yes --project=DuffingReference DuffingReference/scripts/duffing.jl test
```

IEEE mode is mandatory: shared SciML error-control source contains fast-math
annotations. `--math-mode=ieee` overrides them, and jobs reject another mode.
Package-provided `muladd` behavior is documented and retained. Bounds checks
remain enabled, including in dependencies.

`pilot` generates/validates data without the complete benchmark stage and cannot
produce an accepted full-workflow release. `--case ID` is a diagnostic subset;
it cannot meet the 32-case release gate. `all` runs tests, qualification, the
pilot, benchmarks, figures, and Julia/Python export verification.

## Cached references and selective execution

The default candidate is [training-pilot.toml](config/training-pilot.toml):
uniform DP8 tolerances `5e-14/5e-16`, with the strict IRK settings retained.
It cleared the minimum state-agreement window on all 32 cached pilot cases;
release still requires full physical, sampling, repeat, and export checks.
Neither a configuration filename nor a passing calibration is acceptance.

Set `DUFFING_PYTHON` to the qualified executable. Python/NumPy/h5py preflight
runs before numerical work. A verified prior run can supply references:

```powershell
.\DuffingReference\scripts\run.ps1 import-cache -FromPath '.\DuffingReference\artifacts\run-resumed-20261018T002305-49ae75b1' -CachePath '.\DuffingReference\artifacts\reference-cache-v1'
.\DuffingReference\scripts\run.ps1 all -CachePath '.\DuffingReference\artifacts\reference-cache-v1'
```

The importer verifies the source archive, exact numerical dependencies/model,
each effective IVP/grid/precision, and every reference series against the
checksum-verified HDF5 archive. It commits each entry independently. The cache
uses same-runtime Julia Serialization; portable released data remain HDF5.
References are loaded one case at a time, with checksums, and refinement and
release checks are rerun under current code. Qualification is not inherited.

`all -ResumePath '<prior-run>'` reuses complete case stages only when the full
source/configuration identity matches. Incomplete stages are recomputed in a
new run directory. Changed numerical source, inputs, grids, or environments
cannot silently reuse incompatible references or validation evidence.

`export -FromPath '<completed-run>'` reads its verified validated-context
checkpoint and creates a new export without solving ODEs. It requires exact
source/configuration identity and unchanged supporting evidence. Existing raw
files are never overwritten.

Storage retains schema v1. Mini-benchmarks selected the standard SHA library's
dense-byte input over its slow string input, keeping identical SHA-256 digests.
Verification now retains small descriptors and reads one dataset at a time;
file hashes stream with bounded memory. Per-file stage timings are recorded.
Zstd remains a separate experiment: smaller archives were demonstrated, but
complete BigFloat loading was not faster. No new compression dependency is
required for the training reader or production solver.

## Original and calibrated profiles

[pilot.toml](config/pilot.toml) preserves the originally planned common
`reltol=1e-13, abstol=1e-15` profile. **With IRKGaussLegendre 2.2.1 that IRK
profile failed the full independent qualification**: linear analytic errors
were about `4e-11` to `6e-11`, despite successful solver returns. The CLI refuses
to release data when qualification fails.

[strict-irk.toml](config/strict-irk.toml) is a separately labeled calibrated
candidate: DP8 remains at `1e-13/1e-15`, while IRK uses `1e-18/1e-20`. It passed
all 45 Float64 analytic/energy checks during calibration. Its final acceptance
still depends on each run's complete qualification and data gates. An IRK
control tolerance below Float64 epsilon does **not** imply 18-digit trajectory
accuracy; exported values must independently meet the declared `1e-12` target.

The preliminary BigFloat IRK `1e-24` profile also failed the `1e-18` analytic
budget. The dedicated physical-qualification profile uses `1e-30` for IRK and
`1e-24` for DP8/Vern9. Representative cross-checks retain their explicitly
specified `1e-24` profile and may independently fail. Calibration scripts retain
every failed and passing profile; no threshold is loosened to obtain a pass.

IRK's generic coefficient tables contain finite decimal approximations. BigFloat
support and arithmetic bit counts are not claims of arbitrary attainable
accuracy. Adaptive stepping also does not establish symplectic preservation for
this driven, damped system. Julia DP8 is not a claim of bitwise equivalence to
SciPy DOP853.

## Pilot and acceptance

The pilot contains 32 cases: two amplitudes (`0.2, 0.3`), four initial positions
(`-1.5, -0.5, 0.5, 1.5`), two velocities (`-0.5, 0.5`), and two phases
(`0, pi/2`). Other coefficients are `alpha=beta=1, delta=0.2, omega=1.2`.
Each case covers ten forcing periods with 256 intervals/period, including both
endpoints. Transients remain. Classification as periodic or chaotic is not
assumed.

Reference grids have 2048 intervals/period. Vern9 refinement independently
examines tolerance at fixed precision and precision at fixed tolerance:

| Level | Bits | Relative/absolute tolerance |
|---|---:|---:|
| R0 | 256 | 1e-24 |
| R1 | 256 | 1e-30 |
| R2 | 384 | 1e-30 |
| R3, if needed | 384 | 1e-36 |
| R4, if needed | 512 | 1e-36 |

Different precisions use different serial worker processes. Reference
disagreement must be at most `1e-15*(1+abs(reference))`. Production error must
be at most `0.99e-12*(1+abs(reference))`, for position and velocity separately.
The accepted prefix ends at the first failure. Unverified tails are never
recovered by restarting a trajectory.

Sampling adequacy has separate pilot budgets: value-only degree-five local
reconstruction `1e-6*(1+abs(reference))`, high-frequency power fraction `1e-6`,
and diagnostic-grid spectral change `1e-7`. These do not prove band limitation
or sufficient neural-network memory.

Physical checks include independent unforced/forced linear solutions, nonzero
forcing phase, equilibria, conservative/damped energy, and a diagnostic work
integral. The added work state changes the integration problem and does not
replace two-state validation. Budgets are fixed before acceptance tests.

## Outputs and claims

Each unique run directory contains immutable raw HDF5 data, paired training
exports, complete references, reports, source/dependency snapshots, and PNG/SVG
figures. [SCHEMA.md](docs/SCHEMA.md) documents the cross-language layout.
[COMPLIANCE.md](docs/COMPLIANCE.md) maps all 46 coding rules to evidence; the
generated `compliance.json` records tested/reviewed/blocked/unverified status.

The amplitude presets remain separate learning tasks. Both phases, methods, and
amplitudes share initial-state-family splits (12/2/2 cases per preset). Paired
method exports contain identical window tables from their common passing
prefix. Histories have 256 samples, forecasts the next 256, and stride is 32.
Positions and known phase are inputs; velocity remains diagnostic. No
normalization or noise is applied by the reference generator.

`ACCEPTED.json` exists only after software, numerical, export, figure, benchmark,
and all-32-case coverage gates pass. Otherwise `INCOMPLETE.json` explains the
failure; diagnostics remain available. One valid full window per planned case
is required. A working program need not produce an acceptable dataset.

The first accepted run freezes the scientific/arithmetic/dependency identity
in an artifact baseline record. A later mismatch is rejected and requires
explicit approval plus revalidation. The generator never rewrites that record
to make a run pass. Source changes invalidate run qualification. Reproducibility
means agreement within the recorded numerical budget, not an untested bitwise
promise.

## Validation limits

Numerical agreement is empirical, not a rigorous error bound. Report retained
duration and window coverage against every attempted case: truncation can bias
coverage toward easier motion. No accepted prefix establishes representative
long-time attractor sampling, broad generalization, or a neural-model benefit.
The generated manifest is the authority for checks actually executed and their
outcomes; this README does not assert a particular dataset release passed.

## Python training access

`load_window` and `TrainingDataset` require a matching accepted manifest and
exact training-file hash by default. Explicit `diagnostic=True` is available
for investigation of incomplete runs. Low-level `verify_file` checks integrity
without claiming scientific acceptance.

```python
from read_dataset import TrainingDataset

training = TrainingDataset("<accepted-run>/training_a1_dp8.h5", split="train")
batch = training.batch(range(min(32, len(training))))
# history: (B, 256, 3); target: (B, 256, 1); future_phase: (B, 256, 2)
```

The adapter verifies once and caches small NumPy trajectory arrays in RAM.
Individual windows are read-only views; batches are independent copies.
Normalization, noise, dtype conversion, and neural training remain downstream.
