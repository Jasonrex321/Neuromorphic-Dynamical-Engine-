# Duffing numerical solver roadmap

The first objective is a reproducible, usable pilot reference dataset with a
practical iteration workflow. This document plans remaining work; it does not
claim new checks have passed. Priority remains scientific correctness,
reproducibility, clarity, then performance. Dates and speedups are not promised
before profiling the slow path.

## Starting evidence

These outcomes describe the completed `strict-irk.toml` run and its archived
source/environment snapshot. Changed code and newly written files require
their own applicable checks.

| Area | Executed result | Remaining implication |
|---|---|---|
| Software | 261 assertions passed | Retain regression coverage. |
| Physical qualification | 90 analytic/energy checks passed | Preserve budgets and failed-profile evidence. |
| Independent method checks | Eight BigFloat comparisons passed | Agreement is empirical and limited to tested cases/settings. |
| Reproducibility | 64 production repeat checks passed | Explicitly check final split/window identities too. |
| Exports | Five HDF5 files passed Julia/Python checks | Integrity does not establish dataset eligibility. |
| Dataset | 30/32 cases supplied 1,180 paired windows | Release gate FAIL: two cases have no complete window. |
| Ten-period accuracy | DP8 9/32; IRKGL16 27/32 | Preserve each case's passing interval. |
| Export cost | Approximately 100 minutes | Cause remains unresolved. |
| Zstd experiment | 40,970 values; 6.31 MB became 2.21 MB at level 1 | Compactness improved; full-export speedup is unproved. |

Zstd complete BigFloat recovery took approximately 45.1 ms versus 42.5 ms for
the current representation on the small warmed fixture. Levels 3, 6, and 9
were larger and slower to write on that fixture. Exact Julia/Python checks
passed in both directions. Do not extrapolate these timings or the 65% size
saving to the whole archive without measurement.

Local evidence inventory under `DuffingReference/artifacts/`:

- Pilot: `run-resumed-20261018T002305-49ae75b1/REPORT.md` and `manifest.json`.
- Storage: `zstd-exploration-v1/REPORT.md`, measurements, verification JSON, and
  `integrity.json`.
- Reproducible storage code/environment: `experiments/zstd/`.

These generated artifacts are not promised in a repository checkout. Preserve
the original archives and checksums. Historical PASS results do not qualify a
new source/environment identity automatically.

## Order and priorities

P0 is required for a usable first release. P1 improves operation/storage and
needs its own validation before adoption. P2 is subsequent research.

| Milestone | Priority | Deliverable | Dependency |
|---|---|---|---|
| M1: explain export cost | P0 | Stage timings, memory evidence, measured fix | Existing cached results |
| M2: resumable execution | P0 | Supported caches and independently executable stages | Artifact identity design; informed by M1 |
| M3: complete numerical coverage | P0 | Declared profile supplying all 32 cases | Existing references; can start independently of M1/M2 |
| M4: qualify Zstd storage | P1 | Optional new schema, exact readers, measured tradeoffs | M1 and storage experiment; M2 helps repeated checks |
| M5: enforce training-data eligibility | P0 | Release-aware reader, stable paired windows | M2/M3; M4 only if new schema is adopted |
| M6: repeatable operation | P0 for release/preflight checks; P1 for broader CI | Reliable preflight, failures, regression coverage | Implement alongside M1-M5 |
| M7: first accepted pilot | P0 | All release gates PASS and immutable bundle | M1-M3, M5, required M6; M4 only if adopted |
| M8: broader scientific studies | P2 | Separately specified coverage/long-time experiments | First release and a declared research question |

Compression is optional for the first release if the corrected current format
meets the agreed operational budget. Dependencies describe work order; v1
numerical execution remains serial with process-isolated precision settings.

## M1: profile and fix the complete export path

- Instrument formatting, precision reconstruction, packing, dataset hashing,
  HDF5 write/close, readback, metadata checks, whole-file hashing, Python
  verification, and manifest/report publication separately.
- Separate startup/compilation from warmed work. Record value/dataset counts,
  bytes, allocations, GC time, and peak process memory where available. Label
  unsupported counters explicitly.
- Start with one complete cached case. Increase fixture size in bounded steps
  only when needed to locate scaling problems. Set a time/size budget for each
  attempt; preserve interrupted diagnostics without publishing partial output.
- Investigate handle lifetimes, large retained `expected` dictionaries, repeated
  string/digest work, and memory pressure as hypotheses rather than conclusions.
- Stream whole-file hashes if that path contributes memory cost; verify the
  digest against the existing implementation. Keep exact verification of new
  files while optimizing its execution.

Done: stage timings explain the elapsed time, a targeted fix has measured
benefit, and one complete case passes the same integrity checks. Set a runtime
and memory budget from these measurements before the full-export confirmation.

## M2: supported caches, resume, and selective stages

- Replace the artifact-specific recovery script with supported orchestration.
  Expose reference, production solve, validation/sampling, benchmark,
  export/verify, and release stages. CLI names are to be implemented and
  documented; these capabilities are proposed today.
- Atomically persist completed records with schema/content hashes, exact
  effective inputs and grids, precision, solver settings, source/package
  identities, status, and reasons. Preserve failures and valid-prefix limits.
- Specify invalidation per stage: candidate tolerances affect that solve;
  budgets affect validation; storage encoding affects export/readback. Reuse
  references only after numerical-input/source/environment compatibility is
  explicitly established. Keep the complete source snapshot for each run.
- A cache hit does not transfer release approval or stale qualification.
  Changed numerical paths require qualification again; incompatible or corrupt
  records are rejected with diagnostics.
- Reuse immutable, verified artifacts through identities/checksums. New or
  changed exported files still require full readback. Resume at case/stage
  boundaries and avoid retaining all references/strings in memory when verified
  per-case streaming can bound working storage.

Done: interrupted/resumed runs reproduce case/split/window identities and
required numeric agreement; one-case changes rerun only affected stages; an
export-only run performs no ODE integration.

## M3: resolve the two DP8 coverage gaps

| Case | Initial conditions and forcing | Passing DP8 samples | Minimum |
|---|---|---:|---:|
| `a1_x1_v2_p2` | A=0.2, x0=-1.5, v0=0.5, phase=pi/2 | 500 | 512 |
| `a2_x1_v2_p1` | A=0.3, x0=-1.5, v0=0.5, phase=0 | 446 | 512 |

Both belong to the test family. Dropping or reassigning them would bias the
planned evaluation coverage. The minimum is 256 observed plus 256 target
samples, with the same paired and sampling requirements as the original plan.

- Test a bounded DP8 tolerance sweep against the existing references on these
  cases first. Investigate plateaus and failures; tighter tolerance is a
  candidate, not a guarantee of improvement.
- Prefer one explicit DP8 profile across all cases. Preserve failed and previous
  profiles. Any additional package-backed control must be qualified and
  recorded; no concealed fallback or custom controller.
- Keep physics, distributions, grids, splits, windows, and the componentwise
  `0.99e-12*(1+abs(reference))` state target fixed.
- Qualify the selected profile analytically/physically, then run all 32
  production cases against compatible cached references. Recheck sampling,
  common windows, repeats, achieved errors, and runtime.
- Retain the calibrated IRK profile and its evidence. Equal numeric tolerances
  across methods do not establish equal achieved accuracy.
- Numerical qualification can inspect all cases; these test outcomes must not
  tune the downstream QTDNN/Koopman model or preprocessing.

Done: every planned case supplies at least one complete, common,
sampling-qualified history/forecast window. If bounded calibration fails,
retain FAIL and report the limitation. Changing scientific scope is a separate
decision; never weaken thresholds or shorten windows to obtain a pass.

## M4: qualify Zstd for complete-case storage

- Start with HDF5 plus Zstd level 1. Introduce a new schema version for the byte
  encoding and write new artifacts; retain the readable original archive.
- Specify decimal encoding, precision metadata, record width/padding, dimensions,
  Julia/Python layout, checksums, and byte order where applicable. Reject
  malformed/truncated records. No BigFloat pointer images or silent downcasts.
- Pin compatible maintained `H5Zzstd`/`hdf5plugin` dependencies. Check decoder
  availability before long jobs and record actual filter ID/level.
- Compare complete-case uncompressed bytes versus Zstd, including formatting,
  packing, decoding, BigFloat reconstruction, hashing, and verification. Select
  chunks from access patterns; measure allocations and peak memory too.
- Deduplicate timestamp grids only after exact equality is proved. Preserve
  precision and reconstruction information; do not substitute a newly rounded
  nominal time formula for effective binary sample times.
- Keep all attempted reference levels and failed evidence available. Verify one
  complete case with all metadata in both languages, then a full cached export.

Done: exact Julia/Python recovery, metadata, and reader compatibility pass, and
measured total cost/size justifies adoption. A smaller but slower archival
format is a valid tradeoff only when reported explicitly. The small fixture
alone is insufficient to replace production storage.

## M5: release-aware training access

The current reader checks listed windows and shapes; release eligibility is
documented separately. Normal training access should enforce eligibility.

- Add manifest-aware opening that requires the matching acceptance marker,
  artifact hashes, schema, and passed release gates. Diagnostic access must be
  explicit. Low-level integrity verification must remain possible before
  release, avoiding a circular acceptance process.
- Enforce common DP8/IRK windows and persisted split families. Repeat checks must
  compare final window identities as well as state differences.
- Keep amplitudes as separate tasks, histories `(x, cos(theta), sin(theta))`,
  position targets, known future phase, and diagnostic-only velocity. Check
  shapes, zero-based origins, boundaries, and exclusions for all attempted cases.
- Keep normalization, noise, and optional Float32 conversion in derived
  workflows. Fit statistics on training data only, measure conversion error,
  and retain recoverable reference precision.
- Provide a minimal released-dataset reader example without fitting anything on
  validation/test cases.

Done: ordinary training access rejects failed/unverified releases, explicit
diagnostic access works, corrupt/mismatched metadata is rejected, and paired
window/split identities pass repeat and cross-language checks.

## M6: operational checks and regression coverage

- Preflight Julia, frozen Manifest, IEEE mode, thread settings, explicit Python
  executable, NumPy/h5py, and optional compression filters before numerical work.
  Detect the previously observed Python PATH failure at this point.
- Report active stage/case, elapsed time, coverage, and failures. Preserve logs,
  configuration, source/environment, and exit reasons on failure/cancellation.
  Do not create acceptance markers for partial jobs.
- Keep fast configuration/failure, analytic, reader-contract, and tiny exact
  export checks separately invocable from complete qualification/release checks.
- Add focused resume/cache, interrupted-write, missing-filter, schema, and
  release-reader regression tests as features are implemented. Avoid tests that
  merely repeat implementation details.
- Benchmark warmed, equivalent workloads at matched achieved accuracy, with
  sampling included and unsupported statistics labeled unavailable. Keep
  Float64/BigFloat reports and unsuccessful profiles.
- Update [COMPLIANCE.md](COMPLIANCE.md) and generated evidence for all 46 rules.
  Distinguish review from executed tests and preserve critical blockers.

Done: a clean environment follows the documented workflow, relevant checks pass,
failures stop the affected stage with preserved evidence, and unrelated changes
do not require repeating every expensive stage.

## M7: first accepted pilot release

Run a final release attempt after targeted work passes. Reuse compatible
artifacts with provenance; execute all required checks against final outputs.

| Gate | Required evidence |
|---|---|
| Software | Current qualification, relevant unit/failure checks, arithmetic rules, exact Julia/Python exports, and all 46 rule dispositions satisfy release requirements. |
| Numerical | Independent analytic/physical and method checks pass; every released interval meets reference, state, and sampling criteria; unverified tails are identified. |
| Dataset | All 32 cases supply a complete paired window; planned splits are populated; repeat identities/agreement pass; coverage and exclusions include all attempted cases. |
| Integrity/provenance | Temporary files pass readback; hashes, identities, metadata, source, environment, reports, and manifest agree. |

Create `ACCEPTED.json` and the first frozen baseline only through the release
mechanism after all gates pass. Otherwise retain `INCOMPLETE.json`. Full
ten-period agreement is not required by the minimum-prefix contract; it must
not be implied by a successful release. Failed historical runs remain failed.
Later changes covered by the existing high-tier baseline rules require approval
and revalidation; already-authorized work does not need repeated permission.

## M8: later scientific work

After the first accepted pilot, choose one declared question at a time:

- Expand parameters/initial states with predeclared coverage/accuracy criteria.
  Qualify added stiffness or forcing-frequency regimes separately.
- Study sampling and observation/forecast lengths for learning; numerical
  integration accuracy alone does not establish sufficient model memory.
- Assess long-time statistics with declared observables and convergence tests,
  separately from pointwise trajectory agreement. Do not classify chaos solely
  from disagreement between numerical trajectories.
- Compare algorithms at matched error on the expanded workload. Add a production
  solver only if a measured requirement justifies it.
- Consider process-level parallel trajectories after storage/memory profiling.
  Each job owns its state; precision remains process-isolated. Recheck
  reproducibility and provenance under the new execution mode.
- Evaluate QTDNN/Koopman separately with conventional baselines and held-out
  cases. Reliable reference data do not establish model benefit or novelty.

GPU reference arithmetic, custom integrators, lossy reference storage, and broad
architecture search are outside the first-release work.

## Immediate next work package

1. Instrument and profile one complete cached case's export.
2. Implement supported resume/export-only stages with precise cache identities.
3. Calibrate the two DP8 failures, then check the selected profile across all
   cases with compatible references.

Use measurements to decide whether compressed-schema adoption belongs before
the first release. Confirm a full export after smaller checks meet the agreed
operational budget. Record evidence here as milestones are completed.
