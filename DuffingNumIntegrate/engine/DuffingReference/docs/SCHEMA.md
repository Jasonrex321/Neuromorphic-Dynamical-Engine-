# HDF5 schema v1

The accelerated writer retains this schema and its original SHA-256 byte
contract. It verifies each dataset's exact values immediately, then keeps only
type/dimension/digest descriptors for an independent post-close readback.
High-precision decimal records are checked against the original BigFloat values
at their recorded precision before writing; identical stored text and precision
metadata preserve that reconstruction. Whole-file hashing uses a bounded stream.
Stage timings accompany each exported file in the manifest.

Training access now requires the matching `ACCEPTED.json`, passed manifest gates,
and exact file hash. `load_window(..., diagnostic=True)` explicitly enables
investigation before release. `TrainingDataset` verifies once, loads the small
training arrays into NumPy, and serves read-only windows or copied batches.
Low-level integrity verification remains available before acceptance.

Root attributes include `schema_version=1`, `index_base=0`, `units=nondimensional`,
and `kind`. Every dataset is one-dimensional and has a SHA-256 attribute.
Float64 and Int64 checksums use little-endian raw bytes; string vectors use
compact UTF-8 JSON. Julia and Python independently verify the same checksums.

## Raw diagnostics and qualified prefixes

Trajectory groups are `/trajectories/<case_id>/<dp8|irkgl16>`. They contain:

- `time`, `position`, `velocity`: Float64 vectors.
- `forcing_cos`, `forcing_sin`: known phase features.
- `parameters` and `parameter_names`: alpha, beta, delta, amplitude, omega,
  phase0, x0, v0, using the actual effective numerical inputs.

Attributes identify preset/family, solver status/configuration, intended input,
phase convention, and the zero-based last validated sample. Solver success is
not validation success. Values after that index remain diagnostic material.

References are `/references/<case_id>/level_<n>` with the same state names.
Reference time, state, and parameter vectors are decimal strings with explicit
arithmetic precision metadata, reconstructed exactly at that precision in the
Julia round-trip check. The selected level and last validated dense sample are
recorded on the parent reference group. All attempted refinement levels remain.

## Paired training exports

Each amplitude/method has its own file. `/trajectories/<case_id>` contains only
the common samplewise passing prefix. The only qualified learning windows are
listed in `/windows/case_id`, `/windows/split`, and `/windows/origin`.

An origin is the **zero-based final observed sample**. For history `H` and
forecast `F`, observed indices are `[origin-H+1, origin]`; target indices are
`[origin+1, origin+F]`. Defaults are `H=F=256`, stride 32. The last target is one
nominal forcing period after the origin.

The Python reader returns:

| Field | NumPy shape | Meaning |
|---|---|---|
| history | (256, 3) | position, forcing cosine, forcing sine |
| target | (256, 1) | subsequent position |
| future_phase | (256, 2) | known future cosine/sine |

The reader rejects an unlisted case/origin. Velocity is never returned as a
model input. Values are unnormalized. Fit downstream preprocessing on training
cases only; retain the saved family assignments across all comparisons.

```python
from read_dataset import load_window, verify_file

# Place DuffingReference/scripts on sys.path or import this module by file path.
verify_file("training_a1_dp8.h5")
# Choose case_id and origin from the actual file's /windows table.
```

File verification proves schema/checksum consistency, not scientific acceptance.
Read the accompanying manifest and acceptance marker. The manifest records
software/numerical/dataset gates, exclusions, coverage, runtime/package/source
identity, and empirical-validation limits.
