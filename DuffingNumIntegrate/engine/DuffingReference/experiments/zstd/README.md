# Zstd storage experiment

This is an isolated, package-backed storage experiment. It does not change the
qualified Duffing solver project, numerical settings, schema-v1 readers, or
existing datasets. No ODE integrations are performed.

The fixture contains 40,970 actual decimal records from the completed pilot:
every fifth dense sample (including endpoints) of position and velocity for
the four predeclared representative cases, plus a 256-bit refinement series
and a 512-bit disagreement series. The selected states use 384-bit arithmetic.
The source archive and each selected series have SHA-256 identities.

Compared encodings:

- Current-style uncompressed variable-length decimal strings.
- Zero-padded fixed-width ASCII records stored in a UInt8 matrix, uncompressed.
- The same byte matrices with Deflate level 1.
- The same byte matrices with Zstd levels 1, 3, 6, and 9.

Decimal text is retained exactly. Every series carries its arithmetic precision.
No Float64 conversion, lossy filter, or raw BigFloat memory image is used.
Padding is verified and records are never truncated. Julia's matrix dimensions
are `(record_width, record_count)`; h5py sees `(record_count, record_width)`.
Readers must use the recorded encoding rather than infer the production schema.

HDF5.jl and its binary HDF5 dependency match the numerical project's versions
(0.17.4 and 1.14.3+3). H5Zzstd 0.1.2 is installed only in this experiment.
The saved experiment Manifest identifies all resolved dependencies.
Python uses hdf5plugin 7.1.0, installed into the output directory, with the
previously qualified Python/NumPy/h5py runtime.

Each variant is warmed using the complete fixture, then measured three times.
Write timing includes metadata and file close. Read timing ends at stored-array
recovery; padding removal, digest checks, and BigFloat parsing are measured
separately. Packing time and allocations are also recorded. Timings use the
ordinary OS file cache, with no explicit fsync or cold-cache claim. Variant
order is fixed, so small timing differences should not be overinterpreted.

Julia checks exact decimal identity, SHA-256, numeric equality after parsing,
and retained precision for every record in every repetition. An independent
Python reader verifies each final measured file, precision, digests, and actual
Zstd filter identity. Python then writes a Zstd file that Julia reads and checks.
These checks cover experimental storage, not scientific dataset acceptance.

## Reproduction

Use Julia 1.12.6 with the same isolated depot as the numerical project:

```powershell
$env:JULIA_DEPOT_PATH = '<workspace>\tmp\duffing-julia-depot'
julia --project=DuffingReference/experiments/zstd -e 'using Pkg; Pkg.instantiate()'
python DuffingReference/experiments/zstd/fixture.py prepare <new-output> --source <raw.h5>
python -m pip install --target <new-output>/python-deps --no-deps hdf5plugin==7.1.0
julia --startup-file=no --compiled-modules=existing --threads=1 --math-mode=ieee --check-bounds=yes --project=DuffingReference/experiments/zstd DuffingReference/experiments/zstd/benchmark.jl <new-output>
$env:PYTHONPATH = '<new-output>\python-deps'
python DuffingReference/experiments/zstd/fixture.py verify <new-output>
julia --startup-file=no --compiled-modules=existing --threads=1 --math-mode=ieee --check-bounds=yes --project=DuffingReference/experiments/zstd DuffingReference/experiments/zstd/benchmark.jl <new-output> inverse
julia --startup-file=no --compiled-modules=existing --threads=1 --math-mode=ieee --check-bounds=yes --project=DuffingReference/experiments/zstd DuffingReference/experiments/zstd/benchmark.jl <new-output> profile
python DuffingReference/experiments/zstd/summarize.py <new-output>
```

Use the explicitly qualified Python executable, not an unverified PATH entry.
Output paths must be new. Keep all original pilot artifacts immutable.

Before adopting a winner, test one complete case (all refinement levels,
metadata, and checksums), then a complete export. This small experiment does not
establish a full-archive runtime or compression ratio.

Package documentation:
[Julia HDF5 filters](https://juliaio.github.io/HDF5.jl/stable/interface/filters/),
[Python hdf5plugin](https://hdf5plugin.readthedocs.io/en/stable/usage.html),
[Zstandard](https://github.com/facebook/zstd).
