# Technical notes

## Two interfaces and two Docker editions

The browser app uses Python's standard HTTP server, NumPy and h5py. No web
framework, remote service or cloud account is needed. It is a local tool, not
an authenticated public hosting service. Keep the default localhost binding.

From this project folder:

```text
docker compose up --build -d --wait app
```

Open http://localhost:8765. The light image includes Python 3.13.9 with NumPy
2.3.5 and h5py 3.15.1. It reads and exports the accepted data without Julia.

For numerical generation:

```text
docker compose --profile solver up --build -d --wait solver
```

Open http://localhost:8766. This larger image adds Julia 1.12.6 and instantiates
the frozen Project/Manifest without `Pkg.update`. The build checks that the
Manifest file was not changed. Initial builds can download substantial package
and artifact data and spend time compiling; subsequent starts reuse the image.

Both editions mount `./data` read-only at `/app/data` and `./outputs` read/write
at `/app/outputs`. Outputs persist on the host after containers stop. The
solver stores Linux reference caches in a named Docker volume. It does not
mount Windows Serialization caches or compiled Julia libraries as Linux caches.

```text
docker compose --profile solver stop
```

Stopping preserves files and caches, but stops active numerical jobs. Do not
use `down --volumes` as routine cleanup: that would remove Docker's reference
cache. A stopped or partial job does not automatically become accepted.

## Sharing with another person

Share this reorganized folder with `app`, `engine`, `docs`, Docker files and
`data/accepted-pilot`. You can omit personal `outputs`, native package caches
and archived development tools if the recipient only needs Docker/data usage;
keep the accepted release and its scientific evidence intact. They install
Docker Desktop (or a Linux Docker engine) and run the same Compose command.
No host Python or Julia installation is required for Docker.

An image alone does **not** contain the bind-mounted dataset or personal
exports. Share the data folder too. Images have only been claimed tested for
the platforms listed in `docs/VERIFICATION.json`; containerization is not a
claim of universal architecture support or bitwise numerical reproducibility.
No image has been published to a registry by this project setup.

For an offline recipient, an advanced user can export locally built images
with `docker image save`, transfer the resulting archive plus this folder/data,
and import with `docker image load`. Test the image on the recipient's hardware.

## Native desktop option

`tools/START LOCAL APP.cmd` opens the Tk desktop front end. Python 3.11+ with
Tk, NumPy and h5py must be installed on the host. Native regeneration also
requires Julia 1.12.6 and the frozen packages in `cache/julia-packages`; use
`tools/SET UP JULIA.cmd` if needed. Machine-local executable hints are in
`settings.local.json`; Docker deliberately excludes that file.

## Numerical source and portability correction

The Julia engine was recovered from the accepted release's `source.tar` and
checked against its recorded project-file hashes. The only engine adjustment
in this reorganization is source/provenance collection when no Git repository
is present: it inventories the engine's fingerprinted source files instead of
treating an error message as a filename. The saved diff is in `archive`.
Numerical model, algorithms, tolerances, coefficient paths, reference ladder,
sampling, splits and window lengths were not changed. New numerical runs still
execute current qualification and cannot inherit the old acceptance marker.

The original accepted data and their marker/manifest were not rewritten.
Historical absolute C: paths in reports and checkpoint records are retained
as evidence. Current normal workflows use relative paths. The old
`validated-context.bin` is not a promise of relocation-safe export-only resume;
use the portable HDF5 data for training or generate a freshly qualified run.

The original baseline identity is preserved in
`engine/DuffingReference/artifacts/BASELINE.json`. A different operating system
must pass its own physical/numerical acceptance checks. The frozen Windows
pilot remains accepted independently of whether any newly attempted Linux
solver profile passes or fails.

## Original HDF5 reader without materializing NPZ

From the project root, with NumPy and h5py:

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path("engine/DuffingReference/scripts").resolve()))
from read_dataset import TrainingDataset

data = TrainingDataset("data/accepted-pilot/training_a1_dp8.h5", split="train")
batch = data.batch(range(32))
assert batch["history"].shape == (32, 256, 3)
```

This reader binds the chosen file to its matching acceptance marker, manifest
and content hash. Explicit `diagnostic=True` is for investigation, not ordinary
training. The app's derived `.npz` exports retain Float64 values exactly and
read back every array before writing `EXPORT_COMPLETE.json`. They do not claim
new solver qualification or neural model performance.

## Operational behavior

Only one file/export operation runs at a time in each interface. A separate
numerical process can run while accepted data are read. Source selection is
blocked during export to avoid mixing releases. HTTP state-changing requests
require a same-origin application header. Download paths are constrained to
the outputs directory. The service is intentionally bound to host localhost
by Compose; do not expose it to the internet as a public service.

The app is intentionally limited to the frozen 32-case pilot contract. It does
not offer editable physical parameters or lower accuracy settings to beginners.
Windows are paired by solver and split by family. The default data selection
returns to the original accepted pilot on restart.

## Verification

Run `python -m unittest discover -s tests -v` in a configured native environment,
or `docker compose --profile test run --rm test` to mount and run the same tests
in the data image. `docs/VERIFICATION.json` lists checks actually executed
for this packaging, separate from historical scientific acceptance. It must
distinguish building an image, verifying existing data, testing software,
qualifying numerical profiles, and generating a newly accepted full dataset.

## Memory for numerical generation

The full baseline uses several Julia worker processes and scientific plotting.
Allocate **8 GB or more** to Docker Desktop for generation; the app requires at
least 6 GiB of reported VM/container capacity as a conservative preflight.
The lightweight data/export edition needs much less. On Windows with a WSL2
backend, Docker may inherit its memory limit from WSL rather than expose a
Desktop slider; follow the current Docker/WSL resource instructions. This
packaging does not automatically change your computer's memory settings.
A memory preflight is an operational safeguard, not a numerical accuracy claim.
