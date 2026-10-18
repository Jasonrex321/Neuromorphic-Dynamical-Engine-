# Git checkout setup

Generated data are not included in Git. First restore the original accepted pilot
using [Data setup](../data/README.md). Existing distribution instructions below
apply after that step. Full numerical regeneration does not require old data but
needs the larger solver edition, adequate RAM and fresh acceptance checks.

# User guide

## What this project does

Imagine a spring that behaves nonlinearly, loses energy through damping, and
receives a repeating push. The Duffing equation describes its motion. This
program calculates position and velocity and checks how accurate those numbers
are. It then makes examples for a forecasting model: observe recent motion,
predict the next positions, and use the known repeating push.

The first accepted pilot is included. The program does not train a neural
network, produce quantum hardware measurements, or prove a Koopman benefit.
All physical quantities are **nondimensional**; the time axis is not
automatically seconds and position is not automatically metres.

## Recommended first use: Docker, no terminal required

Install and open Docker Desktop with its Linux engine. From File Explorer,
double-click **START HERE.cmd**. The first start builds the lightweight image;
follow its progress window and wait for the browser to open at
**http://localhost:8765**. Future starts reuse the image. Host Python and Julia
are not needed in this mode.

In the browser, open **Use the data**, select **Task 1 — A=0.2** and
**DP8 — recommended starting point**, and click **Show one example**. Then
click **Create training export**. Download the individual files, or open the
project's `outputs/training-exports` folder directly. The original data are
mounted read-only; generated files persist in the visible host outputs folder.

**Check all original data** verifies file hashes; it does not rerun the solvers.
The initial acceptance-record badge alone does not claim those file checks ran
in this session. Export operations verify their selected source before use.

For regeneration, open **tools/START SOLVER WITH DOCKER.cmd**. It builds the
larger Julia edition and opens **http://localhost:8766**. Its first build and
first Linux reference generation can take considerable time. Use **Create
another dataset** there. New Linux results must independently pass acceptance.

Use **STOP DOCKER.cmd** when finished. Stopping retains files but also stops
any active container numerical job. Share the entire project/data folder with
other users; an image alone does not include the bind-mounted accepted data.
Linux/macOS users can use the Compose commands in the technical notes.

## Optional first use: native desktop application

1. In File Explorer, open this project folder.
2. Double-click **tools/START LOCAL APP.cmd**. The terminal may appear briefly; the desktop
   application then opens. The launcher does not change system execution policy.
3. Wait for **Ready — accepted pilot and all four training files verified**.
4. Open **Use the data**. Start with **Task 1 — A=0.2** and **DP8 — start here**.
5. Click **Show one example**. Blue is observed position; orange is the future
   target. The dotted line marks the forecast origin, the last observed sample.
6. Click **Create training export**. Wait for the verified-export message.
7. Click **Open my latest export**. The export folder contains three `.npz`
   files and its own READ ME and source/checksum summary.

Every export gets a unique name such as
`outputs/training-exports/A0p2-dp8_DATE_TIME_ID`. An existing export is never
replaced. An `INCOMPLETE.json` file means the export is unfinished or failed;
use an export only when it has `EXPORT_COMPLETE.json` with status PASS.

The two amplitudes are separate learning tasks. A=0.3 is a different periodic
push strength, not a promise of a chaotic or harder regime. IRKGL16 is the
alternative numerical method. Its files contain the same qualified example
locations as DP8, allowing a controlled solver comparison.

## What a training example contains

A **case** chooses a starting position, velocity and forcing phase. A
**window** extracts 256 observed samples and the next 256 target samples from
one case. The last target is one nominal forcing period after the forecast
origin. The original pilot has 32 cases and 1,378 windows, represented by both
solvers. Windows overlap; they are not independent experiments.

The Python export arrays are:

| Name | Shape | Meaning |
|---|---|---|
| `history` | `(N, 256, 3)` | Position, cosine forcing phase, sine forcing phase, in that order. |
| `target` | `(N, 256, 1)` | Future positions to predict. |
| `future_phase` | `(N, 256, 2)` | Known future cosine and sine phase. These are forcing features, not measured future positions. |
| `history_time` | `(N, 256)` | Actual timestamps of observed samples. |
| `target_time` | `(N, 256)` | Actual timestamps of future target samples. |
| `case_id` | `(N,)` | Source trajectory identity. |
| `family` | `(N,)` | Initial-position/velocity family used to keep partitions separate. |
| `origin` | `(N,)` | Zero-based source index of the last observed sample. |

`N` is the number of examples in that partition. Values are Float64 and are
not normalized, rounded to Float32, or given artificial noise. Velocity is
kept in the original archive for diagnostics and is excluded from inputs.

## Use the files in Python

Choose the export folder the application created. Replace only `export_folder`
with that folder's address (copy it from File Explorer):

```python
from pathlib import Path
import numpy as np

export_folder = Path(r"X:\School\NN Project\DuffingNumIntegrate\outputs\training-exports\YOUR_EXPORT")
with np.load(export_folder / "train.npz", allow_pickle=False) as data:
    history = data["history"]
    target = data["target"]
    future_phase = data["future_phase"]
print(history.shape, target.shape, future_phase.shape)
```

Use `train.npz` to fit the model. Use `validation.npz` to select settings. Use
`test.npz` for final evaluation. Fit normalization statistics on **training
data only** and apply those same statistics to validation and test. Do not
combine the two amplitude tasks without defining a parameter-conditioned model.
Both solver versions of a family belong to the same partition.

The `.npz` export materializes overlapping windows, so it can be larger than
the compact `.h5` source. Advanced users can use the original verified
`TrainingDataset` reader directly; see the technical notes.

## Look at a spreadsheet-friendly example

In **Use the data**, choose **Save example as CSV**. Find it under
`outputs/previews/`. Open `one-example.csv` in Excel, another spreadsheet
program, or a text editor. The `role` column distinguishes observed history
from future target. There are 512 data rows and five columns: role, time,
position, cosine phase and sine phase. This is one preview, not the entire
training dataset. No normalization should be fitted from a mixed-role preview.

## Generate another dataset in the native desktop application

Existing data are ready without this step. Use **Create another dataset** only
when you want another numerical run of the same frozen 32-case experiment.

1. Check **Help & files → Check software setup**. Julia 1.12.6 is required.
2. If packages are missing, run `tools/SET UP JULIA.cmd`. It instantiates the
   saved package versions and may need internet access and significant disk.
3. Choose **Start a new validated run**, read the explanation and confirm.
4. Follow the log in the window. Each job has its own folder under
   `outputs/solver-runs/validated-pilot_DATE_TIME_ID/`. The child `run-*` folder
   contains its actual scientific results. Logs may pause while a solver or
   qualification is working; there is no invented percent-complete estimate.
5. Wait for **ACCEPTED**. A successful intermediate solve or a live process is
   not dataset acceptance. An incomplete run keeps its diagnostics.
6. Choose **Use an accepted results folder…**, select that child `run-*` folder,
   and let the application verify it. It must use the supported frozen pilot
   contract. You can then export its training files from **Use the data**.

Selection lasts for this application session. Reopening starts from the
original accepted pilot. **Help & files → Switch back to the original pilot**
also restores that selection. The original pilot is never overwritten.

The pipeline runs software tests, independent analytic and energy checks,
both production methods, refined references, sampling checks, repeat checks,
benchmarks, figures and Julia/Python export verification. Compatible reference
caches avoid recalculating reference trajectories, but do not transfer release
approval. Qualification still runs. Generating new references is substantially
slower than using the included cache. No runtime is guaranteed.

**Stop this run** stops that job and its Julia workers after confirmation.
Partial files are kept as diagnostics. Closing the window while generation is
active asks whether to leave it running in the background. If you do, monitor
`progress.log` and `details.log` in that job folder; reopening the application
does not reattach its live monitor. A stale `job.json` is not proof of a live run.

## Setup and moving the folder

Docker usage needs only Docker Desktop and a browser. Native usage of existing
data needs Python 3.11+ with Tk, NumPy and h5py. On this machine
the launcher discovers the installed Python automatically. If Python is not
installed, install a supported Python with Tk from the official Python or
Anaconda distribution; then use `tools/SET UP PYTHON.cmd` to install the pinned
data packages. Julia is needed only to generate numerical data.

Julia regeneration is pinned to **1.12.6**. If using Juliaup, its command to
install this specific version is `juliaup add 1.12.6`. The application checks
the version before starting a run. Do not substitute another version silently.

The folder can be moved as a whole. New application paths are relative to its
location. `settings.local.json` records detected executable locations for this
machine; missing executables are searched for again. A different computer may
need its own Python/Julia setup. Do not move just the data folder and expect
the launcher, engine or packages to accompany it.

## Troubleshooting

| What you see | What to do |
|---|---|
| Nothing opens | Open `READ ME FIRST.html`; check Python with Tk. See `outputs/startup-error.log` if present. |
| Missing NumPy or h5py | Run `tools/SET UP PYTHON.cmd`, then reopen the app. |
| Data missing or changed | Restore the original accepted folder. Do not edit its checksums to force a pass. |
| Julia not found or wrong version | Existing data still work. Install/find Julia 1.12.6 for regeneration. |
| Packages missing | Run `tools/SET UP JULIA.cmd`. Installation may need internet. |
| Run says INCOMPLETE | Read that job's `details.log`, `ERROR.json` or `INCOMPLETE.json`; retain it as diagnostics. Use the existing accepted pilot. |
| Results folder is rejected | Select the child folder with `ACCEPTED.json`, not a partial job; only the frozen pilot contract is supported. |
| Cannot write an export | Check free disk space and that the project folder is writable. No existing export will be replaced. |
| You see old C: paths in reports | Those are historical provenance. Current app paths are relative; old audit helpers/checkpoints are not the beginner interface. |
| CSV opens but plots look different | It contains one example. Overview figures show representative full trajectories, including diagnostic tails. |

## Accuracy and interpretation

Only listed windows meet the accepted pointwise and sampling criteria. The
full raw trajectories include unverified tails. The pilot does not prove
long-time attractor statistics, universal chaotic classification, or improved
ML predictions. The accepted result is empirical numerical validation, not a
rigorous error bound. Changing physical parameters, sampling, precision,
dependencies or thresholds is an advanced task requiring the appropriate
approval and fresh validation.

## Memory for numerical generation

The full baseline uses several Julia worker processes and scientific plotting.
Allocate **8 GB or more** to Docker Desktop for generation; the app requires at
least 6 GiB of reported VM/container capacity as a conservative preflight.
The lightweight data/export edition needs much less. On Windows with a WSL2
backend, Docker may inherit its memory limit from WSL rather than expose a
Desktop slider; follow the current Docker/WSL resource instructions. This
packaging does not automatically change your computer's memory settings.
A memory preflight is an operational safeguard, not a numerical accuracy claim.
