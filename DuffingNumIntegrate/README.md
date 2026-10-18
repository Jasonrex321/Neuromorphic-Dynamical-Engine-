# Using this Git checkout

This repository stores the application, frozen Julia engine, Docker definitions,
documentation and tests. Generated datasets, local settings, package caches and
outputs are deliberately excluded. **Before using the included accepted-data
workflow, restore the separate data folder as described in [Data setup](data/README.md).**
The screenshots and packaging verification report describe the original tested
distribution; they do not imply that data or verification logs are inside Git.

Windows users can then double-click `START HERE.cmd` with Docker Desktop running.
Linux users can run `mkdir -p data outputs` and `docker compose up -d --build app`,
then visit http://localhost:8765. Linux/amd64 images were tested; other platforms
require their own checks. A first build requires network access to official
container images and package registries.

# Duffing Solver

**Start by double-clicking `START HERE.cmd`.** With Docker Desktop running, it
opens the browser application at **http://localhost:8765**. The first start
builds a small image and downloads its Python dependencies; later starts reuse it.
If you only want to read about the project, open **READ ME FIRST.html** instead;
the illustrated guide works without Python or Julia.

The first dataset is already accepted and ready to use. You do not need to run
the numerical solver again to prepare training examples.

1. Open **Use the data** in the browser application.
2. Keep **Task 1 — A=0.2** and **DP8 — start here** for your first attempt.
3. Click **Create training export**. Download the files or open `outputs/training-exports` in File Explorer.
4. Read the export's `READ ME.txt`. It explains `train.npz`, `validation.npz`
   and `test.npz`. A Python example is in [the user guide](<docs/USER GUIDE.md>).

The program prepares numerical data; it does **not** train a neural network.

| Folder | What it is for |
|---|---|
| `data/accepted-pilot` | Original accepted data, scientific reports and figures. Leave its internal filenames unchanged. |
| `outputs/training-exports` | Your new training/validation/test exports. |
| `outputs/previews` | Single-example CSV files for inspecting the data. |
| `outputs/solver-runs` | New numerical runs, progress and failure diagnostics. |
| `app` | Desktop application and data-export tools. |
| `engine/DuffingReference` | Julia numerical engine and original advanced documentation. |
| `cache` | Julia packages and compatible numerical references that speed regeneration. |
| `archive/original-run-tools` | Preserved original scripts and logs, including historical paths. |
| `docs` | Beginner guide, file dictionary, troubleshooting and technical notes. |

**Recommended setup:** Docker Desktop with its Linux engine. Host Python and
Julia are unnecessary for Docker. Use `tools/START SOLVER WITH DOCKER.cmd` for
the larger numerical generation edition at localhost:8766. That first build
also downloads Julia 1.12.6 and the frozen Julia packages. Stop the services with
`STOP DOCKER.cmd`; data and exports stay in this folder.

**Optional native setup:** `tools/START LOCAL APP.cmd` needs Python 3.11+ with
Tk, NumPy and h5py. Native regeneration also needs Julia 1.12.6. Use
`tools/SET UP PYTHON.cmd` or `tools/SET UP JULIA.cmd` if needed. Windows package
caches are not automatically Linux caches; each platform is qualified separately.

The accepted pilot contains **32 starting cases and 1,378 overlapping paired
windows**, split by initial-state family. It does not certify all raw samples
for ten periods and does not establish a QTDNN or Koopman improvement.

See [User guide](<docs/USER GUIDE.md>), [Files and terms](<docs/FILES AND TERMS.md>),
[Technical notes](<docs/TECHNICAL NOTES.md>), and [Usability review](<docs/USABILITY REVIEW.md>).

For full container numerical generation, allocate **8 GB or more of Docker RAM**.
The app checks for at least 6 GiB of reported VM/container capacity before
starting a full run. The lightweight data/export edition works with less.
