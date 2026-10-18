# Files and terms

## Your everyday files

| Item | Meaning |
|---|---|
| `START HERE.cmd` | Starts the Docker browser application at localhost:8765. Docker Desktop must already be installed and running. |
| `READ ME FIRST.html` | Illustrated offline guide. No software installation is needed just to read it. |
| `STOP DOCKER.cmd` | Stops this project's containers; keeps data and outputs. Active container solver work stops too. |
| `tools/START SOLVER WITH DOCKER.cmd` | Starts the larger solver edition at localhost:8766. |
| `tools/START LOCAL APP.cmd` | Optional native Python/Tk desktop app, without Docker. |
| `outputs/training-exports` | One uniquely named folder per exported task/method. |
| `outputs/previews` | CSV previews containing one history/target pair. |
| `outputs/solver-runs` | Fresh solver jobs and all resulting diagnostics. |

## Original accepted data: `data/accepted-pilot`

| File | Meaning |
|---|---|
| `training_a1_dp8.h5` | Amplitude 0.2; DP8; 804 windows (608 train, 102 validation, 94 test). |
| `training_a1_irkgl16.h5` | Same task and window identities, IRK realization. |
| `training_a2_dp8.h5` | Amplitude 0.3; DP8; 574 windows (474 train, 54 validation, 46 test). |
| `training_a2_irkgl16.h5` | Same task and window identities, IRK realization. |
| `raw.h5` | Full raw trajectories, high-precision references and refinement evidence; about 952.5 MB. Raw tails can be unverified. |
| `ACCEPTED.json` | PASS marker binding the exact manifest checksum. File presence alone is insufficient; its contents must match. |
| `manifest.json` | Release gates, file checksums, validation, sampling, splits, coverage, solver settings and provenance. |
| `REPORT.md` | Historical scientific acceptance report and measurements. Its old absolute paths describe the original location. |
| `qualification.json` | Executed analytic/physical checks. |
| `compliance.json` | All 46 coding-rule dispositions and evidence map. |
| `figures` | Scientific overview images. Some display diagnostic tails; they do not certify every plotted sample. |
| `source.tar`, `Project.toml`, `Manifest.toml` | Original source snapshot and exact Julia dependencies. |
| `configuration.toml` | Intended pilot parameters, grids, tolerances, splits and window lengths. |
| `case-records`, `validated-context.bin` | Same-runtime technical checkpoints, including historical cache locations. They are not the portable data format or beginner interface. |
| Other audit JSON/log files | Scientific integrity, precision, reader, timing and recovery evidence. Retained unchanged. |

The four training files total about 5.38 MB. You do not need to load `raw.h5`
for training. HDF5 (`.h5`) is a structured data container, not a spreadsheet.
NumPy (`.npz`) is an array container the app prepares for Python workflows.
CSV is readable table text; the preview is deliberately only one example.

The internal accepted filenames stay unchanged because the manifest identifies
them. Friendly labels live in the application instead. The original run folder
was renamed to `accepted-pilot`; file contents and internal names were preserved.

## Glossary

- **Position x:** oscillator displacement in the declared nondimensional model.
- **Velocity v:** rate of change of position; retained for numerical validation.
- **Amplitude A:** size of the periodic forcing, 0.2 or 0.3 in this pilot.
- **Phase:** location within the periodic push cycle. Cosine and sine represent it continuously.
- **Case / trajectory:** one initial-value problem and its calculated motion.
- **Family:** a starting position/velocity pair. Phases, amplitudes and solver realizations of a family stay in one partition.
- **Window / example:** 256 observations followed by 256 position targets, taken from a qualified interval.
- **Forecast origin:** the last observed sample; `origin` uses zero-based indexing.
- **Target:** numerical future position a model is asked to predict. Do not pass it into the history inputs.
- **Training / validation / test:** fitting / settings selection / final evaluation partitions.
- **DP8 / IRKGL16:** two maintained numerical integration algorithms, not neural models.
- **Reference:** a more highly refined numerical comparison, not an exact mathematical oracle.
- **Checksum:** content fingerprint used to detect file changes; not by itself scientific validation.
- **PASS:** the stated check passed. **UNVERIFIED / INCOMPLETE:** do not treat it as accepted reference output.
- **Container / image:** an isolated running software environment / its packaged template. Neither is a replacement for acceptance tests.
- **Bind mount:** an existing project folder exposed inside Docker. Data are read-only; outputs remain writable and visible on the host.
- **Cache:** reusable packages or references. Compatibility is checked; a cache hit does not transfer scientific acceptance.

## Advanced and historical material

`engine/DuffingReference` contains the recovered implementation and its original
advanced docs. `archive/original-run-tools` preserves the moved audit scripts
and job logs. They contain original paths and should not be double-clicked as
current app launchers. `INSTALLATION.json` records this reorganization and source
recovery; it does not replace the original numerical acceptance marker.
