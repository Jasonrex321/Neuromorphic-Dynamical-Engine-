# Usability review and design decisions

## User goal

A new user should be able to find the entry point, understand what the data
represent, inspect an example, create usable training files, locate them, and
recognize incomplete output without reading Julia or opening a terminal.

## Inspection findings and remedies

| Observed issue | Consequence for a beginner | Implemented remedy | How to check |
|---|---|---|---|
| The moved folder contained results and audits, not the solver application. | Instructions referenced code outside the new folder. | Recover the recorded source archive, include the engine, make normal paths relative. | Compare recovered source hashes and test from the new location. |
| Timestamped run name and audit scripts dominated the root. | No obvious first action; accidental execution of research helpers. | `START HERE.cmd`, offline illustrated guide, named data/output/archive areas. | Inspect the root and follow the first-use guide. |
| HDF5 is unfamiliar to nontechnical users. | User cannot see a usable input/target example. | Browser chart, clearly labeled CSV preview, verified NPZ training partitions. | Compare all exported arrays and CSV values with qualified source windows. |
| a1/a2 and method acronyms carried the meaning. | Wrong task or solver selected. | Task labels with amplitude, counts, and a recommended starting method. | Check labels against manifest coverage. |
| Reference archive was much larger than training files. | User loads 952 MB unnecessarily. | Separate data-use and regeneration flows; lightweight Docker edition. | Confirm normal export reads only selected training data. |
| Python/Julia/package installations are machine-specific. | Sharing breaks setup. | Containerized browser app; optional full Julia edition with frozen packages. | Actually build/start images and run cross-language integrity/array tests. |
| Original reports contain absolute paths. | A move looks like data corruption or broken usage. | Preserve historical provenance, add relocation note and current relative instructions. | Verify accepted file hashes remain unchanged after reorganization. |
| “Success” could mean one solver returned. | User mistakes partial data for accepted training data. | Distinguish live, incomplete, accepted, and verified-derived-export states. | Reject mismatched markers, changed files, partial exports and failed new runs. |
| Training partitions and phase features are easy to confuse. | Leakage or future targets used as inputs. | Automatic three-file export, named arrays, role-labeled preview and train-only normalization guidance. | Inspect identities, shapes, roles and source equality. |
| A long solver run appeared silent. | User restarts jobs or assumes failure. | Live log, explicit first-run cost, stop control, persistent output folders. | Exercise process/status classification without claiming a percent estimate. |

## Entry point and navigation

The default entry point uses Docker and opens a browser. Existing data come
first; regeneration is a separate, deliberately slower action. The native Tk
app remains optional for users with Python already installed. Users do not
need to choose a new numerical tolerance to complete the main task.

The browser uses readable contrast, labeled controls, responsive layouts,
keyboard focus indicators and a live status region. The native app uses
scrollable pages for smaller displays. An offline HTML guide remains readable
when either runtime cannot start.

## File naming policy

Use readable outer folders and dated, unique names for new exports. Retain
accepted internal filenames because they are bound by the manifest. Give them
friendly labels instead of rewriting the validated release. Do not delete old
diagnostics or hide failure records to make the root look tidy.

## Boundaries

The novice path is data preparation, not network training, a general Duffing
parameter editor, or public hosting. Container portability does not transfer
scientific qualification across platforms. Arbitrary hardware compatibility,
accessibility certification, and testing by nontechnical human participants
have not been assumed. Actual executed evidence belongs in VERIFICATION.json.
