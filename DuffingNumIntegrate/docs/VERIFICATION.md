# Packaging verification

The original 120 files remain byte-identical after reorganization. The accepted
manifest SHA-256 is recorded in VERIFICATION.json. Numerical source/configuration
and the frozen dependency environment were preserved. The sole engine patch
makes source provenance work outside a Git checkout; its diff is archived.

Executed checks:

- 11 user-workflow tests passed on native Windows and in Linux Docker.
- Every exported window across both tasks and methods matches its qualified
  source, including partition identities, values, shapes and timestamps.
- 274 existing engine regression tests passed on Windows and Linux.
- Both Julia methods passed short independent driven-analytic packaging checks.
- Standalone source archive round-trip and preserved baseline hashes passed.
- Both images built; the frozen Julia Manifest remained unchanged.
- The browser displayed a real trajectory and completed a verified export with
  working output links. Screenshots are included in this directory.
- PowerShell launcher parsing and Compose configuration checks passed.

Logs and detailed machine-readable evidence are in outputs/verification and
VERIFICATION.json. An initial helper syntax failure remains recorded alongside
the successful rerun. No failed output was promoted to reference data.

This is packaging verification, not acceptance of a new Linux pilot. No new full
32-case dataset was generated. Current Docker capacity is about 3.8 GiB; full
generation is blocked below 6 GiB, with 8 GB or more recommended. Existing data
exports work at the current allocation. No host memory settings were changed.
No image was published to a registry. Nontechnical human usability testing and
accessibility certification remain unperformed.
