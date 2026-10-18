# Roadmap implementation evidence

This checkpoint records executed mini-benchmarks and implemented changes. It
does not declare a new accepted dataset. The final run manifest and marker are
the authority for completed release checks. See [ROADMAP.md](ROADMAP.md).

## Measured selections

- The original common-tolerance profile missed complete windows for two DP8
  cases. A bounded five-profile sweep selected uniform `5e-14/5e-16` as the
  first passing candidate for both. Its state/reference check subsequently
  supplied potential paired windows for all 32 cases. Sampling and full current
  qualification still need the final release run.
- The checksum mini-benchmark separated JSON encoding from hashing. On 501,237
  payload bytes, the string SHA path took about 0.385 s; the dense-byte SHA path
  including conversion took about 0.00138 s. All digests matched. The production
  SHA-256 algorithm and schema byte contract are unchanged.
- A complete one-case archive passed Julia and real Python readback in the
  diagnostic run. Its Julia export took 8.715 s including initial compilation.
  This is not a full 32-case runtime claim.
- All 32 reference checkpoints were imported after checking the original source
  archive, unchanged numerical dependencies/model, effective inputs, grids,
  precision, and every reference/disagreement series against verified HDF5.
- Zstd level 1 remains an archival candidate. Its fixture was 65% smaller, but
  complete BigFloat loading was slightly slower. Levels 3/6/9 were larger and
  slower on that fixture. These alternatives are excluded from the production
  path pending a demonstrated benefit; experimental evidence remains available.

## Implemented, awaiting full current acceptance

- Dense-byte dataset hashing, bounded file hashes, explicit HDF5 handle closure,
  one-dataset verification storage, and per-file stage timing.
- Disk-backed, checksum-verified references and independently committed imports.
- Exact-source case-stage resume and validated-context export without ODE solves.
- Python runtime/dependency preflight before numerical jobs.
- Repeated-prefix/window identity checks as well as numeric agreement.
- Release-aware Python readers and a NumPy batch adapter with immutable source
  views, separate split selection, and no implicit normalization/downcasting.
- Focused checksum, cache rejection, release rejection, and batch ownership tests.

## Remaining acceptance work

1. Run the complete current software/physical qualification and fix failures
   without weakening scientific budgets.
2. Revalidate all cached references, both production methods, sampling windows,
   representative BigFloat method comparisons, and repeats.
3. Run matched-error benchmarks and regenerate the required figures.
4. Verify a full export in Julia/Python and measure actual storage time.
5. Exercise supported export-only and resume paths, then independently audit
   manifests, splits, windows, provenance, raw precision, and training batches.

Executed evidence is in local ignored artifact directories
`targeted-diagnostics-v1`, `candidate-check-v1`, `reference-cache-v1`, and
`zstd-exploration-v1`. The storage profile following the first two-case sweep
was interrupted; its partial run is explicitly UNVERIFIED. The completed
checksum and full-candidate diagnostics were separate runs. Preserve the failed
original pilot and interrupted diagnostics alongside any later accepted release.
