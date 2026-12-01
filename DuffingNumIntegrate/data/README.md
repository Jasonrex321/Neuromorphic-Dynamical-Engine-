# Accepted pilot data

I put the generated data in the [GitHub release](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/releases/tag/duffing-team-handoff-v1)
so the team can get the original bytes without adding large binaries to Git history.
Download `duffing-pilot-training-v1.zip`. Extract it at the repository root.
The resulting path in this directory is `accepted-pilot/ACCEPTED.json`.
The training files can be verified and exported as soon as the ZIP is extracted.

The accepted `manifest.json` SHA-256 is:

```
3eae4bc4ba0b4b74098a80e657a041c813a20c63ef8e6135c5677607cb1adb3e
```

For the full audit, download `raw.h5` into the same `accepted-pilot` directory.
Use **Check all original data** to verify the matching acceptance record and
all five numerical-data checksums. Keep the original asset filenames.

The original pilot has 32 cases and 1,378 paired windows. Raw tails are not
qualified training examples. New Linux-generated output requires its own full
acceptance checks; Docker packaging alone is not scientific validation.

I use the larger solver edition when I need a new pilot. Its generation and
qualification steps are in the [Julia solver guide](../engine/DuffingReference/README.md).
