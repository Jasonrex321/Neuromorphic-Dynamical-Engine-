# nlin.CD paper draft: Duffing switch warnings

This folder holds the paper draft built from the fairness test in `experiments/duffing/evolution/fairness-test`. Sections III.F and III.G also report the extended study in `experiments/duffing/evolution/extended-study` (branch `claude/vibrant-pasteur-sw7u9p`, commit 0dfbaaf; merge it before submission so the Data availability path exists on `main`).

| File | Contents |
| --- | --- |
| `main.tex`, `references.bib` | Paper source (REVTeX 4.2, ASCII only) |
| `main.pdf` | Compiled draft |
| `figures/` | Figures 1 to 4 (PDF, TrueType fonts) |
| `data/regimes.json` | Lyapunov exponents, stroboscopic periods and long-run switch rates for the 720 test initial states |
| `data/rescore.json` | Independent rescoring: reproduction check, lead histograms, threshold sweeps, post hoc regime groups |
| `scripts/` | Scripts that produce the files above |

## Rebuild

From this folder, with NumPy, SciPy and Matplotlib (no PyTorch needed):

```text
python -I scripts/test_trajectories.py ../../experiments/duffing/evolution/fairness-test/protocol.json 1000 data/regimes.json 16
python -I scripts/rescore.py ../../experiments/duffing/evolution/fairness-test data/regimes.json data/rescore.json
python -I scripts/make_figures.py ../../experiments/duffing/evolution/fairness-test data figures
python -I scripts/check_source.py main.tex references.bib
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`scripts/lyapunov.py` is a smaller check from five fixed initial states, including the nominal setting (0.2, 0.3, 1.2).

For arXiv, upload `main.tex`, the generated `main.bbl` and the `figures/` folder. Leave out `.aux`, `.log`, `.out` and `.blg` files.

## Checks done for this draft (10 December 2026)

- Rescoring of the archived `scores.npz` with an independent implementation reproduced the per-trajectory counts of all six rules exactly.
- Regenerating the 720 initial states from the seeds and integrating with RK4 at step dt/16 reproduced the eligible switch count at every setting (1466 in total). At dt/8, settings 1 and 8 (both chaotic) differed by one switch each.
- Mathematica NDSolve (two test initial states per setting, 300 + 300 periods) agreed with the Python regime results.
- Symbolic checks in Mathematica: energy bound, divergence, symmetry, equilibrium eigenvalues, and dimensions of the scaling.
- Bibliographic fields of all 12 references were checked against Crossref records.

## Checks added on 17 December 2026

- `extended-study/verify.py` (run with a PyTorch stub, since it only replays saved scores): 40 study files match their checksums, the protocol and source hashes match, all 152 rule and condition cells replay with identical per-trajectory counts.
- A separate stratified bootstrap (10,000 resamples within setting) of the saved per-trajectory counts reproduced the primary intervals of the extended study to within 0.01, and gave the second-test-set and regime-group numbers in Table V.
