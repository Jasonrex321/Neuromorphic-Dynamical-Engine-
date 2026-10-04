# Contributing

## Research workflow

1. Select or create an issue with a specific question and deliverable. Avoid duplicating the four existing Phase 0 tasks.
2. Create a branch such as `docs/qt-audit` or `research/biological-dynamics`.
3. Make a small change with citations and explicit evidence status.
4. Run `python scripts/check_docs.py`.
5. Open a pull request that links the issue, summarizes the conclusion, and records validation and limitations.

Close a research issue only after its deliverable has been reviewed. Creating an outline or collecting citations does not complete the investigation. Preserve blockers until their reason is resolved and recorded.

## Evidence standards

- Separate **published finding**, **our inference**, **proposed experiment**, and **unresolved question**.
- Verify equations and implementation claims against full text or official source code before treating them as established.
- Cite a DOI, publisher page, or author repository. Prefer the published version when available and identify preprints.
- Link important references to the shared Zotero library with the `Phase 0` tag. Check for duplicates before importing.
- Distinguish a paper's demonstrated result from what we hope to transfer to our model.
- Document search terms, date, scope, and screening depth for prior-art work. Do not equate absence in a search with proof of novelty.

## Model and experiment records

When implementation begins, record equations, units or normalization conventions, parameters, integrator/time step, initial conditions, random seeds, stimulus generation, and readout thresholds. Separate training, validation, and test trajectories. Overlapping windows must not cross data splits.

For feature ablations, control feature dimension and fitting budget where practical. Keep negative results and numerical failure cases. Hypergraphs remain deferred unless the team explicitly revisits the scope.

## Files and data

- Use the named root documents for Phase 0 deliverables and `docs/literature/` for citation resources.
- Future code, configurations, tests, and notebooks should be added with actual implementations rather than empty placeholders.
- Keep generated outputs, large datasets, credentials, local environments, and licensed PDFs out of commits.
- Share data sources and reproduction instructions. Confirm dataset rights before adding data.
- Keep UTF-8 text, descriptive filenames, and relative links within the repository.

## Checks

The documentation check validates required setup files, local Markdown links, bibliography counts/identifiers, and the deferred status of hypergraph references. It does not validate scientific findings or execute a neural model.
