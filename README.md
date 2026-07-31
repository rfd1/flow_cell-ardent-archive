Flow Cell 1D TIPM Submission
============================

This repository is focused on one submission goal: prepare
`submission/manuscript_tipm.tex` for *Transport in Porous Media*.

Repo Map
--------

- `submission/`: the self-contained main-text package. The manuscript, the
  bibliography, and flat copies of the figures it includes all sit at one level,
  so the folder compiles in place and zips as-is for Editorial Manager.
- `latex/`: supplementary information and the internal theory/implementation notes.
- `sn-article-template/`: upstream Springer Nature authoring template, kept as the
  provenance for the class and bibliography style vendored into `submission/`.
- `src/flowcell_1d/`: Python package used by the manuscript computations and checks.
- `scripts/`: manuscript artifact, plotting, verification, and LaTeX helper entrypoints.
- `experiments/`: calibration/legacy-data workflows still used by manuscript artifacts.
- `data/`: raw/reference data needed by the active paper workflows.
- `assets/`: editable figure sources and non-submission source images.
- `artifacts/`: first-class manuscript outputs and source data needed to verify them.
- `tasks/`: local planning and review notes.

Common Commands
---------------

- `python -m pip install -e ".[dev]"`: install the package in editable mode.
- `pytest --collect-only -q`: verify test discovery.
- `pytest tests/unit -q`: run the unit suite.
- `make latex`: build `submission/manuscript_tipm.tex` inside `submission/`, then copy
  the PDF to `artifacts/papers/manuscript_tipm.pdf`.
- `make latex-si`: build `latex/supplementary_information.tex`.
- `make submission-zip`: package the main-text sources as
  `artifacts/papers/tipm-submission.zip` for upload.
- `make latexdiff`: build a diff PDF against `LATEXDIFF_BASE` (default `HEAD`).
- `make verify-artifacts`: check manuscript-facing PDFs, figures, tables, inline values, and source CSVs.
- `make update-artifacts`: regenerate the manuscript-facing artifact bundle.
- `make suite-dry-run`: print the legacy broad 1D reproduction workflow without solver work.

Manuscript Artifact Workflow
----------------------------

The active manuscript source is `submission/manuscript_tipm.tex`.
The supplementary diagnostics and proof material are in
`latex/supplementary_information.tex`.

`submission/` holds duplicates of the two figures the manuscript includes, because the
uploaded package cannot reach into `artifacts/`. `make verify-artifacts` compares those
copies byte for byte against `artifacts/figures/flow-cell-1d/` so they cannot go stale.
Documents under `latex/` still cite `\bibliography{references}`; the build scripts export
`BIBINPUTS` so BibTeX finds `submission/references.bib`.

The manuscript-facing numerical workflow is:

```bash
FORCE=1 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
make verify-artifacts
make latex
make latex-si
```

`run_flow_cell_1d_manuscript_artifacts.sh` regenerates the selected C2
dry-end capped VGM convergence ladders, Kirchhoff-transform plot,
supplementary convergence and flux-diagnostic figures, sigma-min summary CSVs,
the final capped relative-w10 parameter-identification artifacts, copied
model-selection evidence, and the compiled PDFs.

For faster audits, `make verify-artifacts` is non-solving: it checks that the
current TeX, CSVs, generated figures, inline numerical values, and PDFs agree
with the artifact contracts.

Artifact Policy
---------------

Canonical paper outputs that are directly referenced by the manuscript or
needed by the verifier may be tracked under `artifacts/`. Exploratory runs,
temporary solver output, LaTeX intermediates, caches, and broad regenerated
bundles stay ignored, preferably under `scratch/` or ignored subdirectories.

The GitHub workflow should run tests and the non-solving verifier. It should
not regenerate or upload heavyweight paper artifact bundles.
