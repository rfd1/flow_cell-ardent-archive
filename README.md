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
- `make latexdiff`: build a diff PDF against `LATEXDIFF_BASE` (default
  `submitted/tipm-2026-07-31`, the tag on the submitted manuscript).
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
copies byte for byte against `artifacts/figures/flow-cell-1d/` so they cannot go stale,
and checks that `SUBMISSION_FILES` in the `Makefile` still lists everything the
manuscript needs, so a new figure cannot be left out of the upload.

`references.bib` lives in `submission/`, and `latex/references.bib` is a symlink to it,
so the documents under `latex/` resolve `\bibliography{references}` under latexmk,
Overleaf, and editor integrations as well as under `make`. The build scripts also export
`BIBINPUTS`, which is what resolves the bibliography for the latexdiff build, since that
one compiles out of a scratch directory.

Submission package
------------------

Build with `make latex`, package with `make submission-zip` (writes
`artifacts/papers/tipm-submission.zip`). The zip is source-only, six files: manuscript,
bibliography, class, style, and the two figures. The journal compiles the PDF.

The main text uses `\documentclass[pdflatex,sn-basic,referee]{sn-jnl}`. `sn-basic`
without the `Numbered` option is the Springer Basic author-year style TIPM specifies;
`referee` gives the double line spacing Springer asks for at the review stage, so drop it
for a single-spaced copy.

Standing decisions, which the journal's own submission form does not record:

- Data Availability, Code Availability, and Ethics approval statements were removed
  deliberately (2026-07-31), the author having confirmed against the journal guidelines
  that they are optional here. Do not re-add them. Funding, Competing Interests, Author
  Contributions, commercial products, and AI use do appear, and must keep matching what
  was entered in Editorial Manager.
- `sn-jnl` has no ORCID macro, so the corresponding-author iD (0000-0001-9925-5748) lives
  here rather than in the manuscript source.
- If the Springer template ever has to be abandoned, commit `bce131c` is the same
  manuscript as a format-neutral `article`-class package.

Peer-review round
-----------------

The submitted state is the annotated tag `submitted/tipm-2026-07-31` on commit `6cfb949`:
the six `submission/` upload files, `cover_letter.tex`, and the supplementary information,
exactly as Editorial Manager received them. It is the default `LATEXDIFF_BASE`, so
`make latexdiff` builds the change-marked PDF that accompanies a response to reviewers.
Leave the tag where it is once reviewers hold that PDF; a revised submission gets its own
tag (`submitted/tipm-<date>-r1`). The earlier internal round diffed against `bd1104e`.

`make latexdiff` needs the manuscript to exist at the same repo path in the base revision,
so a base older than the 2026-07-31 move to `submission/` fails. For an older base, run
`git show <base>:latex/manuscript_tipm.tex > old.tex && latexdiff old.tex submission/manuscript_tipm.tex`.

The manuscript and code use the exact dry-N2 gas balance (2026-07-12). The historical fit
CSVs `fit-results-rational-*`/`fit-results-relative-*` under
`artifacts/simulations/flow-cell-1d/compare_to_flow_cell/` predate the characteristic-flux
convention fix in `experiments/compare_to_flow_cell/run_relative_bounded_refit.py` and
`fit_legacy_1d_results.py` (their `pi_scale` columns are in feed-pressure units); the
manuscript-cited capped-VGM fit artifacts were regenerated with the corrected
outlet-pressure convention.

Vendored template files
-----------------------

`submission/sn-jnl.cls` and `submission/sn-basic.bst` are the Springer Nature journal
class and Springer Basic author-year bibliography style. Neither ships with TeX Live, and
the submission system needs both in the upload, so they are committed rather than
installed. They came from the Springer Nature LaTeX author support page,
<https://www.springernature.com/gp/authors/campaigns/latex-author-support>, downloaded
2026-07-31. `sn-basic.bst` self-reports `2024/07/19 v1.1`; `sn-jnl.cls` is docstrip-generated
from `classes.dtx` and carries no version string. Both are distributed under the LaTeX
Project Public License 1.3c. Treat them as read-only upstream files: to update, re-download
the template and replace them wholesale.

`sn-jnl.cls` uses carriage-return line endings, as Springer ships it, so git and `grep` see
it as a single line. TeX reads it correctly; leave the line endings alone.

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
