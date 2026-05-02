# Flow Cell 1D Artifacts

Tracked artifacts in this directory are the canonical paper outputs:

- `papers/flow-cell-1D.pdf`: latest built manuscript PDF.
- `figures/flow-cell-1d/*.png`: generated figures referenced by
  `../latex/flow-cell-1D.tex`.

Exploratory runs, temporary solver output, LaTeX intermediates, and full
regenerated bundles should stay untracked. The GitHub Actions paper-artifact
workflow rebuilds the complete bundle on push and uploads it as a workflow
artifact.
