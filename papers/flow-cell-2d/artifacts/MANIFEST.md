# Flow Cell 2D Artifacts

Tracked artifacts in this directory are the canonical paper outputs:

- `papers/flow-cell.pdf`: latest built 2D extension manuscript PDF.
- `papers/memo-new-linearization.pdf`: latest built memo PDF.
- `figures/*.png`: generated figures referenced by `../latex/flow-cell.tex`.
- `simulations/memo-manufactured/*.{csv,txt}`: compact scorecards and notes
  used to audit the memo convergence claims.

Exploratory runs, temporary solver output, LaTeX intermediates, and full
regenerated bundles should stay untracked. The GitHub Actions paper-artifact
workflow rebuilds the complete bundle on push and uploads it as a workflow
artifact.
