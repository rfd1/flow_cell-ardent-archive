# Flow Cell 1D Artifacts

Tracked artifacts in this directory are the canonical paper outputs:

- `papers/manuscript_tipm.pdf`: latest built manuscript PDF, stored under
  `artifacts/papers/manuscript_tipm.pdf`.
- `papers/supplementary_information.pdf`: latest built Supplementary
  Information PDF, stored under `artifacts/papers/supplementary_information.pdf`.
- `figures/flow-cell-1d/*.png`: generated figures referenced by
  `../latex/manuscript_tipm.tex` and `../latex/supplementary_information.tex`.

Regenerate the manuscript-facing artifacts with:

```bash
cd papers/flow-cell-1d
FORCE=1 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
make verify-artifacts
```

The script writes the selected C2 dry-end capped VGM convergence ladders,
Kirchhoff-transform plot, and bottom-flux figures referenced by
`latex/supplementary_information.tex`, the sigma-min summary CSVs, the final capped relative-w10
parameter-identification CSV/figure, copied capped model-selection evidence,
and the PDFs. It finishes by running `scripts/verify_manuscript_artifacts.py`.

Use `RUN_MODEL_SELECTION=0` only when intentionally skipping the copied
model-selection evidence during a partial rerun.

Exploratory runs, temporary solver output, LaTeX intermediates, and full
regenerated bundles should stay untracked. The GitHub Actions paper-artifact
workflow rebuilds the complete bundle on push and uploads it as a workflow
artifact.
