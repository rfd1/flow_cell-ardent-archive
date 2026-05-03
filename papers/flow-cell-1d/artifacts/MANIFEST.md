# Flow Cell 1D Artifacts

Tracked artifacts in this directory are the canonical paper outputs:

- `papers/flow-cell-1D.pdf`: latest built manuscript PDF.
- `figures/flow-cell-1d/*.png`: generated figures referenced by
  `../latex/flow-cell-1D.tex`.

Regenerate the manuscript-facing artifacts with:

```bash
cd papers/flow-cell-1d
FORCE=1 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
```

The script writes the exact VGM convergence ladders and bottom-flux figures
referenced by `latex/flow-cell-1D.tex`, the sigma-min summary CSVs, the final
relative-w10 VGM parameter-identification CSV/figure, and the PDF. It finishes
by running `scripts/verify_manuscript_artifacts.py`.

Exploratory runs, temporary solver output, LaTeX intermediates, and full
regenerated bundles should stay untracked. The GitHub Actions paper-artifact
workflow rebuilds the complete bundle on push and uploads it as a workflow
artifact.
