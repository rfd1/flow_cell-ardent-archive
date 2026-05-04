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

The script writes the exact rational gas-mobility convergence ladders and
bottom-flux figures referenced by `latex/supplementary_information.tex`, the
sigma-min summary CSVs, the final relative-w10 rational parameter-identification
CSV/figure, the rational `lambda_g_b` profile diagnostic, the VGM-tail staged
diagnostic, and the PDFs. It finishes by running
`scripts/verify_manuscript_artifacts.py`.

Use `RUN_VGM_TAIL=0` only when intentionally skipping the SI
VGM-tail diagnostic during a partial rerun.

Exploratory runs, temporary solver output, LaTeX intermediates, and full
regenerated bundles should stay untracked. The GitHub Actions paper-artifact
workflow rebuilds the complete bundle on push and uploads it as a workflow
artifact.
