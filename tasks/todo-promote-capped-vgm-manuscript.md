# Promote C2 Dry-End Capped VGM Mobility

## Checklist

- [x] Preserve existing raw/capped VGM worktree changes and avoid reverting rational code paths.
- [x] Update manuscript text, gas-law equations, parameter table, fit values, figure references, abstract, and discussion.
- [x] Rewrite SI convergence/model-selection narrative around capped VGM evidence and demote rational to baseline comparison.
- [x] Rewrite relative mobility theory note conclusion/framing for capped VGM.
- [x] Update artifact-generation plumbing for capped VGM manuscript defaults.
- [x] Update verifier plumbing and unit tests for capped VGM artifact names/values.
- [x] Regenerate manuscript-facing artifacts and PDFs.
- [x] Run focused tests and grep-style acceptance checks.

## Review

- Promoted the manuscript gas closure to the C2 dry-end capped VGM law with
  `gas_mobility=capped-raw-vgm`, `raw_vgm_b=-0.18`, and
  `raw_vgm_cap_s_c=0.15`; rational paths/artifacts remain as baseline
  comparison material.
- Updated `manuscript_tipm.tex`, `supplementary_information.tex`, and
  `relative_mobility_theory_note.tex` to use capped VGM claims, capped fit
  values, capped convergence figures, and the stricter-reviewer-audit caveat.
- Updated the manuscript artifact workflow, Makefile label, verifier contract,
  capped pressure-sweep pass-through, plot filename plumbing, and focused tests.
- Regenerated capped convergence CSVs/figures, sigma-min summaries, model
  selection evidence copies, capped parameter-identification CSV/JSON/results,
  parameter-identification figures, `manuscript_tipm.pdf`, and
  `supplementary_information.pdf`; also rebuilt
  `relative_mobility_theory_note.pdf` after the theory-note framing edits.
- Verification passed:
  `PYTHONPATH=src python3 scripts/verify_manuscript_artifacts.py --sigma-label manuscript-kirchhoff-capped-vgm-bm0p18-sc0p15-phi010`
  reported 48 non-failing checks and 0 failures.
- Focused tests passed:
  `PYTHONPATH=papers/flow-cell-1d/src pytest -q ...` reported
  58 passed and 2 skipped.
- Grep acceptance checks found no old rational manuscript artifact filenames or
  rational-as-selected claims in the manuscript-facing TeX/plumbing; remaining
  rational references are baseline/comparison/history.
