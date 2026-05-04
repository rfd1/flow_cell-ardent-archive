# Task: Update TIPM mathematical symbols

## Plan

- [x] Inspect current manuscript and SI notation conflicts.
- [x] Update `manuscript_tipm.tex` notation for mesh grading, VGM capillary scale, finite-element space, dyadic set, and scalar/tensor permeability wording.
- [x] Update `supplementary_information.tex` notation for refinement index, continuous finite-element space, and dyadic set.
- [x] Run targeted stale-symbol and protective scans.
- [x] Build the main manuscript and supplementary PDFs.
- [x] Run artifact freshness verification.
- [x] Record review results.

## Review

- Updated `manuscript_tipm.tex` so the mesh grading ratio is `\gamma`, the
  VGM capillary scale is `p_e`, the continuous finite-element space is
  `S_h^d`, the dyadic proof set is `\mathcal{D}`, and the scalar
  one-dimensional permeability is introduced as `K\coloneqq K_{yy}`.
- Updated `supplementary_information.tex` so refinement levels use `j`, the
  continuous finite-element space uses `S_h^d`, and the dyadic density lemma
  uses `\mathcal{D}`.
- Updated the artifact verifier's Table 1 label map to accept
  `$p_e/p_\mathrm{F}$` for the existing capillary-scale parameter check.
- Targeted stale-symbol scans found no remaining intended stale uses of
  `\mathcal{H}_d`, dyadic `\mathcal{Q}`, mesh/capillary `$r/p_\mathrm{F}$`,
  `X_r`, or the old refinement-count table header.
- Protective scans confirmed intended uses of `Q_h`, `\mathcal{Q}_\pi`,
  `\widehat{Q}`, flow-rate `Q_\alpha`, `\mat{K}`, and
  `K\coloneqq K_{yy}` remain.
- Built both PDFs with:
  `make -C papers/flow-cell-1d latex-force DOC=manuscript_tipm.tex`
  and
  `make -C papers/flow-cell-1d latex-force DOC=supplementary_information.tex`.
  The builds succeeded; remaining LaTeX messages were ordinary float and
  underfull-box warnings.
- Ran `make -C papers/flow-cell-1d verify-artifacts`; it passed with
  48 non-failing checks and 0 failing checks.
- Confirmed both rebuilt PDFs are nonempty with `test -s`; final sizes are
  788K for `manuscript_tipm.pdf` and 1.3M for
  `supplementary_information.pdf`.
