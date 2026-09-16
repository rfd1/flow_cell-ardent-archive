# FlowCell: machine-checked proofs for the TIPM manuscript

This directory is a self-contained Lean 4 project (Mathlib `v4.34.0`, Lean `v4.34.0`)
that formalizes the mathematical results of `submission/manuscript_tipm.tex` and
`latex/supplementary_information.tex`. Nothing here is imported by the Python package;
the Lean development is checked by `.github/workflows/lean.yml`.

## Building

```bash
cd lean
lake exe cache get   # Mathlib oleans (several GB, once)
lake build           # builds FlowCell
lake env lean FlowCell/Audit.lean   # prints the axioms every theorem depends on
```

Toolchain: install `elan`, which reads `lean-toolchain`.

## Ground truth

The repository's truth-source order (code, artifacts, notes, prose) applies. Definitions
mirror the implementation: the cap polynomial and its coefficients follow
`src/flowcell_1d/constitutive_variants.py`, the wet-end continuations follow
`src/flowcell_1d/van_genuchten_m.py`, and every theorem statement cites the manuscript or
SI label it renders.

## Traceability

| Paper label (file) | Statement | Lean declaration | Status |
|---|---|---|---|
| smoke | Mathlib available | `flowcell_smoke` | done |

Statuses: planned, in progress, done, hypothesis (a fact the paper checks numerically and
the Lean statement takes as a named hypothesis).

## Formalization notes and findings

To be filled in as modules land: design choices (abstract mixed spaces, explicit
derivative fields, slice derivatives), and statements where the formal version differs
from the paper's wording.
