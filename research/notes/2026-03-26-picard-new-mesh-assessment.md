# Picard-On-New-Mesh Assessment - 2026-03-26

## Purpose

Assess the counterfactual:

> If the aligned memo mesh had been available earlier, would the older
> memo/Picard-style outer iteration have worked?

This branch keeps the newer mesh and transfer machinery, but restores the
older memo-first outer-iteration behavior with Gateaux/Newton fallback.

## Code Setup

- Keep the aligned shared-vertex mesh and RT transfer updates.
- Restore memo-first outer iteration in `src/flowcell/memo_backend/solve.py`.
- Use the older Gateaux fallback path only after the memo direction fails the
  admissible descent search.
- Record iteration histories using `memo` and `gateaux_fallback`.

## Validation

The targeted checks passed on this branch:

- `pytest tests/unit/test_memo_flow_cell.py -q`
- `pytest tests/integration/test_memo_flow_cell_integration.py -q`

## Assessment Runs

Completed run:

- `python scripts/run_flow_cell_unstructured_convergence.py --ks 1 --refinement-min 0 --refinement-max 1 --skip-plots`

Attempted extension:

- `python scripts/run_flow_cell_unstructured_convergence.py --ks 1 --refinement-min 0 --refinement-max 2 --skip-plots`

The refinement-2 extension was terminated after running for more than 10
minutes at full CPU and high memory usage without completing.

## Key Diagnostics

Mainline reference from the checked `full_newton` workflow:

| refinement | final linearization | fallback | iterations | adaptive iterations | final residual |
| --- | --- | --- | ---: | ---: | ---: |
| 0 | `full_newton` | `False` | 11 | 20 | `6.344e-04` |
| 1 | `full_newton` | `False` | 9 | 14 | `1.734e-04` |

Assessment branch with memo-first iteration on the aligned mesh:

| refinement | final linearization | fallback | iterations | adaptive iterations | final residual |
| --- | --- | --- | ---: | ---: | ---: |
| 0 | `gateaux_fallback` | `True` | 29 | 195 | `2.118e-07` |
| 1 | `gateaux_fallback` | `True` | 12 | 81 | `5.444e-04` |

Older local `theta-regression-*` artifacts also showed repeated fallback-heavy
behavior, with one run reaching `gateaux_fallback` by refinement 2.

## Interpretation

The better mesh appears to help, but it does not rescue the older Picard path
as a clean standalone method.

- The memo-first branch does converge through refinements 0 and 1.
- It does **not** converge on pure memo steps; both completed levels end on
  `gateaux_fallback`.
- The refinement-2 extension was expensive enough to treat as a practical
  stall for this assessment.

The current evidence therefore supports:

> The better mesh helped, but Picard still did not really work on its own.

## Local Outputs

The generated assessment CSVs are written under `artifacts/simulations/` when
the study is run on this branch. Those files are intentionally not versioned,
so this note captures the branch-level conclusion for later review.
