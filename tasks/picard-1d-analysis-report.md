# Picard 1D Replacement Analysis Report

Date: 2026-05-01

## Executive Summary

The Picard/frozen-coefficient approach should not replace Newton in the current
1D manuscript workflow.

Two distinct Picard families were tested:

- Damped/globalized Picard: frozen-coefficient updates with residual-decrease
  backtracking.
- Pure Picard: full fixed-point updates with no residual line search.

Both failed. Damped Picard could only accept a tiny first step and then failed
to find another residual-decreasing step. Pure Picard failed more decisively:
full Picard updates diverged to non-finite residuals, even from a coarse-grid
Newton warm start.

The manuscript should therefore keep Newton as the implemented nonlinear method.
The new theorem is still valuable, but it should be described as well-posedness
of frozen linear subproblems, not as evidence of nonlinear Picard convergence.

## Implementation Added

The explicit PETSc 1D prototype now supports method-tagged nonlinear runs:

- `newton`
- `picard-state`
- `picard-defect`
- `picard-pure-state`
- `picard-pure-defect`

The Picard prototypes freeze the theorem-level coefficients at iterate `k`:

- gas mobility,
- water/liquid mobility,
- outlet coupling.

The exact nonlinear residual was left unchanged for diagnostics. Output artifacts
are method-tagged so Newton and Picard results do not overwrite each other.

Diagnostic artifacts now include:

- convergence CSVs,
- per-run solve diagnostics,
- per-iteration histories,
- targeted Picard sweep CSVs.

## Damped Picard Results

The first Picard implementation used residual-decrease backtracking. This is not
pure fixed-point Picard, but it is a reasonable globalized Picard diagnostic.

Baseline reference attempt:

- `N=8`
- `varphi=0.10`
- `k=1`
- reference refinement `6`
- current initial guess
- current gas mobility curvature `b=-0.1`

Results:

| Method | Outcome | Key Diagnostic |
| --- | --- | --- |
| `picard-state` | Failed | Accepted one tiny step, then line search failed |
| `picard-defect` | Failed | Same behavior as `picard-state` |

Both damped variants accepted only one tiny step:

- accepted step size: `alpha = 9.765625e-4`
- residual contraction: about `0.99756`
- final accepted residual: about `9.428e-1`

Neither came close to the target residual `1e-8`.

## Targeted Rescue Checks

Cheaper rescue experiments were run on:

- `N=8`
- `k=1`
- refinement `3`
- `varphi=0.10`

### Initial Guess Changes

| Initial Guess | Result |
| --- | --- |
| Current default | Failed |
| Saturation-clipped default | Failed |
| Coarse-grid Picard warm start | Failed before producing a usable seed |
| Coarse-grid Newton warm start | Improved initial residual, but Picard still failed |

Default and clipped residual behavior:

| Guess | Initial Residual | Final Accepted Residual | Failure |
| --- | ---: | ---: | --- |
| Default | `2.66344` | `2.66053` | second Picard step failed |
| Clipped | `2.29512` | `2.29241` | second Picard step failed |

The coarse-grid Newton seed was the best initial guess:

- initial residual after transfer: `2.6188e-2`
- Picard still failed without an accepted step
- this would not count as replacement evidence even if it had worked, because it
  depends on Newton.

### Gas Mobility Curvature Sweep

The gas mobility curvature values tested were:

- `b=-0.9`
- `b=-0.5`
- `b=-0.1`
- `b=0.0`

All showed the same qualitative failure. The final accepted residuals clustered
around the same values as the baseline, depending mainly on whether the default
or clipped initial guess was used.

Conclusion: the immediate Picard failure is not fixed by this simple gas mobility
curvature sweep.

## Pure Picard Results

After correcting the interpretation of the first tests, pure full-step Picard was
implemented and tested separately.

Pure Picard uses:

```text
x_{k+1} = G(x_k)
```

with:

- `alpha = 1.0`,
- no residual line search,
- no rejected backtracking trials.

### Tiny Smoke Test

Case:

- `N=2`
- `k=1`
- refinement `1`
- default initial guess

Results:

| Method | Initial Residual | Final Residual | Iterations | Failure |
| --- | ---: | ---: | ---: | --- |
| `picard-pure-state` | `10.87378` | `inf` | 17 | non-finite residual |
| `picard-pure-defect` | `10.87378` | `inf` | 17 | non-finite residual |

### Refinement 3 Baseline

Case:

- `N=8`
- `k=1`
- refinement `3`
- current mobility `b=-0.1`

Results:

| Method | Guess | Initial Residual | Final Residual | Iterations | Failure |
| --- | --- | ---: | ---: | ---: | --- |
| `picard-pure-state` | default | `2.66344` | `inf` | 14 | non-finite residual |
| `picard-pure-state` | clipped | `2.29512` | `inf` | 14 | non-finite residual |
| `picard-pure-defect` | default | `2.66344` | `inf` | 14 | non-finite residual |
| `picard-pure-defect` | clipped | `2.29512` | `inf` | 14 | non-finite residual |

The state variables exploded to roughly `1e34` to `1e35` before the residual
became non-finite.

### Coarse-Newton Seed

Case:

- `N=8`
- `k=1`
- target refinement `3`
- coarse seed refinement `1`
- seed method: Newton
- fine method: `picard-pure-defect`

Result:

| Initial Residual | Final Residual | Iterations | Failure |
| ---: | ---: | ---: | --- |
| `2.6188e-2` | `inf` | 12 | non-finite residual |

Even starting close to the solution, pure full-step Picard diverged.

## Newton Control

Newton completed the `k=1`, `N=8`, `varphi=0.10`, refinements `3..6` control.

Reference solve:

- refinement `6`
- final residual: `1.1055e-9`
- iteration count: 26

Level residuals:

| Refinement | Final Residual |
| ---: | ---: |
| 3 | `1.1270e-9` |
| 4 | `9.2073e-10` |
| 5 | `7.6172e-10` |
| 6 reference | `1.1055e-9` |

Reference outlet quantities:

| Quantity | Value |
| --- | ---: |
| `Ug_out` | `6.6592e-2` |
| `Ul_out` | `2.6101e1` |
| `s_out` | `0.95835` |
| `Eg_mixed` | `1.0263e-4` |
| `El_mixed` | `0` |
| `Eg_mixed_bot` | `6.8333e-6` |

The `k=2`, refinement `6` Newton control was not run under the same command
because the dense prototype estimated a `1.21 GB` matrix and stopped at the
`--max-dense-gb 1.0` safety cap. This is a dense-prototype resource limit, not a
Newton nonlinear failure.

## Interpretation

The pure Picard evidence is the most important result. It shows that the
full-step frozen-coefficient fixed-point map is not contractive for these tested
states. The iteration does not merely converge slowly; it diverges to non-finite
residuals.

The damped Picard evidence is also useful. It shows that backtracking can prevent
immediate blow-up, but only by taking extremely small steps, and it still fails
to reach a second accepted residual-decreasing update. This suggests the frozen
Picard direction is not a reliable nonlinear solve direction for the exact
residual.

Changing the initial guess helps residual size but not convergence. Changing the
tested gas mobility curvature values does not change the qualitative failure.

## Manuscript Recommendation

Do not make the nonlinear algorithm Picard-first.

Recommended posture:

- Keep Newton as the implemented nonlinear method.
- Present the frozen-coefficient theorem as a well-posedness result for linear
  subproblems.
- Use the theorem as theoretical structure and intuition, not as a demonstrated
  nonlinear convergence guarantee.
- Avoid claiming that the implemented method is Picard unless a different,
  demonstrably convergent nonlinear iteration is later found.

If a future Picard-like method is desired, it should be treated as a new
algorithmic project, not a simple replacement:

- possible under-relaxation studies,
- fixed damping schedules,
- continuation in boundary/outlet parameters,
- physics-informed state transformations,
- sparse assembly so larger staged sweeps are affordable.

## Verification

The instrumentation and solver changes were checked with:

```text
python -m py_compile src/flowcell/flow_cell_petsc.py \
  scripts/run_flow_cell_petsc_convergence.py \
  scripts/run_flow_cell_petsc_picard_sweep.py

pytest -q tests/integration/test_flow_cell_petsc.py -q
pytest -q tests/unit/test_flow_cell_1d_convergence_script.py -q
git diff --check
```

Results:

- compile clean,
- 9 PETSc integration tests passed,
- 4 convergence-script unit tests passed,
- `git diff --check` passed.

## Key Artifacts

- `artifacts/simulations/flowcell-petsc-solve-diagnostics-phi=0.10-k=1-ref=6-method=picard-state-reference.csv`
- `artifacts/simulations/flowcell-petsc-solve-diagnostics-phi=0.10-k=1-ref=6-method=picard-defect-reference.csv`
- `artifacts/simulations/flowcell-petsc-picard-sweep-stage3-ref3-baseline-capped-N=8-varphi=0.10-ref=3.csv`
- `artifacts/simulations/flowcell-petsc-picard-sweep-stage3-ref3-mobility-capped-N=8-varphi=0.10-ref=3.csv`
- `artifacts/simulations/flowcell-petsc-picard-sweep-stage3-ref3-coarse-capped-N=8-varphi=0.10-ref=3.csv`
- `artifacts/simulations/flowcell-petsc-picard-sweep-pure-smoke-N2-N=2-varphi=0.10-ref=1.csv`
- `artifacts/simulations/flowcell-petsc-picard-sweep-pure-ref3-baseline-N=8-varphi=0.10-ref=3.csv`
- `artifacts/simulations/flowcell-petsc-picard-sweep-pure-ref3-coarse-newton-N=8-varphi=0.10-ref=3.csv`
- `artifacts/simulations/output-flowcell-petsc-phi=0.10-k=1-unstructured-method=newton.csv`
