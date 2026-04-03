# Gate 2 Artifact Manifest

Status: closed on 2026-04-03

This note records the manuscript-facing Performance Gate contract for:

- `scripts/run_memo_manufactured_convergence.py`
- `scripts/run_flow_cell_unstructured_convergence.py`

Gate 2 extends the Gate 1 policy-traceability contract. The goal is that
backend choice, preconditioner or factor-solver choice, runtime cost, and
memory cost are recorded in the same per-run artifacts that carry the solver
policy data.

## Script Surface

Both manuscript-facing workflows expose the live runtime surface at the CLI:

- `--implementation-backend`
- `--linear-backend`
- `--iterative-pc-preset`
- `--iterative-q-pc-type`
- `--iterative-w-pc-type`
- `--factor-solver-type`

The manufactured workflow also exposes:

- `--no-dense-fallback`

## Supported Paths

### Manufactured workflow

- `reference` backend:
  - `dense`
  - `sparse`
  - `iterative`
- `multiphenicsx` backend:
  - `dense`
  - `sparse`
  - staged manufactured `iterative` remains unsupported

Sparse direct on the manufactured reference path may fall back to dense only
when dense fallback is allowed by the workflow inputs. The artifact rows record
both the requested backend and the actually used backend or retry path.

### Physical-study workflow

- checked live manuscript path: sparse-direct through `MemoFlowCell`
- supported live iterative path: GMRES + fieldsplit-Schur route with explicit
  preconditioner controls and integration coverage

On the reference backend the sparse live path may still retry through dense
fallback when the runtime allows it. On the staged `multiphenicsx` live path,
silent dense fallback is disabled so sparse/direct failures stay visible in the
diagnostics instead of downgrading silently.

## Diagnostics Contract

The per-level diagnostics CSV written by each workflow now carries, alongside
policy and requested/applied control fields:

- `implementation_backend_requested`
- `linear_backend_requested`
- `iterative_preconditioner_preset`
- `iterative_fieldsplit_0_pc_type_requested`
- `iterative_fieldsplit_1_pc_type_requested`
- `pc_factor_mat_solver_type_requested`
- `linear_backend_used` or `final_linear_backend_used`
- factor solver or fieldsplit profile diagnostics already reported by the solve
- Krylov reason and iteration count when applicable
- retry and fallback diagnostics when applicable
- `wall_clock_seconds`
- `resident_memory_mb`
- `resident_memory_delta_mb`
- `memory_peak_proxy_mb`

The timing and memory fields are recorded in the same diagnostics sidecars as
the regularization-policy metadata rather than in a separate benchmark note.

## Verification

Gate 2 close-out evidence is provided by:

- `tests/integration/test_memo_backend_acceleration.py::test_manufactured_script_smoke_writes_policy_traceable_sidecars`
- `tests/integration/test_memo_backend_acceleration.py::test_manufactured_script_smoke_records_runtime_and_memory_diagnostics`
- `tests/integration/test_memo_backend_acceleration.py::test_unstructured_script_smoke_writes_policy_traceable_sidecars`
- `tests/integration/test_benchmark_linear_backends.py::test_benchmark_linear_backends_d0`
- `tests/integration/test_memo_flow_cell_integration.py::test_public_solver_supports_live_iterative_backend_and_reports_preconditioner_diagnostics[0-gmres_fieldsplit_schur-False]`

These checks confirm that:

- the manuscript-facing scripts accept explicit backend and preconditioner
  inputs;
- diagnostics rows record runtime and memory next to policy metadata;
- a reproducible dense manufactured smoke benchmark records time and memory;
- the reduced manufactured benchmark ladder remains green on the current
  hardware; and
- the live iterative public-solver path reports its preconditioner diagnostics.
