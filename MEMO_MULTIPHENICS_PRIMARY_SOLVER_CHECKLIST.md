# MEMO_MULTIPHENICS_PRIMARY_SOLVER_CHECKLIST.md

## Summary

Track the staged migration from the hand-built memo reference backend to the DOLFINx/multiphenics-backed implementation without changing the public `MemoFlowCell` API prematurely.

The current branch has already crossed the local promotion threshold for manufactured direct solves, backend-only live solve parity, and small-case public live parity on supported direct backends, and the default implementation backend now resolves to `multiphenicsx` on this branch. The remaining promotion work is narrower: capture the `float64` runtime in a clean rebuild plus CI, keep the targeted spike workflow green on the active PR, and document the rollout honestly so reduced nonlinear manufactured continuation and broader iterative work stay explicitly deferred instead of silently becoming part of the merge scope.

## Long-Term Replacement Goals

These notes are intentionally aspirational. They describe why the staged
multiphenics migration is worth continuing once the current robustness and
validation gates are closed; they are not claims that the staged backend is
already better than the hand-built reference path today.

- Express the generic memo residual, Jacobian, and outlet-trace couplings in
  UFL so the weak forms are easier to audit, modify, and differentiate
  consistently than the hand-assembled block path.
- Lean on DOLFINx/multiphenicsx primitives for restrictions, submeshes, and
  trace couplings instead of carrying as much bespoke numbering and scatter
  logic in the long-term live implementation.
- Promote a native sparse finite-element operator path to the primary live-solve
  route, with PETSc AIJ assembly as the target steady-state and dense copies
  retained only as development or validation fallbacks.
- Structure the replacement path so the live operator can eventually plug into
  `fenicsx-pctools`, letting us expose PETSc `fieldsplit` and related Schur
  complement preconditioners from native DOLFINx/multiphenicsx assembled
  operators instead of hand-managing all iterative-solver plumbing ourselves.
- Keep an independent memo assembly implementation available for parity checks
  against the hand-built reference backend so future changes can be validated by
  cross-comparison instead of by self-consistency alone.
- Use the multiphenics-backed path as the long-term substrate for
  maintainability and eventual scalability work after sparse-first cleanup and
  runtime validation are green, with any nonlinear manufactured continuation
  work treated as a separate future solver-research slice.

## Current Status Snapshot

- [x] Add an internal implementation selector via `FLOWCELL_MEMO_IMPLEMENTATION_BACKEND`.
- [x] Keep the hand-built backend as the active reference implementation.
- [x] Add `implementation_backend` diagnostics so implementation and linear solver choice are distinct.
- [x] Route frozen manufactured solves through the staged multiphenics backend.
- [x] Support staged manufactured direct solves for `dense` and `sparse`.
- [x] Keep staged manufactured `iterative` solves explicitly unsupported.
- [x] Replace the blanket live multiphenics guard with a direct-only staged gate that still rejects unsupported iterative runs.
- [x] Extend frozen manufactured parity coverage to `d=0` and `d=1`.
- [x] Keep the outlet trace assembly and operator parity regressions under test.
- [x] Confirm the active devcontainer/image runs with `PETSc.ScalarType == np.float64`.
- [x] Implement the generic memo residual/Jacobian/saddle assembly for live solves on the multiphenics backend.
  Updated on `2026-03-28`: staged `d=0` and `d=1` operator paths now dispatch through `assemble_saddle_system()` and match the reference backend for exact/full-Newton and memo-fallback (`theta`, `mu`, `nu`) assembly on admissible states; the staged sparse path assembles a native PETSc AIJ operator and the supported direct live path no longer provisions a silent dense retry by default.
- [x] Add backend-only end-to-end live solve parity coverage on small cases while keeping public `MemoFlowCell.solve()` guarded.
  Added on `2026-03-28`: internal live solves now reuse the existing nonlinear loop via `_solve_current_implementation()`, and staged sparse `d=0`/`d=1` runs are compared against the dense reference backend for final state, outlet observables, final residual, and iteration/adaptive-history shape without exposing the path through the public wrapper.
- [x] Widen backend-only live solve parity beyond the default initial state before relaxing the public guard.
  Added on `2026-03-28`: staged sparse/reference live solves now also match from perturbed admissible initial states for `d=0` and `d=1`, and refinement-transfer parity is covered on both `d=0` and `d=1`.
- [x] Defer nonlinear manufactured continuation from the primary-solver critical path.
  Decided on `2026-03-28`: the staged live multiphenics UFL path now honors the reduced nonlinear manufactured constitutive family and injected q-source vector, with `d=0`/`d=1` saddle parity covered against the reference backend even when rebuilding from a cached default-form context, but end-to-end continuation remains unstable even after harness hardening and anchored-residual trials; the public nonlinear manufactured dispatcher stays disabled and this benchmark is no longer a blocker for primary-solver promotion.
- [x] Run public `MemoFlowCell` solves on the multiphenics backend and compare against the reference backend.
  Added on `2026-03-28`: small-case public `d=0`/`d=1` solves now run through the staged multiphenics implementation on supported direct backends and match the reference wrapper for final state, outlet observables, final residual, iteration-history shape, and adaptive-history shape while keeping live `iterative` explicitly unsupported.
- [x] Flip the default implementation backend from `reference` to `multiphenicsx`.

## Environment Gate

- [ ] Rebuild the devcontainer or Docker image from scratch after the latest branch changes and rerun the probe from that rebuilt environment.
- [x] Run:

```bash
python tools/check_float64_runtime.py --with-multiphenicsx
```

- [x] Confirm all of these report `float64`:
  - `PETSc.ScalarType`
  - `PETSc.RealType`
  - `dolfinx.default_scalar_type`
  - `dolfinx.default_real_type`
- Probe result captured on `2026-03-27` in the active container:
  - `PETSc.ScalarType float64`
  - `PETSc.RealType float64`
  - `dolfinx.default_scalar_type float64`
  - `dolfinx.default_real_type float64`
  - `multiphenicsx.create_matrix probe ok`
- Current status on `2026-03-28`: the active-container probe is green, but a clean-rebuild confirmation is still outstanding and remains a merge gate.
- [ ] If the probe still reports `float32`, stop backend promotion work and debug the image/runtime pathing first.

## Staged Backend Validation

- [x] Keep the low-level `multiphenicsx.fem.petsc.create_matrix(..., kind="mpi")` smoke test.
- [x] Keep frozen manufactured parity tests for coefficient vectors and field errors.
- [x] Keep refinement tests for the staged backend on `d=0` and `d=1`.
- [x] Keep a sparse direct manufactured smoke test on the staged backend.
- [x] Re-run after the float64 rebuild:

```bash
pytest tests/integration/test_memo_backend_multiphenicsx_experimental.py -q
pytest tests/integration/test_memo_backend_manufactured.py -k "multiphenics or manufactured_dispatches" -q
```

- [x] Tighten float32-aware manufactured tolerances back to strict float64 tolerances once the runtime is truly float64.

## Live Solver Promotion Work

- [x] Replace the manufactured-only assembly path with generic memo operator assembly for arbitrary `q`.
- [x] Support the exact/full-Newton Jacobian on the multiphenics backend.
- [x] Add staged live-saddle parity coverage for `d=0` exact/full-Newton assembly at arbitrary admissible `q`.
- [x] Extend staged live-saddle parity coverage to `d=1` for exact/full-Newton assembly at arbitrary admissible `q`.
- [x] Add staged dense `d=0` parity coverage for the memo fallback linearization with `theta`, `mu`, and `nu`.
- [x] Extend staged memo-fallback parity coverage to `d=1`.
- [x] Add internal staged end-to-end live solve parity coverage before relaxing the public guard.
- [x] Assemble the full saddle structure needed by the live solve loop:
  - `A(q)`
  - `B`
  - `B.T`
  - `ell`
  - wall-restricted RT blocks
  - outlet trace couplings
- [x] Start sparse PETSc AIJ assembly for staged live-operator parity checks on small cases.
- [x] Promote the staged sparse operator path into internal live linear-step coverage while keeping public `MemoFlowCell.solve()` guarded.
- [x] Add a backend-only nonlinear solve case that actually triggers memo fallback in the live loop, not just the linear-step parity helper.
  Added on `2026-03-28`: a deterministic staged `d=0` live solve now starts from a synthesized admissible state with a first-iteration strict line-search floor, forcing the nonlinear loop to accept the memo-fallback step before returning to full-Newton updates; dense reference and sparse multiphenics runs are compared for final state, observables, diagnostics, and fallback-first iteration history.
- [x] Use a native sparse PETSc operator as the primary multiphenics solve path.
  Added on `2026-03-28`: staged live multiphenics sparse/iterative assembly now keeps the native reduced PETSc AIJ operator through the linear solve and projects the solution back to reference ordering only after solve completion; dense assembly is retained for explicit dense runs and dense fallback.
- [x] Keep any dense PETSc copy path as a development fallback only, not the final primary mode.
  Updated on `2026-03-28`: the staged sparse multiphenics path no longer transforms back to a reference-ordered dense operator before direct solve, and the supported live sparse/direct path now disables silent dense fallback by default; explicit dense runs and opt-in development fallback remain available where tests or manufactured helpers request them.
- [x] Preserve native block or splittable operator structure through assembly and KSP setup instead of always transforming back to the reference ordering before solve.
  Added on `2026-03-28`: native reduced `q/w` general-IS split metadata is now carried with the staged multiphenics operator, so PETSc setup can address the noncontiguous native split without recreating a reference-order stride partition.
- [ ] Prototype a `fenicsx-pctools`-compatible q/w split for the staged multiphenics saddle operator so PETSc `fieldsplit` and Schur-complement preconditioners can be configured on the native operator layout.
  Started on `2026-03-28`: native reduced `q/w` split indices are now exposed on the staged operator and consumed by PETSc fieldsplit setup, but no `fenicsx-pctools` integration layer is wired yet.
- [x] Add small-case iterative GMRES plus `fieldsplit` validation on the staged multiphenics backend once the native split-operator path exists.
  Updated on `2026-03-28`: staged `d=0` live linear solves continue to stay on the native multiphenics reduced operator with iterative GMRES + `fieldsplit` for both exact/full-Newton and memo-fallback assembly, and `d=1` now has matching regression coverage that preserves the native fieldsplit attempt diagnostics while completing through a native iterative GMRES retry with a shifted LU preconditioner matrix instead of dense fallback; solution projection is checked against the dense reference backend in all covered small cases.
- [ ] Keep `iterative` on the reference backend until its own manufactured and integration coverage is green.

## Public Solver Acceptance

- [x] Keep `MemoFlowCell.validation_backend` pointing at the hand-built reference backend.
- [x] Keep the public constructor unchanged during staged rollout.
- [x] Make a staged multiphenics live solve fail loudly instead of silently downgrading.
- [x] Keep backend-only live solve parity coverage ahead of any public guard relaxation.
- [x] Add and pass public-solver parity checks with the multiphenics implementation on small cases:
  - final state
  - outlet observables
  - final residual
  - iteration-history shape
  - diagnostics keys
- [x] Re-run:

```bash
pytest tests/unit/test_memo_flow_cell.py -q
pytest tests/integration/test_memo_flow_cell_integration.py -q
```

- [x] Add explicit dual-backend integration runs while staged rollout is active.

## Review And PR Checklist

- [x] Commit the current staged migration work.
- [x] Post the current local promotion-gate status on the existing PR.
- [ ] Rebuild the container and record the float64 probe result in the branch notes or PR description.
- [ ] Update the existing PR description with the current promotion-gate status.
- [ ] Describe the PR as staged migration groundwork plus the default-backend flip, not as completed iterative or nonlinear-manufactured rollout.
- [ ] Include in the PR summary:
  - internal implementation selector
  - implementation diagnostics
  - manufactured-path dispatch to multiphenics
  - public direct-only live enablement plus iterative rejection
  - manufactured parity and sparse direct validation
  - current float64 runtime status
- [ ] Request review specifically on:
  - runtime selection design
  - diagnostics shape
  - manufactured validation coverage
  - whether the staged guard behavior is the right rollout choice

## Post-Flip Promotion Gates

- [ ] True float64 runtime is confirmed locally and in CI.
- [ ] The targeted PR spike workflow is green on the branch after the default flip.
- [x] Frozen manufactured parity is green for `d=0` and `d=1`.
- [x] Reduced nonlinear manufactured continuation is explicitly deferred and remains guarded rather than half-enabled during rollout.
- [x] Public `MemoFlowCell` integration is green on the multiphenics backend.
- [x] At least one sparse direct path is green on the multiphenics backend.
- [x] The reference backend remains available internally for cross-validation and iterative fallback work.
- [x] Change the default implementation backend to `multiphenicsx`, with the PR spike workflow remaining the CI truth source for final promotion confirmation.

## Suggested Immediate Next Steps

- [ ] Rebuild the devcontainer or CI image from scratch and rerun `python tools/check_float64_runtime.py --with-multiphenicsx` from that rebuilt environment.
- [ ] Run `.github/workflows/memo-multiphenics-spike.yml` on the current PR branch and treat that workflow as the promotion truth source for the default flip.
- [ ] Refresh the PR description so it clearly says the branch now defaults to `multiphenicsx`, the supported live sparse/direct path disables silent dense fallback by default, and iterative plus reduced nonlinear manufactured rollout remain deferred behind guards.
- [ ] If the rebuilt probe regresses to `float32` or the spike workflow fails, stop scope expansion and fix that regression before merge.

## Next Technical Follow-Ups After Promotion Evidence

- [ ] Keep `iterative` on the reference backend until its own manufactured and integration coverage is green, then decide separately whether staged multiphenics iterative rollout is worth reopening.
- [ ] Prototype the `fenicsx-pctools` q/w split on the native reduced multiphenics saddle operator without reopening the direct-solve promotion scope.
- [ ] Revisit reduced nonlinear manufactured continuation only as a separate solver-research slice after the direct multiphenics default is stable and archived with clean runtime evidence.
