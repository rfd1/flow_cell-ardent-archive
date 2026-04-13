- [x] Inspect the legacy 1D convergence driver and `FlowCell` warm-start path for the `k=3` failure window.
- [x] Reproduce the `k=3` failure with focused runs that separate cold starts from warm starts.
- [x] Identify the root cause and implement the smallest robust fix.
- [x] Add or update regression coverage for the failing path.
- [x] Run focused verification and record the outcome here.

## Review

- Focused reproduction showed the failure is not caused by the coarse-to-fine warm-start ladder. `k=3`, `refinement=4` fails on a cold solve as well as a warm-started solve, both with PETSc error code `76` during `MatFactorNumeric_MUMPS()`.
- A tiny Jacobian-only mass shift (`jacobian_mass_shift=1e-12`) is enough to regularize the legacy direct solve at the failing level. On `k=3`, `refinement=3`, the shifted and unshifted solutions stayed extremely close: outlet observable deltas were about `1.4e-12` for `ug_out`, `7.3e-10` for `ul_out`, and `1.5e-12` to `1.5e-11` in the refined velocity norms.
- Implementation: `scripts/run_flow_cell_1d_convergence.py` now preserves the zero-shift path by default, but if PETSc reports a numeric LU factorization failure, the driver rebuilds that level and retries with `jacobian_mass_shift=1e-12`.
- Regression coverage: `tests/unit/test_flow_cell_1d_convergence_script.py` now checks that `_solve_level(...)` retries numeric factorization failures with the tiny mass shift while preserving the incoming warm-start state.
- Verification:
- `pytest -q tests/unit/test_flow_cell_1d_convergence_script.py`
- `. /dolfinx-env/bin/activate && python -u scripts/run_flow_cell_1d_convergence.py --ks 3 --N 8 --refinement-min 3 --refinement-max 4`
- `python -u scripts/plot_flowcell_1d.py --ks 3 --N 8 --refinement-min 3 --refinement-max 4 --allow-incomplete`
