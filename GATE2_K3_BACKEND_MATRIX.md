# Gate 2 Follow-Up: Manufactured `k=3` Backend Matrix

Status date: 2026-04-03

This note records the Track B follow-up to dense Gate 3b failures on the
manufactured frozen benchmark:

```bash
python scripts/run_memo_manufactured_convergence.py --kind frozen --ks 3 \
  --solver-policy auto ...
```

The goal is to identify a reproducible backend or preconditioner path that can
carry the manuscript-window `k=3` run before spending more effort on policy
selection at that window.

## Current matrix

| Backend route | Command shape | Outcome | Evidence | Interpretation |
| --- | --- | --- | --- | --- |
| `multiphenicsx` dense direct | `--linear-backend dense` | `resource-limit failure` | dense Gate 3b scorecard and note under `artifacts/simulations/` | Algebraic system size at `k=3`, refinements `0:3`, exceeds practical one-rank dense memory budget. |
| `multiphenicsx` sparse direct | `--linear-backend sparse --no-dense-fallback` | factorization failure | PETSc or MUMPS numeric factorization error (`INFOG(1)=-9`) in about `3.4s` | Sparse direct on the staged manufactured path is not currently robust enough for this window. |
| `multiphenicsx` sparse direct with requested `superlu_dist` | `--linear-backend sparse --factor-solver-type superlu_dist --no-dense-fallback` | same factorization failure | runtime still reports MUMPS failure in about `5.9s` | The staged manufactured direct path does not currently honor the CLI factor-solver override for this manufactured route, so current sparse-direct testing space is narrower than the script surface suggests. |
| `reference` iterative GMRES plus fieldsplit, preset `default` | `--implementation-backend reference --linear-backend iterative --no-dense-fallback` | success | scorecard `output-memo-manufactured-frozen-phi=0.10-k=3-policy=auto-linear=iterative-no-dense-fallback-impl=reference-pc0=ilu-pc1=jacobi-scorecard.csv` | This is the current leading `k=3` path. The full manufactured window completed in about `1792.3s` (`29m55s`) with `memory_peak_proxy=9144.6 MiB`; all four levels converged with Krylov iteration counts `5, 6, 9, 13`. The solve used the shifted-LU retry path on every level. |
| `reference` iterative GMRES plus fieldsplit, preset `q-jacobi-w-ilu` | `--implementation-backend reference --linear-backend iterative --iterative-pc-preset q-jacobi-w-ilu --no-dense-fallback` | dominated exploratory run, stopped early | live run exceeded `46m` and about `8.7 GiB RSS` without finishing, already worse than the successful default preset | Worth revisiting only if there is a separate reason to prefer the block ordering; on current evidence it is not the first-choice preset. |

## Immediate conclusions

- The dense `k=3` failure is still a Gate 2 issue, not a `tau` issue.
- The staged `multiphenicsx` sparse manufactured route is not currently the
  obvious escape hatch for `k=3`.
- The supported reference-backend iterative route is the first backend path
  that actually carries the full manufactured `k=3` window on the current
  hardware.
- The default iterative preset is already a practical recommendation for Track
  B; the alternate preset did not show an early advantage.

## Recommended next experiments

1. use the successful default iterative route as the baseline `k=3` backend for
   Track B follow-up comparisons and backend notes;
2. if runtime or memory needs improvement, test the reference iterative route
   with an explicit factor-solver override for the shifted-LU retry path, using
   the available sparse factor backends;
3. only if that still proves too costly should the repo revisit alternate
   fieldsplit presets such as `q-jacobi-w-ilu`;
4. only after the iterative reference route is characterized should the repo
   decide whether to reopen the staged `multiphenicsx` iterative-manufactured
   work or the `fenicsx-pctools` split prototype.

## Practical recommendation

At the moment, the backend recommendation is:

- do not spend more dense `k=3` policy sweeps;
- treat staged `multiphenicsx` sparse direct as currently non-viable for this
  manufactured window;
- prioritize the supported reference-backend iterative route with the default
  preset as the active Gate 2 follow-up path;
- separately track the missing factor-solver plumbing on the staged
  `multiphenicsx` manufactured direct path.
