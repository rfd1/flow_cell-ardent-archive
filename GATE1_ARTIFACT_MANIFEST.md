# Gate 1 Artifact Manifest

Status: closed on 2026-04-03

This note records the stable Gate 1 artifact-naming contract for the
manuscript-facing convergence workflows:

- `scripts/run_memo_manufactured_convergence.py`
- `scripts/run_flow_cell_unstructured_convergence.py`

The Gate 1 requirement is that each compared solver policy can be traced from
script inputs to non-overwriting output filenames, and that every `(k, policy)`
run writes the policy-traceable sidecars needed to populate the shared
scorecard. Gate 3 later extends the artifact set with a dedicated
`-scorecard.csv` sidecar while retaining the Gate-1 naming contract. The
Track-A Gate 3b follow-up further adds a manufactured-study
`-stability-certificate.csv` sidecar without changing the base filename
pattern.

## Solver policy naming

Gate 1 locks two policy labels at the script surface:

- `auto`
- `exact-newton-nu-only`

Gate 3 expands the accepted policy set to the named fixed-parameter policies in
`REGULARIZATION_EXPERIMENT_PLAN.md`, while retaining
`exact-newton-nu-only` as a legacy alias for the original Gate-1 fixed-`nu`
family.

The exact-Newton policy is serialized with its resolved fixed `nu` value so
comparison runs remain distinct:

- `auto` -> `-policy=auto`
- `exact-newton-nu-only` -> `-policy=exact-newton-nu-only-nu=<resolved_nu>`

Current formatting uses scientific notation with zero decimal places, for
example `-policy=exact-newton-nu-only-nu=1e-03`.

## Manufactured workflow

Base output filenames are written under `artifacts/simulations/` with the
pattern implemented in `scripts/run_memo_manufactured_convergence.py`:

```text
output-memo-manufactured-<kind>-phi=<varphi>-k=<k><policy_suffix>-linear=<linear_backend>-<fallback_tag><runtime_suffix>
```

Per run, the following CSV artifacts are required:

- `<base>.csv`
- `<base>-diagnostics.csv`
- `<base>-iteration-history.csv`
- `<base>-field-errors.csv`
- `<base>-scorecard.csv`
- `<base>-stability-certificate.csv`

The mesh-output directory also carries the policy suffix:

```text
artifacts/meshes/memo-manufactured/<kind>/phi=<varphi>-k=<k>-<policy_suffix>/
```

## Unstructured physical-study workflow

Base output filenames are written under `artifacts/simulations/` with the
pattern implemented in `scripts/run_flow_cell_unstructured_convergence.py`:

```text
output-flowcell-phi=<varphi>-k=<k>-unstructured<policy_suffix><runtime_suffix>
```

Per run, the following CSV artifacts are required:

- `<base>.csv`
- `<base>-diagnostics.csv`
- `<base>-iteration-history.csv`
- `<base>-field-errors.csv`
- `<base>-scorecard.csv`

## Required traceability fields

The Gate 1 smoke contract requires the diagnostics, iteration-history, and
field-error sidecars to expose at least the policy and requested-versus-applied
control columns needed to trace a run back to its inputs:

- `policy_name`
- `solver_policy_requested`
- `theta_requested`
- `theta_applied`
- `nu_requested`
- `nu_applied`

## Verification

Gate 1 smoke coverage is provided by:

- `tests/integration/test_memo_backend_acceleration.py::test_manufactured_script_smoke_writes_policy_traceable_sidecars`
- `tests/integration/test_memo_backend_acceleration.py::test_unstructured_script_smoke_writes_policy_traceable_sidecars`

These tests confirm that:

- `auto` and `exact-newton-nu-only` write distinct base filenames;
- each run writes diagnostics, iteration-history, and field-error CSV sidecars;
- the sidecars contain policy-traceability columns.

Gate 3 scorecard smoke coverage is provided by:

- `tests/integration/test_memo_backend_acceleration.py::test_manufactured_script_smoke_writes_gate3_scorecard`
- `tests/integration/test_memo_backend_acceleration.py::test_unstructured_script_smoke_writes_gate3_scorecard`
