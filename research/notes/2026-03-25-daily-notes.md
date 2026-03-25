# Daily Notes - 2026-03-25

## Summary

Today we continued the shift from the older "full nonlinear refinement plots are the main validation story" framing toward a cleaner split:

- manufactured 2D validation for the discretization;
- full-Newton-first diagnostics for the active solver path;
- local Newton/admissibility theory for the nonlinear story;
- the mesh-uniform frozen-subproblem theorem as supporting theory rather than the headline explanation of the checked-in runs.

The code, scripts, diagnostics, mesh utilities, and manuscript notes all moved in that direction.

## Timeline

### 1. Faster memo convergence and transfer path

We accelerated the memo backend and the convergence workflow by:

- defaulting to native kernels and sparse linear solves where available;
- assembling sparse saddle systems directly into PETSc objects;
- batching discrete-constant solves;
- separating exact transfer used for validation from the public transfer wrapper;
- caching coarse-to-fine transfer plans and improving point-location/boundary fallback behavior.

Why we did this:

- the convergence studies were getting too slow to use comfortably during development;
- transfer needed to be robust enough that we could trust small-mesh cross-checks and refinement diagnostics.

### 2. Solver controls aligned with the actual memo workflow

We aligned the active solver path, docs, and manuscript-facing scripts around the memo iteration controls `theta`, `mu`, and `nu`, and kept `MemoFlowCell` as the primary public surface.

Why we did this:

- Phase 2 solver migration is effectively complete;
- the project needs one clear public solver story for the paper and for future work;
- the adaptive controls should be presented as algorithmic controls, not as hidden constitutive data.

### 3. Convergence-rate debugging

We spent part of the day testing and fixing suspicious convergence behavior, especially on velocity-dominated quantities. This added or strengthened:

- diagnostics sidecars for unstructured convergence runs;
- field-error sidecars;
- iteration-history output showing which linearization path was actually used;
- focused debug tooling for coarse-to-fine velocity transfer.

Why we did this:

- some of the rates were hard to interpret from a single CSV;
- we needed to separate transfer effects, primary-field error, and `w=(U_G,U_L)` reconstruction effects.

### 4. Manufactured benchmark for the frozen memo discretization

We added an internal manufactured-solution benchmark for the frozen memo linearization, plus regression coverage and paper-facing script support.

Why we did this:

- the frozen manufactured benchmark is a much cleaner way to validate the discretization than relying on nonlinear mesh-refinement plots;
- it gives us a defensible convergence story for the paper that does not overclaim full nonlinear asymptotics.

### 5. Full-Newton-first solver alignment

We changed the active narrative from "memo with exact-Jacobian fallback" to "full Newton first, with memo/fallback logic treated as secondary safeguards." The paper text, checklist, and convergence diagnostics were updated to match.

Why we did this:

- the checked runs were already behaving like full Newton in practice;
- the repo should describe what the solver actually does, not a stale fallback-centered story.

### 6. Validation/theory reframe in the checklist

We rewrote the draft checklist so the outstanding work is organized around:

- manufactured validation as the main numerical track;
- local Newton/Kantorovich and admissible backtracking as the main solver-theory track;
- parameter identification and experiment comparison as a later downstream phase.

Why we did this:

- this better matches both the current codebase and the strongest submission narrative.

### 7. Mesh visualization and devcontainer support

We added a PyVista-based memo mesh viewer and configured the devcontainer for VcXsrv/X11 support on Windows.

Why we did this:

- it is much easier to diagnose boundary/interface/triangle-layout issues when the mesh can be inspected directly;
- this is especially useful while iterating on the unstructured memo mesh and the manufactured studies.

### 8. Manufactured plotting and script workflow

We added manuscript-facing scripts to run manufactured convergence studies and plot the resulting errors and diagnostics.

Why we did this:

- the validation story needs a repeatable script path all the way from solve to figure, not just backend helpers.

### 9. Shared 1D vertex alignment for the 2D memo mesh

We aligned the 2D memo mesh with shared 1D vertex builders so each x-column now uses the same y-discretization, and we updated RT transfer to project globally instead of overwriting shared dofs cell by cell.

Why we did this:

- the previous count-based construction made it harder to reason about refinement and transfer;
- on the aligned mesh, global RT transfer is the safer way to preserve admissibility and avoid cellwise overwrite artifacts.

## What We Learned

### Active unstructured solver path

The checked unstructured study behaved like a full-Newton solve rather than a fallback-driven workflow. The diagnostics in `artifacts/simulations/output-flowcell-phi=0.10-k=1-unstructured-diagnostics.csv` show:

- `final_linearization=full_newton`;
- no fallback to full Newton or memo;
- accepted steps with `alpha=1.0`;
- roughly 8 to 11 iterations on the current refinement ladder.

Interpretation:

- the real solver story is "full Newton first";
- the paper and docs should stop presenting full Newton as exceptional on these runs.

### Frozen manufactured benchmark

The sparse frozen manufactured outputs in:

- `artifacts/simulations/output-memo-manufactured-frozen-phi=0.10-k=1-linear=sparse-allow-dense-fallback.csv`
- `artifacts/simulations/output-memo-manufactured-frozen-phi=0.10-k=1-linear=sparse-allow-dense-fallback-rates.csv`

showed decreasing errors under refinement for all tracked fields. On the current three-level ladder, fitted slopes were approximately:

- `P`: 1.57
- `S`: 0.87
- `V_G`: 1.77
- `V_S`: 0.94
- `T`: 1.02
- `U_G`: 1.61
- `U_L`: 0.99

Interpretation:

- this is already a better primary validation artifact than the older nonlinear refinement story;
- the saturation-side behavior is weaker than the pressure/gas-flux side, so we still need to be precise about which fields and refinement windows we emphasize.

## In-Flight Work At End Of Day

The working tree at the end of the day was focused on extending the manufactured and convergence tooling further.

### Reduced nonlinear manufactured benchmark

The current in-flight edits in `src/flowcell/memo_backend/manufactured.py`, `src/flowcell/memo_backend/constitutive.py`, and `src/flowcell/memo_backend/assembly.py` add support for:

- constitutive overrides for a smooth theorem-compatible manufactured problem;
- explicit forcing through a `memo_q_source_vector`;
- exact-field projection for initialization;
- admissibility-aware blending of initial states;
- source continuation when a direct full-strength nonlinear solve is too aggressive;
- convergence-study entry points for the nonlinear manufactured benchmark.

Why this matters:

- it tests the exact residual/Jacobian/backtracking path directly;
- it does so under smooth admissible data, without claiming that the production constitutive laws themselves admit a clean exact manufactured solution.

### Unstructured convergence error definition

The in-flight edits in `scripts/run_flow_cell_unstructured_convergence.py` replace transfer-based block-mass error measurement with direct physical quadrature on the fine mesh for all fields, including `U_G` and `U_L`.

Why this matters:

- it makes the convergence error definition closer to the legacy 1D physical comparison;
- it reduces the risk that suspicious rates are artifacts of the transfer operator rather than the discrete fields themselves.

### Supporting tests and debug utilities

The tests and debug helpers were updated to match the new physical-quadrature error definition and the manufactured nonlinear path.

## Takeaway

Today’s work substantially clarified the project story:

- the solver story is full Newton first;
- the clean validation story is manufactured 2D convergence;
- the theory story should focus on admissible Newton/backtracking and a local convergence result;
- mesh and transfer behavior are now being tightened so the diagnostics support that story cleanly.
