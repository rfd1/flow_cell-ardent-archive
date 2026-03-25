Memo Solver Guide
=================

The active solver lives in :mod:`flowcell.memo_flow_cell`. The goal of that
module is to make the code read like the memo:

1. create scaled parameters,
2. choose memo iteration controls,
3. assemble once,
4. build or transfer an initial state,
5. solve,
6. inspect outlet observables and diagnostics.

The older solver modules are still in the repository as legacy references, but
they are no longer the recommended place to start.

Object Map
----------

The main public objects are:

``MemoParameters``
   Converts physical inputs to the scaled coefficients used by the memo.

``MemoIterationControls``
   Collects the nonlinear-iteration settings: ``theta``, ``mu``, ``nu``,
   line-search constants, and stopping tolerances.

``MemoState``
   Stores the discrete unknowns in memo order:
   ``(P, S, V_G, V_S, T, U_G, U_L)``.

``MemoFlowCell``
   Owns the mesh, the assembled operators, the nonlinear solve, and the helper
   methods used by scripts.

``MemoDiagnostics``
   Summarizes one solve: residual history, accepted step sizes, line-search
   rejections, admissibility margins, outlet data, and whether the fallback
   linearization was used.

Code Layout
-----------

The active solver is intentionally split into a thin wrapper plus a small
backend package.

``flowcell.memo_flow_cell``
   Small public API for the paper workflow.

``flowcell.flow_cell_2d_petsc``
   Thin reference-backend facade with the plain-language validation methods we
   actually use in tests and research scripts.

``flowcell.memo_backend.spaces``
   Mesh layouts, RT numbering, precomputed geometry, and constant operators.

``flowcell.memo_backend.constitutive``
   The memo constitutive functions and parameter-estimate calculations.

``flowcell.memo_backend.assembly``
   Nonlinear residual and frozen-linearization assembly.

``flowcell.memo_backend.solve``
   Admissibility checks, transfer, outlet diagnostics, and the outer iteration.

What The Unknowns Mean
----------------------

``P``
   Gas pressure in the scaled formulation.

``S``
   Liquid saturation in the active domain.

``V_G``
   Gas flux variable in the RT space.

``V_S``
   Liquid auxiliary flux variable in the discontinuous vector space.

``T``
   Outlet trace saturation.

``U_G`` and ``U_L``
   Mixed-constraint variables that enforce the divergence and outlet conditions.

Outer Iteration
---------------

The active solver follows the memo iteration structure.

1. Start from an admissible state.
2. Freeze coefficients at the current iterate.
3. Choose ``theta``, ``mu``, and ``nu``.
4. Assemble the linearized saddle system.
5. Solve the linear system with PETSc KSP.
6. Apply admissibility-aware backtracking.
7. Accept the step, update the state, and record diagnostics.
8. Stop when the residual or step size satisfies the memo tolerances.

The default ``parameter_update="auto"`` path implements the theory-guided
adaptive rule documented in the paper appendix. In that rule, ``mu`` is an
optional outlet-``T`` safeguard that is usually zero and is activated only when
the default liquid trace margin becomes nonpositive.

Where ``theta``, ``mu``, and ``nu`` Enter
-----------------------------------------

``theta``
   Scales the nonlinear block ``a_N^n`` in the frozen linearization.

``nu``
   Adds the outlet-flux regularization term used in the memo well-posedness and
   safeguarded solver analysis.

``mu``
   Is the optional outlet-``T`` safeguard. It is carried by the controls even
   when set to zero.

Outlet Observables
------------------

The method :meth:`flowcell.memo_flow_cell.MemoFlowCell.outlet_observables`
returns:

``ug_out``
   Dimensionless gas outlet flow.

``ul_out``
   Dimensionless liquid outlet flow.

``s_out``
   Outlet trace saturation average.

``eg_mixed``, ``el_mixed``, ``eg_mixed_bot``
   Mass-balance and bottom-gas diagnostics used by the paper scripts.

Paper Workflow
--------------

The active paper-facing scripts are:

``scripts/run_flow_cell_unstructured_convergence.py``
   Runs the memo convergence study and writes CSVs using the theory-guided
   adaptive controls.

``scripts/plot_flowcell.py``
   Builds convergence and bottom-velocity figures from those CSVs.

``scripts/run_memo_manufactured_convergence.py``
   Runs the internal frozen or nonlinear manufactured benchmark and writes
   per-level error tables plus fitted-rate CSVs.

``scripts/plot_memo_manufactured.py``
   Builds manufactured-benchmark error and solver-diagnostic figures from those
   CSVs.

``research/experiments/compare_to_flow_cell/run.py``
   Runs the compare-to-measurement sweep with the same adaptive controls.

``research/experiments/compare_to_flow_cell/fit_two_phase_results.py``
   Fits the selected two-phase parameters against the measurement data with the
   same adaptive controls.

Internal Reference Solver
-------------------------

The low-level algebra and KSP implementation are kept in
``flowcell.flow_cell_2d_petsc``. That module is still useful for tiny-mesh
validation and exact memo cross-checks, but the intended public entry point is
``flowcell.memo_flow_cell``.

If a test or validation script needs direct backend access through the public
wrapper, use :attr:`flowcell.memo_flow_cell.MemoFlowCell.validation_backend`.
That hook is for in-repository validation only, not normal workflow code.
