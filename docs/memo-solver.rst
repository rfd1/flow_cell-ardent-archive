Memo Solver Guide
=================

The active solver lives in :mod:`flowcell_2d.memo_flow_cell`. The goal of that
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
   rejections, admissibility margins, outlet data, and whether accepted
   iterations used the ``full_newton`` path, the ``memo_fallback`` path, or
   both. Deprecated ``fallback_to_*`` aliases are retained for compatibility.

Code Layout
-----------

The active solver is intentionally split into a thin wrapper plus a small
backend package.

``flowcell_2d.memo_flow_cell``
   Small public API for the paper workflow.

``flowcell_2d.flow_cell_2d_petsc``
   Thin reference-backend facade with the plain-language validation methods we
   actually use in tests and research scripts.

``flowcell_2d.memo_backend.spaces``
   Mesh layouts, RT numbering, precomputed geometry, and constant operators.

``flowcell_2d.memo_backend.constitutive``
   The memo constitutive functions and parameter-estimate calculations.

``flowcell_2d.memo_backend.assembly``
   Nonlinear residual and frozen-linearization assembly.

``flowcell_2d.memo_backend.solve``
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

The active solver follows a full-Newton-first memo workflow.

1. Start from an admissible state.
2. Freeze coefficients at the current iterate.
3. Choose requested ``theta``, ``mu``, and ``nu`` from the memo control rule.
4. Assemble and solve the regularized full Newton mixed system with
   ``theta = 1`` and the requested ``mu``/``nu``.
5. Apply admissibility-aware Armijo backtracking.
6. If that accepted step fails and the requested ``theta < 1``, retry with the
   memo fallback linearization.
7. Accept the step, update the state, and record which linearization was used.
8. Stop when the residual or step size satisfies the memo tolerances.

The default ``parameter_update="auto"`` path implements the theory-guided
adaptive rule documented in the paper appendix. In that rule, ``mu`` is an
optional outlet-``T`` safeguard that is usually zero and is activated only when
the default liquid trace margin becomes nonpositive, while ``nu`` is kept
positive to regularize the mixed Newton subproblem used by the first-attempt
full Newton solve.

Where ``theta``, ``mu``, and ``nu`` Enter
-----------------------------------------

``theta``
   Scales the nonlinear block ``a_N^n`` in the frozen linearization.

``nu``
   Adds the outlet-flux regularization term used in the frozen-subproblem
   well-posedness argument and in the safeguarded full-Newton-first solver.

``mu``
   Is the optional outlet-``T`` safeguard. It is carried by the controls even
   when set to zero.

Outlet Observables
------------------

The method :meth:`flowcell_2d.memo_flow_cell.MemoFlowCell.outlet_observables`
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

``papers/flow-cell-2d/papers/flow-cell-2d/scripts/run_memo_manufactured_convergence.py``
   Runs the primary manufactured-solution validation benchmark for the paper and
   writes policy-specific per-level error tables plus diagnostics,
   iteration-history, field-error, and fitted-rate CSVs.

``papers/flow-cell-2d/papers/flow-cell-2d/scripts/plot_memo_manufactured.py``
   Builds the manufactured-benchmark error and solver-diagnostic figures used by
   the main validation story.

``papers/flow-cell-2d/papers/flow-cell-2d/scripts/run_flow_cell_unstructured_convergence.py``
   Runs the physical flow-cell mesh-sensitivity and solver-diagnostics study
   with the same controls, including policy-specific diagnostics,
   iteration-history, and field-error sidecars. It is not the primary
   accuracy-validation path.

``papers/flow-cell-2d/papers/flow-cell-2d/scripts/plot_flowcell.py``
   Builds the physical-study mesh-sensitivity and bottom-velocity figures from
   those CSVs.

``papers/flow-cell-1d/experiments/compare_to_flow_cell/run.py``
   Runs the compare-to-measurement sweep with the same adaptive controls.

``papers/flow-cell-1d/experiments/compare_to_flow_cell/fit_two_phase_results.py``
   Fits the selected two-phase parameters against the measurement data with the
   same adaptive controls.

Internal Reference Solver
-------------------------

The low-level algebra and KSP implementation are kept in
``flowcell_2d.flow_cell_2d_petsc``. That module is still useful for tiny-mesh
validation and exact memo cross-checks, but the intended public entry point is
``flowcell_2d.memo_flow_cell``.

If a test or validation script needs direct backend access through the public
wrapper, use :attr:`flowcell_2d.memo_flow_cell.MemoFlowCell.validation_backend`.
That hook is for in-repository validation only, not normal workflow code.
