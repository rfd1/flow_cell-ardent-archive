Solvers
=======

The active 2D solver surface is intentionally small and memo-focused.

Active Public Solver
--------------------

.. automodule:: flowcell_2d.memo_flow_cell
   :members:
   :undoc-members:
   :show-inheritance:

Internal Reference Solver
-------------------------

The low-level algebra used for memo validation is still available for
in-repository cross-checks:

.. automodule:: flowcell_2d.flow_cell_2d_petsc
   :members:
   :undoc-members:
   :show-inheritance:

Internal Backend Modules
------------------------

These modules hold the data-oriented implementation used by the memo reference
solver:

.. automodule:: flowcell_2d.memo_backend.model
   :members:

.. automodule:: flowcell_2d.memo_backend.spaces
   :members:

.. automodule:: flowcell_2d.memo_backend.constitutive
   :members:

.. automodule:: flowcell_2d.memo_backend.assembly
   :members:

.. automodule:: flowcell_2d.memo_backend.solve
   :members:

Legacy Solvers
--------------

Older solver modules remain in the repository for historical reference, but
they are no longer part of the main documented workflow.

- ``flowcell_1d.flow_cell``: 1D manuscript-facing solver.
- ``flowcell_2d.flow_cell_2d``: older 2D DOLFINx solver, currently unused inside
  the active repo workflows.
- ``flowcell_1d.flow_cell_petsc``: older 1D PETSc solver used only by archived
  comparison scripts.

Use ``flowcell_2d.memo_flow_cell`` for active 2D workflows and
``flowcell_2d.flow_cell_2d_petsc`` only for memo-faithful cross-validation.
