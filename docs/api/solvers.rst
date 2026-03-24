Solvers
=======

The active solver surface is intentionally small and memo-focused.

Active Public Solver
--------------------

.. automodule:: flowcell.memo_flow_cell
   :members:
   :undoc-members:
   :show-inheritance:

Internal Reference Solver
-------------------------

The low-level algebra used for memo validation is still available for
in-repository cross-checks:

.. automodule:: flowcell.flow_cell_2d_petsc
   :members:
   :undoc-members:
   :show-inheritance:

Internal Backend Modules
------------------------

These modules hold the data-oriented implementation used by the memo reference
solver:

.. automodule:: flowcell.memo_backend.model
   :members:

.. automodule:: flowcell.memo_backend.spaces
   :members:

.. automodule:: flowcell.memo_backend.constitutive
   :members:

.. automodule:: flowcell.memo_backend.assembly
   :members:

.. automodule:: flowcell.memo_backend.solve
   :members:

Legacy Solvers
--------------

Older solver modules remain in the repository for historical reference, but
they are no longer part of the main documented workflow.
