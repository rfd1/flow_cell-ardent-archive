"""Data-oriented backend for the memo reference solver.

The active public API lives in :mod:`flowcell_2d.memo_flow_cell`, while the
reference backend lives in :mod:`flowcell_2d.flow_cell_2d_petsc`. This package
holds the implementation details for the reference backend so the top-level
solver class can stay small and read like the memo:

- :mod:`flowcell_2d.memo_backend.model` stores shared data containers.
- :mod:`flowcell_2d.memo_backend.spaces` builds meshes, layouts, and constant operators.
- :mod:`flowcell_2d.memo_backend.constitutive` stores the memo constitutive laws.
- :mod:`flowcell_2d.memo_backend.assembly` assembles nonlinear and linearized forms.
- :mod:`flowcell_2d.memo_backend.solve` runs the safeguarded outer iteration.
"""

from flowcell_2d.memo_backend.model import (
    CellData,
    IterationParameters,
    LocalCellParameterEstimate,
    LocalizedParameterEstimates,
    LocalOutletEdgeParameterEstimate,
    MemoParameters,
    MemoState,
    ParameterEstimates,
    QLayout,
    WLayout,
)
from flowcell_2d.memo_backend.runtime import (
    configure_solver_runtime,
    resolve_implementation_backend,
    resolve_kernel_backend,
    resolve_linear_solver_backend,
)

__all__ = [
    "CellData",
    "IterationParameters",
    "LocalCellParameterEstimate",
    "LocalizedParameterEstimates",
    "LocalOutletEdgeParameterEstimate",
    "MemoParameters",
    "MemoState",
    "ParameterEstimates",
    "QLayout",
    "WLayout",
    "configure_solver_runtime",
    "resolve_implementation_backend",
    "resolve_kernel_backend",
    "resolve_linear_solver_backend",
]
