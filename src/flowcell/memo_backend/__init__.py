"""Data-oriented backend for the memo reference solver.

The active public API lives in :mod:`flowcell.memo_flow_cell`, while the
reference backend lives in :mod:`flowcell.flow_cell_2d_petsc`. This package
holds the implementation details for the reference backend so the top-level
solver class can stay small and read like the memo:

- :mod:`flowcell.memo_backend.model` stores shared data containers.
- :mod:`flowcell.memo_backend.spaces` builds meshes, layouts, and constant operators.
- :mod:`flowcell.memo_backend.constitutive` stores the memo constitutive laws.
- :mod:`flowcell.memo_backend.assembly` assembles nonlinear and linearized forms.
- :mod:`flowcell.memo_backend.solve` runs the safeguarded outer iteration.
"""

from flowcell.memo_backend.model import (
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
from flowcell.memo_backend.runtime import (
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
