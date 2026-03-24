"""Runtime selection for memo backend acceleration kernels."""

from __future__ import annotations

import importlib
import os


_VALID_BACKENDS = {"auto", "python", "native"}


def resolve_kernel_backend() -> tuple[str, object | None]:
    requested = os.environ.get("FLOWCELL_MEMO_KERNEL_BACKEND", "auto").strip().lower()
    if requested not in _VALID_BACKENDS:
        raise ValueError(
            "FLOWCELL_MEMO_KERNEL_BACKEND must be one of "
            f"{sorted(_VALID_BACKENDS)}, got {requested!r}"
        )

    if requested == "python":
        return "python", None

    try:
        native_module = importlib.import_module("flowcell._memo_kernels")
    except Exception as exc:
        if requested == "native":
            raise RuntimeError("Requested native memo kernels, but flowcell._memo_kernels is unavailable") from exc
        return "python", None

    return "native", native_module


def configure_solver_runtime(solver) -> None:
    backend_name, native_module = resolve_kernel_backend()
    solver.memo_kernel_backend = backend_name
    solver.memo_native_kernels = native_module
