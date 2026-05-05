"""Helpers for legacy workflow warnings."""

from __future__ import annotations

import warnings


def warn_legacy_script(*, name: str, replacement: str, detail: str | None = None) -> None:
    """Warn when a historical script is used instead of the active 1D workflow."""

    message = (
        f"{name} is a legacy workflow kept for historical reference. "
        f"Prefer {replacement} for active manuscript-facing work."
    )
    if detail:
        message += f" {detail}"
    warnings.warn(message, FutureWarning, stacklevel=2)


__all__ = ["warn_legacy_script"]
