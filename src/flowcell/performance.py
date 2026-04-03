"""Lightweight wall-clock and resident-memory helpers for solver workflows."""

from __future__ import annotations

from dataclasses import dataclass
import sys
import time

try:
    import resource
except ImportError:  # pragma: no cover - resource is expected on Linux CI/devcontainers.
    resource = None


def resident_memory_mb() -> float:
    """Return current resident set size in MiB.

    Linux devcontainers and CI expose ``/proc/self/status`` with the current
    ``VmRSS``. If that probe is unavailable, fall back to the process peak RSS
    as a conservative proxy.
    """

    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0  # KiB -> MiB
    except (OSError, ValueError):
        pass
    return process_peak_rss_mb()


def process_peak_rss_mb() -> float:
    """Return the process peak RSS in MiB when the platform reports it."""

    if resource is None:
        return 0.0
    try:
        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (AttributeError, OSError, ValueError):
        return 0.0
    if sys.platform == "darwin":
        return peak / (1024.0 * 1024.0)
    return peak / 1024.0  # Linux reports KiB.


@dataclass(frozen=True)
class PerformanceSnapshot:
    """One measured wall-clock and memory sample."""

    wall_clock_seconds: float
    resident_memory_mb: float
    resident_memory_delta_mb: float
    memory_peak_proxy_mb: float

    def as_dict(self) -> dict[str, float]:
        return {
            "wall_clock_seconds": float(self.wall_clock_seconds),
            "resident_memory_mb": float(self.resident_memory_mb),
            "resident_memory_delta_mb": float(self.resident_memory_delta_mb),
            "memory_peak_proxy_mb": float(self.memory_peak_proxy_mb),
        }


def measure_call(func, /, *args, **kwargs):
    """Run ``func`` and return ``(result, PerformanceSnapshot)``.

    ``memory_peak_proxy_mb`` uses the process peak RSS when available and
    otherwise falls back to the larger of the before/after resident samples.
    That makes the field a stable, monotone proxy even when exact per-call peak
    tracking is unavailable without heavier tooling.
    """

    rss_before = resident_memory_mb()
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    rss_after = resident_memory_mb()
    peak_proxy = max(process_peak_rss_mb(), rss_before, rss_after)
    return result, PerformanceSnapshot(
        wall_clock_seconds=elapsed,
        resident_memory_mb=rss_after,
        resident_memory_delta_mb=max(0.0, rss_after - rss_before),
        memory_peak_proxy_mb=peak_proxy,
    )


__all__ = [
    "PerformanceSnapshot",
    "measure_call",
    "process_peak_rss_mb",
    "resident_memory_mb",
]
