"""Shared Gate-3 policy-sweep helpers for manuscript-facing workflows."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Mapping, Sequence


DEFAULT_SOLVER_POLICY = "auto"
LEGACY_EXACT_NEWTON_NU_ONLY_POLICY = "exact-newton-nu-only"
DEFAULT_LEGACY_EXACT_NEWTON_NU_ONLY = 1.0e-3


@dataclass(frozen=True)
class SolverPolicySpec:
    """Resolved solver-policy configuration."""

    name: str
    parameter_update: str
    theta_fixed: float | None
    mu_fixed: float | None
    nu_fixed: float | None
    rationale: str
    diagnostic_only: bool = False

    def solver_kwargs(self) -> dict[str, str | float | None]:
        return {
            "parameter_update": self.parameter_update,
            "theta_fixed": self.theta_fixed,
            "mu_fixed": self.mu_fixed,
            "nu_fixed": self.nu_fixed,
        }

    def requested_controls(self) -> dict[str, str | float]:
        if self.parameter_update == "auto":
            return {
                "parameter_update": "auto",
                "theta": "adaptive",
                "mu": "adaptive",
                "nu": "adaptive",
            }
        assert self.theta_fixed is not None
        assert self.mu_fixed is not None
        assert self.nu_fixed is not None
        return {
            "parameter_update": "fixed",
            "theta": float(self.theta_fixed),
            "mu": float(self.mu_fixed),
            "nu": float(self.nu_fixed),
        }


_POLICY_TABLE = {
    "auto": SolverPolicySpec(
        name="auto",
        parameter_update="auto",
        theta_fixed=None,
        mu_fixed=None,
        nu_fixed=None,
        rationale="Theory-guided adaptive baseline.",
    ),
    "exact-newton-nu-1e-2": SolverPolicySpec(
        name="exact-newton-nu-1e-2",
        parameter_update="fixed",
        theta_fixed=1.0,
        mu_fixed=0.0,
        nu_fixed=1.0e-2,
        rationale="Exact Newton with large outlet regularization.",
    ),
    "exact-newton-nu-1e-3": SolverPolicySpec(
        name="exact-newton-nu-1e-3",
        parameter_update="fixed",
        theta_fixed=1.0,
        mu_fixed=0.0,
        nu_fixed=1.0e-3,
        rationale="Exact Newton with moderate outlet regularization.",
    ),
    "exact-newton-nu-1e-4": SolverPolicySpec(
        name="exact-newton-nu-1e-4",
        parameter_update="fixed",
        theta_fixed=1.0,
        mu_fixed=0.0,
        nu_fixed=1.0e-4,
        rationale="Exact Newton with small outlet regularization.",
    ),
    "exact-newton-mu-nu": SolverPolicySpec(
        name="exact-newton-mu-nu",
        parameter_update="fixed",
        theta_fixed=1.0,
        mu_fixed=1.0e-2,
        nu_fixed=1.0e-3,
        rationale="Exact Newton with outlet-penalty rescue via mu + nu.",
    ),
    "memo-theta-nu": SolverPolicySpec(
        name="memo-theta-nu",
        parameter_update="fixed",
        theta_fixed=0.5,
        mu_fixed=0.0,
        nu_fixed=1.0e-3,
        rationale="Memo linearization with reduced theta and moderate nu.",
    ),
    "stress-unregularized": SolverPolicySpec(
        name="stress-unregularized",
        parameter_update="fixed",
        theta_fixed=1.0,
        mu_fixed=0.0,
        nu_fixed=0.0,
        rationale="Diagnostic-only unregularized stress test.",
        diagnostic_only=True,
    ),
}


COMMON_SCORECARD_COLUMNS = (
    "policy_name",
    "problem_suite",
    "k",
    "varphi",
    "refinement_min",
    "refinement_max",
    "num_levels",
    "requested_controls",
    "applied_controls_final",
    "converged",
    "accepted_nonlinear_iterations",
    "line_search_rejections",
    "final_residual",
    "used_full_newton",
    "used_memo_fallback",
    "linear_backend",
    "factor_solver_or_preconditioner",
    "krylov_reason_and_iterations",
    "linear_retry_used",
    "wall_clock_seconds",
    "memory_peak_proxy",
    "min_delta_G",
    "min_delta_tilde_S_nu",
    "margins_all_positive",
    "hypothesis_verifiable",
    "residual_contraction_ratios",
    "observed_convergence_order",
    "nk_convergence_observed",
    "nk_story_viable",
    "manufactured_or_physical_acceptance_summary",
    "failure_class",
    "recommendation",
)


def solver_policy_choices(*, include_legacy_alias: bool = False) -> tuple[str, ...]:
    choices = tuple(_POLICY_TABLE)
    if include_legacy_alias:
        return choices + (LEGACY_EXACT_NEWTON_NU_ONLY_POLICY,)
    return choices


def resolve_solver_policy(
    policy: str,
    *,
    nu_fixed: float | None = None,
) -> SolverPolicySpec:
    if policy == LEGACY_EXACT_NEWTON_NU_ONLY_POLICY:
        resolved_nu = DEFAULT_LEGACY_EXACT_NEWTON_NU_ONLY if nu_fixed is None else float(nu_fixed)
        return SolverPolicySpec(
            name=policy,
            parameter_update="fixed",
            theta_fixed=1.0,
            mu_fixed=0.0,
            nu_fixed=resolved_nu,
            rationale="Legacy Gate-1 alias for fixed-nu exact Newton.",
        )
    try:
        return _POLICY_TABLE[policy]
    except KeyError as exc:  # pragma: no cover - defensive error path.
        raise ValueError(
            f"Unknown solver policy {policy!r}; expected one of {sorted(solver_policy_choices(include_legacy_alias=True))}."
        ) from exc


def solver_policy_suffix(
    *,
    policy: str,
    nu_fixed: float | None = None,
) -> str:
    resolved = resolve_solver_policy(policy, nu_fixed=nu_fixed)
    if resolved.name == LEGACY_EXACT_NEWTON_NU_ONLY_POLICY:
        assert resolved.nu_fixed is not None
        return f"-policy={resolved.name}-nu={resolved.nu_fixed:.0e}"
    return f"-policy={resolved.name}"


def compact_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def summarize_margin_diagnostics(records: Sequence[Mapping[str, Any]]) -> dict[str, float | bool | None]:
    min_delta_g: float | None = None
    min_delta_tilde: float | None = None
    hypothesis_flags: list[bool] = []
    seen_complete_margin_record = False

    for record in records:
        delta_g = _optional_float(record.get("delta_G"))
        delta_tilde = _optional_float(record.get("delta_tilde_S_nu"))
        delta_trace = _optional_float(record.get("delta_trace_penalty"))
        if delta_g is not None:
            min_delta_g = delta_g if min_delta_g is None else min(min_delta_g, delta_g)
        if delta_tilde is not None:
            min_delta_tilde = delta_tilde if min_delta_tilde is None else min(min_delta_tilde, delta_tilde)
        if delta_g is None or delta_tilde is None or delta_trace is None:
            continue
        seen_complete_margin_record = True
        satisfied = record.get("theorem_hypotheses_satisfied")
        if isinstance(satisfied, bool):
            hypothesis_flags.append(satisfied)
        else:
            hypothesis_flags.append(delta_g > 0.0 and delta_tilde > 0.0 and delta_trace > 0.0)

    margins_all_positive = seen_complete_margin_record and bool(hypothesis_flags) and all(hypothesis_flags)
    return {
        "min_delta_G": min_delta_g,
        "min_delta_tilde_S_nu": min_delta_tilde,
        "margins_all_positive": margins_all_positive,
        "hypothesis_verifiable": margins_all_positive,
    }


def residual_contraction_ratios(records: Sequence[Mapping[str, Any]]) -> list[float]:
    ratios: list[float] = []
    for record in records:
        before = _optional_float(record.get("fnorm_before"))
        after = _optional_float(record.get("fnorm_after"))
        if before is None or after is None or before <= 0.0:
            continue
        ratios.append(after / before)
    return ratios


def observed_convergence_order(records: Sequence[Mapping[str, Any]]) -> float | None:
    residuals: list[float] = []
    for record in records:
        after = _optional_float(record.get("fnorm_after"))
        if after is None or after <= 0.0:
            continue
        residuals.append(after)
    if len(residuals) < 3:
        return None
    for r0, r1, r2 in zip(residuals[:-2], residuals[1:-1], residuals[2:], strict=True):
        if r0 <= 0.0 or r1 <= 0.0 or r2 <= 0.0:
            continue
        denominator = math.log(r1 / r0)
        if abs(denominator) < 1.0e-14:
            continue
        numerator = math.log(r2 / r1)
        order = numerator / denominator
        if math.isfinite(order):
            return float(order)
    return None


def summarize_nk_diagnostics(records: Sequence[Mapping[str, Any]]) -> dict[str, str | float | bool | None]:
    ratios = residual_contraction_ratios(records)
    order = observed_convergence_order(records)
    finite_ratios = [ratio for ratio in ratios if math.isfinite(ratio)]
    tail = finite_ratios[-3:]
    linear_contraction_observed = bool(tail) and all(0.0 <= ratio < 1.0 for ratio in tail)
    quadratic_tail_observed = False
    if order is not None and math.isfinite(order):
        quadratic_tail_observed = order >= 1.5
    elif len(tail) >= 2:
        quadratic_tail_observed = tail[-2] < 1.0 and tail[-1] < 0.5 * tail[-2]
    return {
        "residual_contraction_ratios": compact_json(finite_ratios),
        "observed_convergence_order": order,
        "linear_contraction_observed": linear_contraction_observed,
        "nk_convergence_observed": quadratic_tail_observed,
    }
