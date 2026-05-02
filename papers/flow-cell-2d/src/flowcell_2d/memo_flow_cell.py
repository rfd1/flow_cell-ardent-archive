"""Public memo-only solver API.

This module is the new front door for the active flow-cell solver. The goal is
to keep the public surface small and aligned with the memo:

1. Build scaled parameters for the 2D problem.
2. Choose memo iteration controls.
3. Assemble the solver once.
4. Generate or transfer an initial state.
5. Run the explicit outer iteration.
6. Inspect outlet observables and diagnostics.

The wrapper delegates assembly and solves to the implementation selected by the
memo runtime, which defaults to the staged multiphenics-backed path while
retaining the memo-faithful 2D reference backend in
``flow_cell_2d_petsc.py`` for cross-validation. This wrapper exists so the
active codebase speaks in memo concepts instead of historical solver names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from flowcell_2d.memo_backend.model import MemoParameters, MemoState
from flowcell_2d.memo_backend.runtime import apply_solver_runtime_overrides
from flowcell_2d.flow_cell_2d_petsc import (
    DEFAULT_ARMIJO,
    DEFAULT_LINE_SEARCH_BETA,
    DEFAULT_MAX_IT,
    DEFAULT_MIN_ALPHA,
    DEFAULT_MU_MIN,
    DEFAULT_NU_MIN,
    DEFAULT_RESIDUAL_TOL,
    DEFAULT_RHO,
    DEFAULT_SIGMA_THETA,
    DEFAULT_STEP_TOL,
    DEFAULT_TERMINATION_CRITERION,
    DEFAULT_THETA_INCREMENT,
    DEFAULT_THETA_INITIAL,
    FlowCellPETSc2D,
)
from flowcell_2d.solver_diagnostics import IterationControls, OutletObservables


_ITERATIVE_FIELDSPLIT_PRESETS = {
    "default": {
        "fieldsplit_0_pc_type": "ilu",
        "fieldsplit_1_pc_type": "jacobi",
    },
    "q-jacobi-w-ilu": {
        "fieldsplit_0_pc_type": "jacobi",
        "fieldsplit_1_pc_type": "ilu",
    },
}


def iterative_fieldsplit_preset_names() -> tuple[str, ...]:
    """Return the supported public presets for live iterative memo solves."""

    return tuple(_ITERATIVE_FIELDSPLIT_PRESETS)


def build_iterative_fieldsplit_petsc_options(
    *,
    preset: str = "default",
    q_pc_type: str | None = None,
    w_pc_type: str | None = None,
    factor_solver_type: str | None = None,
) -> dict[str, str]:
    """Build PETSc option overrides for the supported iterative fieldsplit path."""

    if preset not in _ITERATIVE_FIELDSPLIT_PRESETS:
        raise ValueError(
            f"Unknown iterative fieldsplit preset {preset!r}; "
            f"expected one of {sorted(_ITERATIVE_FIELDSPLIT_PRESETS)}."
        )
    options = dict(_ITERATIVE_FIELDSPLIT_PRESETS[preset])
    if q_pc_type is not None:
        options["fieldsplit_0_pc_type"] = str(q_pc_type)
    if w_pc_type is not None:
        options["fieldsplit_1_pc_type"] = str(w_pc_type)
    if factor_solver_type is not None:
        options["pc_factor_mat_solver_type"] = str(factor_solver_type)
    return options


@dataclass(frozen=True)
class MemoIterationControls:
    """Nonlinear iteration controls written in memo language.

    These fields intentionally mirror the symbols used in the manuscript and
    memo. The wrapper simply translates them into the keyword arguments
    expected by the low-level solver backend.
    """

    parameter_update: str | Callable[..., dict] = "auto"
    sigma_theta: float = DEFAULT_SIGMA_THETA
    rho: float = DEFAULT_RHO
    theta_initial: float = DEFAULT_THETA_INITIAL
    theta_increment: float = DEFAULT_THETA_INCREMENT
    mu_min: float = DEFAULT_MU_MIN
    nu_min: float = DEFAULT_NU_MIN
    theta_fixed: float | None = None
    mu_fixed: float | None = None
    nu_fixed: float | None = None
    residual_tol: float = DEFAULT_RESIDUAL_TOL
    step_tol: float = DEFAULT_STEP_TOL
    termination_criterion: str = DEFAULT_TERMINATION_CRITERION
    max_it: int = DEFAULT_MAX_IT
    line_search_beta: float = DEFAULT_LINE_SEARCH_BETA
    armijo: float = DEFAULT_ARMIJO
    min_alpha: float = DEFAULT_MIN_ALPHA

    def solver_kwargs(self) -> dict[str, float | int | str | Callable[..., dict] | None]:
        """Translate the public memo controls into backend keyword arguments."""

        return {
            "parameter_update": self.parameter_update,
            "sigma_theta": self.sigma_theta,
            "rho": self.rho,
            "theta_initial": self.theta_initial,
            "theta_increment": self.theta_increment,
            "mu_min": self.mu_min,
            "nu_min": self.nu_min,
            "theta_fixed": self.theta_fixed,
            "mu_fixed": self.mu_fixed,
            "nu_fixed": self.nu_fixed,
            "residual_tol": self.residual_tol,
            "step_tol": self.step_tol,
            "termination_criterion": self.termination_criterion,
            "max_it": self.max_it,
            "line_search_beta": self.line_search_beta,
            "armijo": self.armijo,
            "min_alpha": self.min_alpha,
        }

    def active_controls(self, applied: IterationControls) -> IterationControls:
        return IterationControls(theta=applied.theta, mu=applied.mu, nu=applied.nu)


@dataclass
class MemoDiagnostics:
    """Human-oriented view of one solve.

    The raw solver histories are preserved because they are useful for research
    and debugging, but the high-level lists are the ones intended for quick
    reading and plotting.
    """

    controls: IterationControls
    outlet_observables: OutletObservables
    implementation_backend: str
    final_residual: float
    used_full_newton: bool
    used_memo_fallback: bool = False
    residual_history: list[float] = field(default_factory=list)
    accepted_step_lengths: list[float] = field(default_factory=list)
    line_search_rejections: list[int] = field(default_factory=list)
    admissibility_margins: list[dict[str, float]] = field(default_factory=list)
    stability_certificate_summary: dict[str, float | int | str | bool | None] | None = None
    raw_iteration_history: list[dict] = field(default_factory=list)
    raw_line_search_history: list[dict] = field(default_factory=list)

    @property
    def fallback_to_full_newton(self) -> bool:
        """Deprecated compatibility alias for ``used_full_newton``."""

        return self.used_full_newton

    @property
    def fallback_to_memo(self) -> bool:
        """Deprecated compatibility alias for ``used_memo_fallback``."""

        return self.used_memo_fallback

    @classmethod
    def from_solver(
        cls,
        solver: FlowCellPETSc2D,
        *,
        summary: dict[str, float | int | str | bool | None],
        outlet_observables: OutletObservables,
    ) -> "MemoDiagnostics":
        raw_iteration_history = [dict(entry) for entry in solver.iteration_history]
        raw_line_search_history = [dict(entry) for entry in solver.adaptive_iteration_history]
        residual_history = [
            float(entry.get("fnorm_after", entry.get("residual", np.nan)))
            for entry in raw_iteration_history
        ]
        step_lengths = [
            float(entry.get("alpha", np.nan))
            for entry in raw_iteration_history
        ]
        rejections = [
            int(entry.get("rejections", entry.get("rejection", 0)))
            for entry in raw_iteration_history
        ]
        margin_keys = (
            "pressure_gap_min",
            "saturation_min",
            "saturation_max_margin",
            "trace_min",
            "trace_max_margin",
            "outlet_coupling_min",
        )
        admissibility_margins = [
            {
                key: float(entry[key])
                for key in margin_keys
                if key in entry
            }
            for entry in raw_iteration_history
        ]
        stability_certificate_summary = getattr(solver, "latest_stability_certificate_summary", None)
        return cls(
            controls=solver.current_iteration_controls(),
            outlet_observables=outlet_observables,
            implementation_backend=str(summary.get("implementation_backend", "reference")),
            final_residual=float(summary["final_residual"]),
            used_full_newton=bool(summary.get("used_full_newton", summary["fallback_to_full_newton"])),
            used_memo_fallback=bool(summary.get("used_memo_fallback", summary.get("fallback_to_memo", False))),
            residual_history=residual_history,
            accepted_step_lengths=step_lengths,
            line_search_rejections=rejections,
            admissibility_margins=admissibility_margins,
            stability_certificate_summary=None if stability_certificate_summary is None else dict(stability_certificate_summary),
            raw_iteration_history=raw_iteration_history,
            raw_line_search_history=raw_line_search_history,
        )


class MemoFlowCell:
    """Active memo-only solver.

    The class exposes a compact public API while delegating assembly and solves
    to the implementation selected by the memo runtime. Only the memo model is supported:
    2D, unstructured triangles, RT/DG spaces, admissible iterates, and the
    safeguarded explicit outer iteration.
    """

    def __init__(
        self,
        N: int = 4,
        d: int = 0,
        *,
        controls: MemoIterationControls | None = None,
        varphi: float = 0.1,
        structured: bool = False,
        num_refinements: int = 0,
        quadrature_degree: int | None = None,
        trace_quadrature_degree: int | None = None,
        mesh_output_dir=None,
        petsc_options: dict | None = None,
        implementation_backend: str | None = None,
        linear_solver_backend: str | None = None,
        **model_kwargs,
    ) -> None:
        if structured:
            raise ValueError("MemoFlowCell supports only unstructured triangular meshes")
        self.controls = MemoIterationControls() if controls is None else controls
        self._solver = FlowCellPETSc2D(
            N=N,
            d=d,
            varphi=varphi,
            structured=False,
            num_refinements=num_refinements,
            quadrature_degree=quadrature_degree,
            trace_quadrature_degree=trace_quadrature_degree,
            mesh_output_dir=mesh_output_dir,
            petsc_options=petsc_options,
            **self.controls.solver_kwargs(),
            **model_kwargs,
        )
        if implementation_backend is not None or linear_solver_backend is not None:
            apply_solver_runtime_overrides(
                self._solver,
                implementation_backend=implementation_backend,
                linear_solver_backend=linear_solver_backend,
            )
        self._current_state: MemoState | None = None

    @property
    def validation_backend(self) -> FlowCellPETSc2D:
        """Expose the reference backend intentionally for in-repo validation."""

        return self._solver

    @property
    def iteration_history(self) -> list[dict]:
        return self._solver.iteration_history

    @property
    def adaptive_iteration_history(self) -> list[dict]:
        return self._solver.adaptive_iteration_history

    @property
    def h(self) -> float:
        """Return the minimum edge length of the current triangular mesh."""

        return float(self._solver.mesh.h)

    @property
    def num_dofs(self) -> int:
        return self._solver.num_dofs

    @property
    def requested_implementation_backend(self) -> str:
        return str(getattr(self._solver, "memo_requested_implementation_backend", "reference"))

    @property
    def requested_linear_solver_backend(self) -> str:
        return str(getattr(self._solver, "memo_linear_solver_backend", "dense"))

    @property
    def petsc_options(self) -> dict:
        return dict(self._solver.petsc_options)

    def assemble(self) -> None:
        """Assemble the memo finite element operators once for this mesh."""

        self._solver.assemble()

    def print_dimensionless_parameters(self) -> None:
        """Print the scaled coefficients used by the current memo solve."""

        self._solver.print_dimensionless_parameters()

    def make_initial_state(self) -> MemoState:
        """Construct the default admissible starting iterate from the backend."""

        return self._solver.make_initial_state()

    def solve(self, initial_state: MemoState | None = None) -> MemoState:
        """Run the memo outer iteration until the stopping criteria are met."""

        state = self._solver.solve(initial_guess=initial_state)
        self._current_state = state
        return self._current_state

    def transfer_state_from(
        self,
        previous_solver: "MemoFlowCell",
        previous_state: MemoState,
    ) -> MemoState:
        """Interpolate a coarse state and recenter it inside the admissible set.

        Pure interpolation can place the fine-grid iterate very close to the
        admissibility boundary. To keep continuation robust, the public wrapper
        blends the transferred state with the default admissible guess until a
        modest safety margin is recovered.
        """

        transferred = self._solver.transfer_state_exact_from(
            previous_solver.validation_backend,
            previous_state,
        )
        q_transferred = self._solver.vector_from_state(transferred)
        q_default = self._solver.vector_from_state(self._solver.make_initial_state())
        default_margins = self._solver.state_margins(q_default)
        target_margins = {
            key: 0.25 * float(value)
            for key, value in default_margins.items()
            if np.isfinite(value)
        }

        alpha = 1.0
        q_candidate = q_transferred.copy()
        while alpha > 1.0e-6:
            margins = self._solver.state_margins(q_candidate)
            safe = self._solver.state_is_admissible(q_candidate) and all(
                margins.get(key, np.inf) >= target
                for key, target in target_margins.items()
            )
            if safe:
                return self._solver.state_from_q_vector(q_candidate)
            alpha *= 0.5
            q_candidate = q_default + alpha * (q_transferred - q_default)

        return self._solver.state_from_q_vector(q_default)

    def outlet_observables(self, state: MemoState | None = None) -> OutletObservables:
        """Return the dimensionless outlet quantities for a given memo state."""

        return self._solver.outlet_observables(state=state)

    def solver_diagnostics(self, state: MemoState | None = None) -> MemoDiagnostics:
        """Summarize the most recent solve in human-readable memo terms."""

        summary = self._solver.solver_diagnostics(state=state)
        outlet = self._solver.outlet_observables(state=state)
        return MemoDiagnostics.from_solver(
            self._solver,
            summary=summary,
            outlet_observables=outlet,
        )
