"""Run the physical flow-cell mesh-sensitivity and diagnostics study.

The checked live manuscript path is the sparse-direct memo solve exposed by the
public ``MemoFlowCell`` wrapper. On the reference backend that path may still
retry through dense fallback when the runtime allows it, while the staged
multiphenicsx live path keeps silent dense fallback disabled so sparse/direct
failures stay visible in the diagnostics instead of downgrading silently.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_2d.memo_flow_cell import (
    MemoFlowCell,
    MemoIterationControls,
    MemoParameters,
    MemoState,
    build_iterative_fieldsplit_petsc_options,
    iterative_fieldsplit_preset_names,
)
from flowcell_2d.policy_sweep import (
    COMMON_SCORECARD_COLUMNS,
    DEFAULT_LEGACY_EXACT_NEWTON_NU_ONLY,
    DEFAULT_SOLVER_POLICY,
    LEGACY_EXACT_NEWTON_NU_ONLY_POLICY,
    compact_json,
    resolve_solver_policy,
    solver_policy_choices,
    solver_policy_suffix as shared_solver_policy_suffix,
    summarize_margin_diagnostics,
    summarize_nk_diagnostics,
)
from flowcell_2d.performance import measure_call
from flowcell_2d.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir


SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR)
ensure_dir(FIGURE_ARTIFACTS_DIR)
THEORY_GUIDED_SIGMA_THETA = 0.9
THEORY_GUIDED_RHO = 0.5
THEORY_GUIDED_THETA_INITIAL = 0.0
THEORY_GUIDED_THETA_INCREMENT = 0.2
THEORY_GUIDED_MU_MIN = 0.0
THEORY_GUIDED_NU_MIN = 1.0e-10
THEORY_GUIDED_MIN_ALPHA = 2.0 ** -16
EXACT_NEWTON_NU_ONLY_POLICY = LEGACY_EXACT_NEWTON_NU_ONLY_POLICY
DEFAULT_EXACT_NEWTON_NU_ONLY = DEFAULT_LEGACY_EXACT_NEWTON_NU_ONLY
DEFAULT_IMPLEMENTATION_BACKEND = "multiphenicsx"
DEFAULT_LINEAR_BACKEND = "sparse"
DEFAULT_ITERATIVE_PRECONDITIONER_PRESET = "default"
# Gate 1 locks these manuscript-facing sidecar names; keep the manifest and
# smoke tests aligned with any future changes here.
DIAGNOSTICS_SUFFIX = "-diagnostics.csv"
ITERATION_HISTORY_SUFFIX = "-iteration-history.csv"
FIELD_ERRORS_SUFFIX = "-field-errors.csv"
SCORECARD_SUFFIX = "-scorecard.csv"


@dataclass
class SolvedLevel:
    refinement: int
    solver: MemoFlowCell
    state: MemoState
    performance_diagnostics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SolvedLevelSummary:
    """Lightweight convergence-level record for CSV and sidecar writing.

    The full ``SolvedLevel`` object keeps the mesh, dense operators, PETSc
    objects, and the accepted state alive. That is useful while we are still
    solving or while one level is needed as the fine reference, but it is far
    too expensive to retain for every refinement level on large runs.

    This summary stores only the pieces required to write the main convergence
    CSV and the diagnostics/field-error sidecars after the heavy solver objects,
    state vectors, and transfer caches have been released.
    """

    refinement: int
    h: float
    num_dofs: int
    diagnostics: dict[str, float | int | str | bool | None]
    iteration_history: tuple[dict[str, float | int | str | bool | None], ...]
    adaptive_iteration_history: tuple[dict[str, float | int | str | bool | None], ...]


@dataclass(frozen=True)
class CachedSolvedLevel:
    """Coarse convergence level whose state has been spilled to disk."""

    summary: SolvedLevelSummary
    state_path: Path


@dataclass(frozen=True)
class FieldErrorMetric:
    """One normed error quantity and the matching reference norm.

    The convergence study uses the finest computed level as a proxy reference,
    not a manufactured exact solution. Every reported value therefore needs two
    pieces of context:

    - ``absolute``: the coarse-to-fine difference measured by direct physical
      quadrature on the fine mesh;
    - ``reference``: the physical quadrature norm of the finest-level field in
      that same metric.

    The relative value is derived from those two numbers. We keep the absolute
    norm as the primary quantity because it is the one used in the manuscript
    plots, while the relative quantity helps diagnose whether a visually large
    absolute error is simply tracking a very large reference field.
    """

    absolute: float
    reference: float

    @property
    def relative(self) -> float:
        if self.reference <= 0.0:
            return 0.0 if self.absolute == 0.0 else np.inf
        return self.absolute / self.reference


@dataclass(frozen=True)
class FieldErrorReport:
    """Structured coarse-to-fine error report for one convergence pair.

    This object is intentionally more explicit than the older ``dict[str, float]``
    return value because the convergence study has become a debugging tool, not
    just a plotting helper.

    Definitions used here:

    - Let ``q_h`` denote the primary memo unknowns
      ``(P_h, S_h, V_{G,h}, V_{S,h}, T_h)``.
    - Let ``w_h`` denote the wall-flux unknowns ``(U_{G,h}, U_{L,h})`` stored
      explicitly on the memo state.
    - Let the coarse field be evaluated pointwise on the fine quadrature mesh.
    - Let ``||.||_{L^2_h}`` denote the quadrature-based physical norm induced by
      the fine mesh for the corresponding field.

    Then every field error is of the form

    ``|| X_H - X_h ||_{L^2_h}``

    where ``X`` is one field of either ``q_h`` or ``w_h``.

    Important interpretation notes:

    - These are *reference-level* errors, not exact-solution errors.
    - ``U_G`` and ``U_L`` are measured with the same fine-quadrature workflow as
      the other fields, rather than through a separate transferred-coefficient
      norm.
    - This report is the canonical implementation of the convergence-study
      error definition and should be treated as a first-class analysis object.
    """

    q_fields: dict[str, FieldErrorMetric]
    w_fields: dict[str, FieldErrorMetric]
    q_total: FieldErrorMetric
    w_total: FieldErrorMetric

    def absolute_errors(self) -> dict[str, float]:
        result = {name: metric.absolute for name, metric in self.q_fields.items()}
        result.update({name: metric.absolute for name, metric in self.w_fields.items()})
        return result

    def flatten(self) -> dict[str, float]:
        flat: dict[str, float] = {
            "q_total_abs": self.q_total.absolute,
            "q_total_ref": self.q_total.reference,
            "q_total_rel": self.q_total.relative,
            "w_total_abs": self.w_total.absolute,
            "w_total_ref": self.w_total.reference,
            "w_total_rel": self.w_total.relative,
        }
        for name, metric in self.q_fields.items():
            flat[f"{name}_abs"] = metric.absolute
            flat[f"{name}_ref"] = metric.reference
            flat[f"{name}_rel"] = metric.relative
        for name, metric in self.w_fields.items():
            flat[f"{name}_abs"] = metric.absolute
            flat[f"{name}_ref"] = metric.reference
            flat[f"{name}_rel"] = metric.relative
        return flat


@dataclass(frozen=True)
class RuntimeRequest:
    implementation_backend: str = DEFAULT_IMPLEMENTATION_BACKEND
    linear_backend: str = DEFAULT_LINEAR_BACKEND
    iterative_preconditioner_preset: str = DEFAULT_ITERATIVE_PRECONDITIONER_PRESET
    iterative_q_pc_type: str | None = None
    iterative_w_pc_type: str | None = None
    factor_solver_type: str | None = None

    def petsc_options(self) -> dict[str, str]:
        if self.linear_backend == "iterative":
            return build_iterative_fieldsplit_petsc_options(
                preset=self.iterative_preconditioner_preset,
                q_pc_type=self.iterative_q_pc_type,
                w_pc_type=self.iterative_w_pc_type,
                factor_solver_type=self.factor_solver_type,
            )
        options: dict[str, str] = {}
        if self.factor_solver_type is not None:
            options["pc_factor_mat_solver_type"] = str(self.factor_solver_type)
        return options

    def resolved_iterative_q_pc_type(self) -> str | None:
        if self.linear_backend != "iterative":
            return None
        return str(self.petsc_options()["fieldsplit_0_pc_type"])

    def resolved_iterative_w_pc_type(self) -> str | None:
        if self.linear_backend != "iterative":
            return None
        return str(self.petsc_options()["fieldsplit_1_pc_type"])

    def metadata(self) -> dict[str, str | None]:
        return {
            "implementation_backend_requested": self.implementation_backend,
            "linear_backend_requested": self.linear_backend,
            "iterative_preconditioner_preset": (
                self.iterative_preconditioner_preset if self.linear_backend == "iterative" else None
            ),
            "iterative_fieldsplit_0_pc_type_requested": self.resolved_iterative_q_pc_type(),
            "iterative_fieldsplit_1_pc_type_requested": self.resolved_iterative_w_pc_type(),
            "pc_factor_mat_solver_type_requested": self.factor_solver_type,
        }


def _safe_token(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "."} else "_" for ch in value)


def _default_runtime_request() -> RuntimeRequest:
    return RuntimeRequest(
        implementation_backend=os.environ.get("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND", DEFAULT_IMPLEMENTATION_BACKEND)
        .strip()
        .lower(),
        linear_backend=os.environ.get("FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND", DEFAULT_LINEAR_BACKEND).strip().lower(),
    )


def _resolved_nu_fixed(*, policy: str, nu_fixed: float | None) -> float | None:
    resolved = resolve_solver_policy(policy, nu_fixed=nu_fixed)
    if resolved.name != EXACT_NEWTON_NU_ONLY_POLICY:
        return None
    return resolved.nu_fixed


def _solver_policy_suffix(*, policy: str, nu_fixed: float | None) -> str:
    return shared_solver_policy_suffix(policy=policy, nu_fixed=nu_fixed)


def _runtime_suffix(runtime_request: RuntimeRequest) -> str:
    parts: list[str] = []
    include_runtime = (
        runtime_request.implementation_backend != DEFAULT_IMPLEMENTATION_BACKEND
        or runtime_request.linear_backend != DEFAULT_LINEAR_BACKEND
    )
    if include_runtime:
        parts.append(f"impl={_safe_token(runtime_request.implementation_backend)}")
        parts.append(f"linear={_safe_token(runtime_request.linear_backend)}")
    if runtime_request.linear_backend == "iterative":
        if not any(part.startswith("linear=") for part in parts):
            parts.append(f"linear={_safe_token(runtime_request.linear_backend)}")
        parts.append(f"pc0={_safe_token(runtime_request.resolved_iterative_q_pc_type() or 'none')}")
        parts.append(f"pc1={_safe_token(runtime_request.resolved_iterative_w_pc_type() or 'none')}")
    if runtime_request.factor_solver_type is not None:
        parts.append(f"factor={_safe_token(runtime_request.factor_solver_type)}")
    return "" if not parts else "-" + "-".join(parts)


def _convergence_output_base(
    *,
    varphi: float,
    k: int,
    policy: str = DEFAULT_SOLVER_POLICY,
    nu_fixed: float | None = None,
    runtime_request: RuntimeRequest | None = None,
) -> Path:
    resolved_runtime_request = _default_runtime_request() if runtime_request is None else runtime_request
    suffix = _solver_policy_suffix(policy=policy, nu_fixed=nu_fixed)
    runtime_suffix = _runtime_suffix(resolved_runtime_request)
    return ensure_dir(SIMULATION_DIR) / f"output-flowcell-phi={varphi:0.2f}-k={k}-unstructured{suffix}{runtime_suffix}"


def _artifact_path(*, base: Path, suffix: str) -> Path:
    return base.with_name(f"{base.name}{suffix}")


def convergence_refinement_window(k: int) -> tuple[int, int]:
    if k >= 4:
        return 1, 4
    if k >= 3:
        return 1, 5
    return 0, 4


def _make_solver(
    *,
    N: int,
    k: int,
    refinement: int,
    varphi: float,
    params: MemoParameters,
    policy: str,
    nu_fixed: float | None,
    runtime_request: RuntimeRequest,
) -> MemoFlowCell:
    controls = _controls(
        residual_tol=1.0e-3,
        step_tol=1.0e-2,
        max_it=40,
        policy=policy,
        nu_fixed=nu_fixed,
    )
    return MemoFlowCell(
        N=N,
        d=max(k - 1, 0),
        varphi=varphi,
        num_refinements=refinement,
        controls=controls,
        implementation_backend=runtime_request.implementation_backend,
        linear_solver_backend=runtime_request.linear_backend,
        petsc_options=runtime_request.petsc_options(),
        **params.make_kwargs(),
    )


def _controls(
    *,
    residual_tol: float,
    step_tol: float,
    max_it: int,
    policy: str = DEFAULT_SOLVER_POLICY,
    nu_fixed: float | None = None,
) -> MemoIterationControls:
    resolved_policy = resolve_solver_policy(policy, nu_fixed=nu_fixed)
    if resolved_policy.parameter_update == "auto":
        return MemoIterationControls(
            parameter_update="auto",
            sigma_theta=THEORY_GUIDED_SIGMA_THETA,
            rho=THEORY_GUIDED_RHO,
            theta_initial=THEORY_GUIDED_THETA_INITIAL,
            theta_increment=THEORY_GUIDED_THETA_INCREMENT,
            mu_min=THEORY_GUIDED_MU_MIN,
            nu_min=THEORY_GUIDED_NU_MIN,
            min_alpha=THEORY_GUIDED_MIN_ALPHA,
            residual_tol=residual_tol,
            step_tol=step_tol,
            termination_criterion="residual_and_step",
            max_it=max_it,
            line_search_beta=0.25,
            armijo=0.0,
        )
    return MemoIterationControls(
        parameter_update=resolved_policy.parameter_update,
        theta_fixed=resolved_policy.theta_fixed,
        mu_fixed=resolved_policy.mu_fixed,
        nu_fixed=resolved_policy.nu_fixed,
        residual_tol=residual_tol,
        step_tol=step_tol,
        termination_criterion="residual_and_step",
        max_it=max_it,
        line_search_beta=0.25,
        armijo=0.0,
        min_alpha=THEORY_GUIDED_MIN_ALPHA,
    )


def _transfer_to_reference(
    coarse_solver: MemoFlowCell,
    coarse_state: MemoState,
    fine_solver: MemoFlowCell,
) -> MemoState:
    return fine_solver.validation_backend.transfer_state_exact_from(
        coarse_solver.validation_backend,
        coarse_state,
    )


def _q_block_norm(ref_solver, field_name: str, diff: np.ndarray) -> float:
    q_layout = ref_solver.q_layout
    layout = {
        "P": q_layout.P,
        "S": q_layout.S,
        "V_G": q_layout.V_G,
        "V_S": q_layout.V_S,
        "T": q_layout.T,
    }[field_name]
    mass = ref_solver.M_q[layout, layout]
    return float(np.sqrt(max(diff @ mass @ diff, 0.0)))


def _q_block_reference_norm(ref_solver, field_name: str, values: np.ndarray) -> float:
    return _q_block_norm(ref_solver, field_name, values)


def _w_block_norm(ref_solver, field_name: str, diff: np.ndarray) -> float:
    w_layout = ref_solver.w_layout
    layout = {
        "U_G": w_layout.U_G,
        "U_L": w_layout.U_L,
    }[field_name]
    mass = ref_solver.M_w[layout, layout]
    return float(np.sqrt(max(diff @ mass @ diff, 0.0)))


def _w_block_reference_norm(ref_solver, field_name: str, values: np.ndarray) -> float:
    return _w_block_norm(ref_solver, field_name, values)


def _reference_triangle_points(vertices: np.ndarray, reference_points: np.ndarray) -> np.ndarray:
    xi = reference_points[:, 0]
    eta = reference_points[:, 1]
    return (
        (1.0 - xi - eta)[:, None] * vertices[0]
        + xi[:, None] * vertices[1]
        + eta[:, None] * vertices[2]
    )


def _solver_backend(solver: MemoFlowCell):
    return solver.validation_backend if hasattr(solver, "validation_backend") else solver


def _sample_scalar_field(backend, coeffs: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.asarray([backend.evaluate_scalar_field(coeffs, point) for point in points], dtype=float)


def _sample_vector_dg_field(backend, coeffs: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.asarray([backend.evaluate_vector_dg_field(coeffs, point) for point in points], dtype=float)


def _sample_rt_field(backend, coeffs: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.asarray([backend.evaluate_rt_field(coeffs, point) for point in points], dtype=float)


def _sample_wall_rt_field(backend, coeffs: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.asarray([backend.evaluate_wall_rt_field(coeffs, point) for point in points], dtype=float)


def _sample_trace_field(backend, coeffs: np.ndarray, x_coords: np.ndarray) -> np.ndarray:
    return np.asarray([backend.evaluate_trace_field(coeffs, float(x_coord)) for x_coord in x_coords], dtype=float)


def _quadrature_l2_squares(
    weights: np.ndarray,
    coarse_values: np.ndarray,
    fine_values: np.ndarray,
) -> tuple[float, float]:
    diff = np.asarray(coarse_values, dtype=float) - np.asarray(fine_values, dtype=float)
    reference = np.asarray(fine_values, dtype=float)
    if diff.ndim == 1:
        absolute_sq = float(np.sum(weights * diff**2))
        reference_sq = float(np.sum(weights * reference**2))
    else:
        absolute_sq = float(np.sum(weights * np.sum(diff**2, axis=1)))
        reference_sq = float(np.sum(weights * np.sum(reference**2, axis=1)))
    return absolute_sq, reference_sq


def _metric_from_squares(absolute_sq: float, reference_sq: float) -> FieldErrorMetric:
    return FieldErrorMetric(
        absolute=float(np.sqrt(max(absolute_sq, 0.0))),
        reference=float(np.sqrt(max(reference_sq, 0.0))),
    )


def _volume_field_metric(
    coarse_backend,
    coarse_values: np.ndarray,
    fine_backend,
    fine_values: np.ndarray,
    sampler,
) -> FieldErrorMetric:
    absolute_sq = 0.0
    reference_sq = 0.0
    for data in fine_backend.cell_data:
        points = _reference_triangle_points(data.vertices, fine_backend.volume_points)
        coarse_samples = sampler(coarse_backend, coarse_values, points)
        fine_samples = sampler(fine_backend, fine_values, points)
        field_absolute_sq, field_reference_sq = _quadrature_l2_squares(
            data.volume_weights,
            coarse_samples,
            fine_samples,
        )
        absolute_sq += field_absolute_sq
        reference_sq += field_reference_sq
    return _metric_from_squares(absolute_sq, reference_sq)


def _trace_field_metric(
    coarse_backend,
    coarse_values: np.ndarray,
    fine_backend,
    fine_values: np.ndarray,
) -> FieldErrorMetric:
    absolute_sq = 0.0
    reference_sq = 0.0
    for edge in fine_backend.mesh.outlet_edges:
        v0, v1 = fine_backend.mesh.coordinates[fine_backend.mesh.edges[edge]]
        x_coords = v0[0] + (v1[0] - v0[0]) * fine_backend.trace_points[:, 0]
        edge_length = float(np.linalg.norm(v1 - v0))
        weights = edge_length * fine_backend.trace_weights_ref
        coarse_samples = _sample_trace_field(coarse_backend, coarse_values, x_coords)
        fine_samples = _sample_trace_field(fine_backend, fine_values, x_coords)
        field_absolute_sq, field_reference_sq = _quadrature_l2_squares(
            weights,
            coarse_samples,
            fine_samples,
        )
        absolute_sq += field_absolute_sq
        reference_sq += field_reference_sq
    return _metric_from_squares(absolute_sq, reference_sq)


def _field_errors(
    coarse_solver: MemoFlowCell,
    coarse_state: MemoState,
    fine_solver: MemoFlowCell,
    fine_state: MemoState,
) -> FieldErrorReport:
    """Compute the canonical coarse-to-fine error report for one study pair.

    The convergence study does *not* compare against a manufactured exact
    solution. Instead, it solves a sequence of meshes and uses the finest
    available level as a proxy reference. This helper mirrors the legacy 1D
    workflow: evaluate the coarse and fine discrete fields directly on the fine
    quadrature mesh and integrate the physical ``L^2`` error field by field.

    Returns:
        ``FieldErrorReport`` with absolute and relative metrics for each field,
        plus aggregate ``q`` and ``w`` norms.
    """

    coarse_backend = _solver_backend(coarse_solver)
    fine_backend = _solver_backend(fine_solver)
    q_fields = {
        "P": _volume_field_metric(coarse_backend, coarse_state.P, fine_backend, fine_state.P, _sample_scalar_field),
        "S": _volume_field_metric(coarse_backend, coarse_state.S, fine_backend, fine_state.S, _sample_scalar_field),
        "V_G": _volume_field_metric(coarse_backend, coarse_state.V_G, fine_backend, fine_state.V_G, _sample_rt_field),
        "V_S": _volume_field_metric(coarse_backend, coarse_state.V_S, fine_backend, fine_state.V_S, _sample_vector_dg_field),
        "T": _trace_field_metric(coarse_backend, coarse_state.T, fine_backend, fine_state.T),
    }
    w_fields = {
        "U_G": _volume_field_metric(coarse_backend, coarse_state.U_G, fine_backend, fine_state.U_G, _sample_wall_rt_field),
        "U_L": _volume_field_metric(coarse_backend, coarse_state.U_L, fine_backend, fine_state.U_L, _sample_wall_rt_field),
    }
    q_absolute_sq = sum(metric.absolute**2 for metric in q_fields.values())
    q_reference_sq = sum(metric.reference**2 for metric in q_fields.values())
    w_absolute_sq = sum(metric.absolute**2 for metric in w_fields.values())
    w_reference_sq = sum(metric.reference**2 for metric in w_fields.values())

    return FieldErrorReport(
        q_fields=q_fields,
        w_fields=w_fields,
        q_total=_metric_from_squares(q_absolute_sq, q_reference_sq),
        w_total=_metric_from_squares(w_absolute_sq, w_reference_sq),
    )


def _blended_initial_states(solver: MemoFlowCell, transferred_state: MemoState | None) -> list[tuple[str, MemoState]]:
    backend = solver.validation_backend
    default_state = solver.make_initial_state()
    candidates = [("default", default_state)]
    if transferred_state is None:
        return candidates

    transferred_q = backend.vector_from_state(transferred_state)
    default_q = backend.vector_from_state(default_state)
    candidates.insert(0, ("transferred", transferred_state))
    for alpha in (0.5, 0.25, 0.125):
        blended_q = default_q + alpha * (transferred_q - default_q)
        candidates.append((f"transferred_blend_{alpha:0.3f}", backend.state_from_q_vector(blended_q)))
    return candidates


def _solve_level_state(
    solver: MemoFlowCell,
    transferred_state: MemoState | None,
) -> tuple[MemoState, dict[str, float]]:
    def _solve_with_retries() -> MemoState:
        last_error: RuntimeError | None = None
        for label, initial_state in _blended_initial_states(solver, transferred_state):
            try:
                if label != "default":
                    print(f"  trying initial state: {label}")
                return solver.solve(initial_state=initial_state)
            except RuntimeError as exc:
                last_error = exc
                print(f"  initial state {label} failed: {exc}")
        assert last_error is not None
        raise last_error

    state, performance = measure_call(_solve_with_retries)
    return state, performance.as_dict()


def _save_state(path: Path, state: MemoState) -> None:
    np.savez(
        path,
        P=state.P,
        S=state.S,
        V_G=state.V_G,
        V_S=state.V_S,
        T=state.T,
        U_G=state.U_G,
        U_L=state.U_L,
    )


def _load_state(path: Path) -> MemoState:
    with np.load(path) as data:
        return MemoState(
            P=np.array(data["P"], copy=True),
            S=np.array(data["S"], copy=True),
            V_G=np.array(data["V_G"], copy=True),
            V_S=np.array(data["V_S"], copy=True),
            T=np.array(data["T"], copy=True),
            U_G=np.array(data["U_G"], copy=True),
            U_L=np.array(data["U_L"], copy=True),
        )


def solve_levels(
    *,
    N: int,
    k: int,
    varphi: float,
    num_refinements_min: int,
    num_refinements_max: int,
    policy: str = DEFAULT_SOLVER_POLICY,
    nu_fixed: float | None = None,
    runtime_request: RuntimeRequest | None = None,
) -> list[SolvedLevel]:
    resolved_runtime_request = _default_runtime_request() if runtime_request is None else runtime_request
    params = MemoParameters()
    params.scale()
    solved_levels: list[SolvedLevel] = []
    previous_level: SolvedLevel | None = None

    for refinement in range(num_refinements_min, num_refinements_max + 1):
        print(f"Solving memo convergence level k={k}, refinement={refinement}")
        solver = _make_solver(
            N=N,
            k=k,
            refinement=refinement,
            varphi=varphi,
            params=params,
            policy=policy,
            nu_fixed=nu_fixed,
            runtime_request=resolved_runtime_request,
        )
        solver.assemble()
        if refinement == num_refinements_min:
            solver.print_dimensionless_parameters()
        transferred_state = None
        if previous_level is not None:
            transferred_state = solver.transfer_state_from(previous_level.solver, previous_level.state)
        state, performance_diagnostics = _solve_level_state(solver, transferred_state)
        previous_level = SolvedLevel(
            refinement=refinement,
            solver=solver,
            state=state,
            performance_diagnostics=performance_diagnostics,
        )
        solved_levels.append(previous_level)

    return solved_levels


def _normalized_linearization_label(label: object) -> object:
    if label == "gateaux_fallback":
        return "full_newton"
    if label == "memo":
        return "memo_fallback"
    return label


def _used_full_newton_flag(payload: dict[str, float | int | str | bool | None]) -> bool:
    return bool(payload.get("used_full_newton", payload.get("fallback_to_full_newton", False)))


def _used_memo_fallback_flag(payload: dict[str, float | int | str | bool | None]) -> bool:
    return bool(payload.get("used_memo_fallback", payload.get("fallback_to_memo", False)))


def _freeze_solved_level(solved: SolvedLevel) -> SolvedLevelSummary:
    diagnostics = solved.solver.solver_diagnostics(solved.state)
    if not isinstance(diagnostics, dict):
        observables = diagnostics.outlet_observables
        used_full_newton = diagnostics.used_full_newton
        used_memo_fallback = diagnostics.used_memo_fallback
        diagnostics_dict: dict[str, float | int | str | bool | None] = {
            "controls": diagnostics.controls,
            "outlet_observables": observables,
            "final_residual": diagnostics.final_residual,
            "used_full_newton": used_full_newton,
            "used_memo_fallback": used_memo_fallback,
            "fallback_to_full_newton": used_full_newton,
            "fallback_to_memo": used_memo_fallback,
            "termination_reason": solved.solver.iteration_history[-1].get("stop_reason")
            if solved.solver.iteration_history
            else None,
        }
    else:
        diagnostics_dict = dict(diagnostics)
    diagnostics_dict.update(solved.performance_diagnostics)
    return SolvedLevelSummary(
        refinement=solved.refinement,
        h=solved.solver.h,
        num_dofs=solved.solver.num_dofs,
        diagnostics=diagnostics_dict,
        iteration_history=tuple(dict(entry) for entry in solved.solver.iteration_history),
        adaptive_iteration_history=tuple(dict(entry) for entry in solved.solver.adaptive_iteration_history),
    )


def _cache_solved_level(solved: SolvedLevel, cache_dir: Path) -> CachedSolvedLevel:
    summary = _freeze_solved_level(solved)
    state_path = cache_dir / f"state-r{solved.refinement}.npz"
    _save_state(state_path, solved.state)
    return CachedSolvedLevel(summary=summary, state_path=state_path)


def _policy_metadata(*, policy: str) -> dict[str, str]:
    return {
        "policy_name": policy,
        "solver_policy_requested": policy,
    }


def _parameter_update_requested(*, policy: str) -> str:
    return resolve_solver_policy(policy).parameter_update


def _control_columns(
    *,
    policy: str,
    controls,
    final: dict[str, float | int | str | bool | None],
) -> dict[str, float | str]:
    theta_requested = final.get("theta_requested", controls.theta)
    mu_requested = final.get("mu_requested", final.get("mu", controls.mu))
    nu_requested = final.get("nu_requested", final.get("nu", controls.nu))
    return {
        "parameter_update_requested": _parameter_update_requested(policy=policy),
        "parameter_update_applied": _parameter_update_requested(policy=policy),
        "theta_requested": float(theta_requested),
        "mu_requested": float(mu_requested),
        "nu_requested": float(nu_requested),
        "theta_applied": float(controls.theta),
        "mu_applied": float(controls.mu),
        "nu_applied": float(controls.nu),
    }


def _diagnostic_summary_rows(
    solved_levels: list[SolvedLevelSummary | SolvedLevel],
    *,
    runtime_request: RuntimeRequest,
    policy: str,
) -> list[dict[str, float | int | str | bool | None]]:
    rows: list[dict[str, float | int | str | bool | None]] = []
    runtime_metadata = runtime_request.metadata()
    policy_metadata = _policy_metadata(policy=policy)
    for solved in solved_levels:
        if isinstance(solved, SolvedLevelSummary):
            diagnostics = solved.diagnostics
            performance = solved.diagnostics
            final = solved.iteration_history[-1] if solved.iteration_history else {}
            refinement = solved.refinement
            h_min = solved.h
            num_dofs = solved.num_dofs
            iteration_count = len(solved.iteration_history)
            adaptive_iteration_count = len(solved.adaptive_iteration_history)
        else:
            diagnostics = solved.solver.solver_diagnostics(solved.state)
            performance = solved.performance_diagnostics
            final = solved.solver.iteration_history[-1] if solved.solver.iteration_history else {}
            refinement = solved.refinement
            h_min = solved.solver.h
            num_dofs = solved.solver.num_dofs
            iteration_count = len(solved.solver.iteration_history)
            adaptive_iteration_count = len(solved.solver.adaptive_iteration_history)
        if isinstance(diagnostics, dict):
            controls = diagnostics["controls"]
            observables = diagnostics["outlet_observables"]
            final_residual = diagnostics["final_residual"]
            used_full_newton = _used_full_newton_flag(diagnostics)
            used_memo_fallback = _used_memo_fallback_flag(diagnostics)
            termination_reason = diagnostics.get("termination_reason")
        else:
            controls = diagnostics.controls
            observables = diagnostics.outlet_observables
            final_residual = diagnostics.final_residual
            used_full_newton = diagnostics.used_full_newton
            used_memo_fallback = diagnostics.used_memo_fallback
            termination_reason = final.get("stop_reason")
        rows.append(
            {
                **runtime_metadata,
                **policy_metadata,
                "refinement": refinement,
                "h-min": h_min,
                "Nv": num_dofs,
                "iteration_count": iteration_count,
                "adaptive_iteration_count": adaptive_iteration_count,
                "wall_clock_seconds": performance.get("wall_clock_seconds"),
                "resident_memory_mb": performance.get("resident_memory_mb"),
                "resident_memory_delta_mb": performance.get("resident_memory_delta_mb"),
                "memory_peak_proxy_mb": performance.get("memory_peak_proxy_mb"),
                "final_residual": final_residual,
                "termination_criterion": final.get("termination_criterion"),
                "termination_reason": termination_reason,
                "used_full_newton": used_full_newton,
                "used_memo_fallback": used_memo_fallback,
                "fallback_to_full_newton": used_full_newton,
                "fallback_to_memo": used_memo_fallback,
                "theta": controls.theta,
                "mu": controls.mu,
                "nu": controls.nu,
                **_control_columns(policy=policy, controls=controls, final=final),
                "final_linearization": _normalized_linearization_label(final.get("linearization")),
                "final_linear_backend_used": final.get("linear_backend_used"),
                "final_linear_factor_solver_used": final.get("linear_factor_solver_used"),
                "final_linear_ksp_reason_name": final.get("linear_ksp_reason_name"),
                "final_linear_ksp_iterations": final.get("linear_ksp_iterations"),
                "final_linear_iterative_strategy": final.get("linear_iterative_strategy"),
                "final_linear_fieldsplit_layout": final.get("linear_fieldsplit_layout"),
                "final_linear_preconditioner_diagonal_shift": final.get("linear_preconditioner_diagonal_shift"),
                "final_linear_solve_retry_used": final.get("linear_solve_retry_used"),
                "final_alpha": final.get("alpha"),
                "final_rejections": final.get("rejections"),
                "final_step_norm": final.get("step_norm"),
                "residual_converged": final.get("residual_converged"),
                "step_converged": final.get("step_converged"),
                "ug_out": observables.ug_out,
                "ul_out": observables.ul_out,
                "s_out": observables.s_out,
                "eg_mixed": observables.eg_mixed,
                "el_mixed": observables.el_mixed,
                "eg_mixed_bot": observables.eg_mixed_bot,
            }
        )
    return rows


def _diagnostic_iteration_rows(
    solved_levels: list[SolvedLevelSummary | SolvedLevel],
    *,
    runtime_request: RuntimeRequest,
    policy: str,
) -> list[dict[str, float | int | str | bool | None]]:
    rows: list[dict[str, float | int | str | bool | None]] = []
    runtime_metadata = runtime_request.metadata()
    policy_metadata = _policy_metadata(policy=policy)
    for solved in solved_levels:
        if isinstance(solved, SolvedLevelSummary):
            refinement = solved.refinement
            h_min = solved.h
            num_dofs = solved.num_dofs
            iteration_history = solved.iteration_history
        else:
            refinement = solved.refinement
            h_min = solved.solver.h
            num_dofs = solved.solver.num_dofs
            iteration_history = solved.solver.iteration_history
        for entry in iteration_history:
            rows.append(
                {
                    **runtime_metadata,
                    **policy_metadata,
                    "refinement": refinement,
                    "h-min": h_min,
                    "Nv": num_dofs,
                    "iteration": entry.get("iteration"),
                    "linearization": _normalized_linearization_label(entry.get("linearization")),
                    "theta": entry.get("theta"),
                    "mu": entry.get("mu"),
                    "nu": entry.get("nu"),
                    "parameter_update_requested": _parameter_update_requested(policy=policy),
                    "parameter_update_applied": _parameter_update_requested(policy=policy),
                    "theta_requested": entry.get("theta_requested", entry.get("theta")),
                    "mu_requested": entry.get("mu_requested", entry.get("mu")),
                    "nu_requested": entry.get("nu_requested", entry.get("nu")),
                    "theta_applied": entry.get("theta"),
                    "mu_applied": entry.get("mu"),
                    "nu_applied": entry.get("nu"),
                    "alpha": entry.get("alpha"),
                    "fnorm_before": entry.get("fnorm_before"),
                    "fnorm_after": entry.get("fnorm_after"),
                    "step_norm": entry.get("step_norm"),
                    "rejections": entry.get("rejections"),
                    "armijo_satisfied": entry.get("armijo_satisfied"),
                    "residual_converged": entry.get("residual_converged"),
                    "step_converged": entry.get("step_converged"),
                    "stop_reason": entry.get("stop_reason"),
                    "linear_backend_used": entry.get("linear_backend_used"),
                    "linear_factor_solver_used": entry.get("linear_factor_solver_used"),
                    "linear_ksp_reason_name": entry.get("linear_ksp_reason_name"),
                    "linear_ksp_iterations": entry.get("linear_ksp_iterations"),
                    "linear_iterative_strategy": entry.get("linear_iterative_strategy"),
                    "linear_fieldsplit_layout": entry.get("linear_fieldsplit_layout"),
                    "linear_preconditioner_diagonal_shift": entry.get("linear_preconditioner_diagonal_shift"),
                    "linear_solve_retry_used": entry.get("linear_solve_retry_used"),
                }
            )
    return rows


def _field_error_rows(
    *,
    reference: SolvedLevelSummary | SolvedLevel,
    reports: list[tuple[SolvedLevelSummary | SolvedLevel, FieldErrorReport]],
    policy: str,
) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    reference_h = reference.h if isinstance(reference, SolvedLevelSummary) else reference.solver.h
    reference_n = reference.num_dofs if isinstance(reference, SolvedLevelSummary) else reference.solver.num_dofs
    policy_metadata = _policy_metadata(policy=policy)
    for solved, report in reports:
        solved_h = solved.h if isinstance(solved, SolvedLevelSummary) else solved.solver.h
        solved_n = solved.num_dofs if isinstance(solved, SolvedLevelSummary) else solved.solver.num_dofs
        if isinstance(solved, SolvedLevelSummary):
            final = solved.iteration_history[-1] if solved.iteration_history else {}
            controls = solved.diagnostics["controls"]
        else:
            final = solved.solver.iteration_history[-1] if solved.solver.iteration_history else {}
            diagnostics = solved.solver.solver_diagnostics(solved.state)
            controls = diagnostics["controls"] if isinstance(diagnostics, dict) else diagnostics.controls
        row: dict[str, float | int] = {
            **policy_metadata,
            "refinement": solved.refinement,
            "h-min": solved_h,
            "Nv": solved_n,
            "reference_refinement": reference.refinement,
            "reference_h-min": reference_h,
            "reference_Nv": reference_n,
            **_control_columns(policy=policy, controls=controls, final=final),
        }
        row.update(report.flatten())
        rows.append(row)
    return rows


def _write_diagnostics_sidecars(
    *,
    base_path: Path,
    solved_levels: list[SolvedLevelSummary | SolvedLevel],
    runtime_request: RuntimeRequest,
    policy: str,
) -> tuple[str, str]:
    summary_file = _artifact_path(base=base_path, suffix=DIAGNOSTICS_SUFFIX)
    iteration_file = _artifact_path(base=base_path, suffix=ITERATION_HISTORY_SUFFIX)

    summary_rows = _diagnostic_summary_rows(solved_levels, runtime_request=runtime_request, policy=policy)
    iteration_rows = _diagnostic_iteration_rows(solved_levels, runtime_request=runtime_request, policy=policy)

    summary_header = [
        "implementation_backend_requested",
        "linear_backend_requested",
        "iterative_preconditioner_preset",
        "iterative_fieldsplit_0_pc_type_requested",
        "iterative_fieldsplit_1_pc_type_requested",
        "pc_factor_mat_solver_type_requested",
        "policy_name",
        "solver_policy_requested",
        "refinement",
        "h-min",
        "Nv",
        "iteration_count",
        "adaptive_iteration_count",
        "wall_clock_seconds",
        "resident_memory_mb",
        "resident_memory_delta_mb",
        "memory_peak_proxy_mb",
        "final_residual",
        "termination_criterion",
        "termination_reason",
        "used_full_newton",
        "used_memo_fallback",
        "fallback_to_full_newton",
        "fallback_to_memo",
        "theta",
        "parameter_update_requested",
        "parameter_update_applied",
        "theta_requested",
        "mu_requested",
        "nu_requested",
        "theta_applied",
        "mu_applied",
        "nu_applied",
        "mu",
        "nu",
        "final_linearization",
        "final_linear_backend_used",
        "final_linear_factor_solver_used",
        "final_linear_ksp_reason_name",
        "final_linear_ksp_iterations",
        "final_linear_iterative_strategy",
        "final_linear_fieldsplit_layout",
        "final_linear_preconditioner_diagonal_shift",
        "final_linear_solve_retry_used",
        "final_alpha",
        "final_rejections",
        "final_step_norm",
        "residual_converged",
        "step_converged",
        "ug_out",
        "ul_out",
        "s_out",
        "eg_mixed",
        "el_mixed",
        "eg_mixed_bot",
    ]
    with summary_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_header)
        writer.writeheader()
        writer.writerows(summary_rows)

    iteration_header = [
        "implementation_backend_requested",
        "linear_backend_requested",
        "iterative_preconditioner_preset",
        "iterative_fieldsplit_0_pc_type_requested",
        "iterative_fieldsplit_1_pc_type_requested",
        "pc_factor_mat_solver_type_requested",
        "policy_name",
        "solver_policy_requested",
        "refinement",
        "h-min",
        "Nv",
        "iteration",
        "linearization",
        "theta",
        "parameter_update_requested",
        "parameter_update_applied",
        "theta_requested",
        "mu_requested",
        "nu_requested",
        "theta_applied",
        "mu_applied",
        "nu_applied",
        "mu",
        "nu",
        "alpha",
        "fnorm_before",
        "fnorm_after",
        "step_norm",
        "rejections",
        "armijo_satisfied",
        "residual_converged",
        "step_converged",
        "stop_reason",
        "linear_backend_used",
        "linear_factor_solver_used",
        "linear_ksp_reason_name",
        "linear_ksp_iterations",
        "linear_iterative_strategy",
        "linear_fieldsplit_layout",
        "linear_preconditioner_diagonal_shift",
        "linear_solve_retry_used",
    ]
    with iteration_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=iteration_header)
        writer.writeheader()
        writer.writerows(iteration_rows)

    return str(summary_file), str(iteration_file)


def _write_field_error_sidecar(
    *,
    base_path: Path,
    reference: SolvedLevelSummary | SolvedLevel,
    reports: list[tuple[SolvedLevelSummary | SolvedLevel, FieldErrorReport]],
    policy: str,
) -> str:
    file_name = _artifact_path(base=base_path, suffix=FIELD_ERRORS_SUFFIX)
    rows = _field_error_rows(reference=reference, reports=reports, policy=policy)
    header = [
        "policy_name",
        "solver_policy_requested",
        "refinement",
        "h-min",
        "Nv",
        "reference_refinement",
        "reference_h-min",
        "reference_Nv",
        "parameter_update_requested",
        "parameter_update_applied",
        "theta_requested",
        "mu_requested",
        "nu_requested",
        "theta_applied",
        "mu_applied",
        "nu_applied",
        "q_total_abs",
        "q_total_ref",
        "q_total_rel",
        "w_total_abs",
        "w_total_ref",
        "w_total_rel",
        "P_abs",
        "P_ref",
        "P_rel",
        "S_abs",
        "S_ref",
        "S_rel",
        "V_G_abs",
        "V_G_ref",
        "V_G_rel",
        "V_S_abs",
        "V_S_ref",
        "V_S_rel",
        "T_abs",
        "T_ref",
        "T_rel",
        "U_G_abs",
        "U_G_ref",
        "U_G_rel",
        "U_L_abs",
        "U_L_ref",
        "U_L_rel",
    ]
    with file_name.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    return str(file_name)


def _optional_float(value) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(result):
        return None
    return result


def _level_diagnostics_dict(level: SolvedLevelSummary | SolvedLevel) -> dict[str, float | int | str | bool | None]:
    if isinstance(level, SolvedLevelSummary):
        return level.diagnostics
    diagnostics = level.solver.solver_diagnostics(level.state)
    return diagnostics if isinstance(diagnostics, dict) else diagnostics.__dict__


def _level_iteration_history(level: SolvedLevelSummary | SolvedLevel) -> tuple[dict[str, float | int | str | bool | None], ...]:
    if isinstance(level, SolvedLevelSummary):
        return level.iteration_history
    return tuple(level.solver.iteration_history)


def _final_iteration(level: SolvedLevelSummary | SolvedLevel) -> dict[str, float | int | str | bool | None]:
    history = _level_iteration_history(level)
    return dict(history[-1]) if history else {}


def _controls_payload(controls, *, parameter_update: str) -> dict[str, float | str]:
    return {
        "parameter_update": parameter_update,
        "theta": float(controls.theta),
        "mu": float(controls.mu),
        "nu": float(controls.nu),
    }


def _factor_solver_or_preconditioner_summary(
    *,
    runtime_request: RuntimeRequest,
    solved_levels: list[SolvedLevelSummary | SolvedLevel],
) -> str:
    if runtime_request.linear_backend == "iterative":
        return compact_json(
            {
                "preset": runtime_request.iterative_preconditioner_preset,
                "fieldsplit_0_pc_type": runtime_request.resolved_iterative_q_pc_type(),
                "fieldsplit_1_pc_type": runtime_request.resolved_iterative_w_pc_type(),
                "factor_solver_type": runtime_request.factor_solver_type,
            }
        )
    factor_solvers = sorted(
        {
            str(_final_iteration(level).get("linear_factor_solver_used"))
            for level in solved_levels
            if _final_iteration(level).get("linear_factor_solver_used") not in (None, "")
        }
    )
    return compact_json(
        {
            "requested_factor_solver_type": runtime_request.factor_solver_type,
            "applied_factor_solvers": factor_solvers,
        }
    )


def _krylov_reason_and_iterations_summary(
    solved_levels: list[SolvedLevelSummary | SolvedLevel],
) -> str:
    payload: list[dict[str, float | int | str | bool | None]] = []
    for level in solved_levels:
        final = _final_iteration(level)
        payload.append(
            {
                "refinement": level.refinement,
                "reason": final.get("linear_ksp_reason_name"),
                "iterations": final.get("linear_ksp_iterations"),
            }
        )
    return compact_json(payload)


def _physical_acceptance_summary(
    *,
    reference: SolvedLevelSummary | SolvedLevel,
    reports: list[tuple[SolvedLevelSummary | SolvedLevel, FieldErrorReport]],
) -> str:
    q_total_rel = [report.q_total.relative for _, report in reports]
    w_total_rel = [report.w_total.relative for _, report in reports]
    return compact_json(
        {
            "reference_refinement": reference.refinement,
            "num_compared_levels": len(reports),
            "single_level_run": len(reports) == 0,
            "all_field_errors_finite": all(
                np.isfinite(metric)
                for metric in (
                    q_total_rel
                    + w_total_rel
                    + [metric.relative for _, report in reports for metric in report.q_fields.values()]
                    + [metric.relative for _, report in reports for metric in report.w_fields.values()]
                )
            ),
            "max_q_total_rel": max(q_total_rel) if q_total_rel else None,
            "max_w_total_rel": max(w_total_rel) if w_total_rel else None,
        }
    )


def _write_scorecard_sidecar(
    *,
    base_path: Path,
    reference: SolvedLevelSummary | SolvedLevel,
    solved_levels: list[SolvedLevelSummary | SolvedLevel],
    reports: list[tuple[SolvedLevelSummary | SolvedLevel, FieldErrorReport]],
    runtime_request: RuntimeRequest,
    policy: str,
    nu_fixed: float | None,
    k: int,
    varphi: float,
    refinement_min: int,
    refinement_max: int,
    converged: bool = True,
    failure_class: str = "",
    recommendation: str = "pending Gate 3d",
) -> str:
    resolved_policy = resolve_solver_policy(policy, nu_fixed=nu_fixed)
    finest = max(solved_levels, key=lambda level: level.refinement)
    finest_diagnostics = _level_diagnostics_dict(finest)
    finest_controls = finest_diagnostics["controls"]
    finest_final = _final_iteration(finest)
    all_iterations = [entry for level in solved_levels for entry in _level_iteration_history(level)]
    margin_summary = summarize_margin_diagnostics(all_iterations if all_iterations else [finest_diagnostics])
    nk_summary = summarize_nk_diagnostics(_level_iteration_history(finest))
    wall_clock_values = [
        _optional_float(_level_diagnostics_dict(level).get("wall_clock_seconds"))
        for level in solved_levels
    ]
    memory_values = [
        _optional_float(_level_diagnostics_dict(level).get("memory_peak_proxy_mb"))
        for level in solved_levels
    ]
    row = {
        "policy_name": resolved_policy.name,
        "problem_suite": "unstructured-flow-cell",
        "k": k,
        "varphi": varphi,
        "refinement_min": refinement_min,
        "refinement_max": refinement_max,
        "num_levels": len(solved_levels),
        "requested_controls": compact_json(resolved_policy.requested_controls()),
        "applied_controls_final": compact_json(
            _controls_payload(finest_controls, parameter_update=_parameter_update_requested(policy=policy))
        ),
        "converged": converged,
        "accepted_nonlinear_iterations": sum(len(_level_iteration_history(level)) for level in solved_levels),
        "line_search_rejections": sum(
            int(entry.get("rejections", 0) or 0)
            for level in solved_levels
            for entry in _level_iteration_history(level)
        ),
        "final_residual": finest_diagnostics.get("final_residual"),
        "used_full_newton": any(bool(_level_diagnostics_dict(level).get("used_full_newton")) for level in solved_levels),
        "used_memo_fallback": any(bool(_level_diagnostics_dict(level).get("used_memo_fallback")) for level in solved_levels),
        "linear_backend": runtime_request.linear_backend,
        "factor_solver_or_preconditioner": _factor_solver_or_preconditioner_summary(
            runtime_request=runtime_request,
            solved_levels=solved_levels,
        ),
        "krylov_reason_and_iterations": _krylov_reason_and_iterations_summary(solved_levels),
        "linear_retry_used": any(
            bool(entry.get("linear_solve_retry_used"))
            for level in solved_levels
            for entry in _level_iteration_history(level)
        ),
        "wall_clock_seconds": sum(value for value in wall_clock_values if value is not None),
        "memory_peak_proxy": max((value for value in memory_values if value is not None), default=None),
        "min_delta_G": margin_summary["min_delta_G"],
        "min_delta_tilde_S_nu": margin_summary["min_delta_tilde_S_nu"],
        "margins_all_positive": margin_summary["margins_all_positive"],
        "hypothesis_verifiable": margin_summary["hypothesis_verifiable"],
        "residual_contraction_ratios": nk_summary["residual_contraction_ratios"],
        "observed_convergence_order": nk_summary["observed_convergence_order"],
        "nk_convergence_observed": nk_summary["nk_convergence_observed"],
        "nk_story_viable": bool(margin_summary["hypothesis_verifiable"] and nk_summary["linear_contraction_observed"]),
        "manufactured_or_physical_acceptance_summary": _physical_acceptance_summary(
            reference=reference,
            reports=reports,
        ),
        "failure_class": failure_class,
        "recommendation": recommendation,
        "implementation_backend_requested": runtime_request.implementation_backend,
        "solver_policy_requested": policy,
        "final_linearization": _normalized_linearization_label(finest_final.get("linearization")),
    }
    scorecard_path = _artifact_path(base=base_path, suffix=SCORECARD_SUFFIX)
    with scorecard_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [*COMMON_SCORECARD_COLUMNS]
        fieldnames.extend(key for key in row.keys() if key not in fieldnames)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)
    return str(scorecard_path)


def write_convergence_csv(
    *,
    N: int,
    k: int,
    varphi: float,
    num_refinements_min: int | None = None,
    num_refinements_max: int | None = None,
    policy: str = DEFAULT_SOLVER_POLICY,
    nu_fixed: float | None = None,
    runtime_request: RuntimeRequest | None = None,
) -> str:
    resolved_runtime_request = _default_runtime_request() if runtime_request is None else runtime_request
    if num_refinements_min is None or num_refinements_max is None:
        num_refinements_min, num_refinements_max = convergence_refinement_window(k)
    rows: list[dict[str, float | int]] = []
    error_reports: list[tuple[SolvedLevelSummary, FieldErrorReport]] = []
    diagnostic_levels: list[SolvedLevelSummary] = []
    base_path = _convergence_output_base(
        varphi=varphi,
        k=k,
        policy=policy,
        nu_fixed=nu_fixed,
        runtime_request=resolved_runtime_request,
    )
    params = MemoParameters()
    params.scale()

    with tempfile.TemporaryDirectory(
        dir=ensure_dir(SIMULATION_DIR),
        prefix=f"{base_path.name}-state-cache-",
    ) as cache_dir_name:
        cache_dir = Path(cache_dir_name)
        cached_levels: list[CachedSolvedLevel] = []
        previous_level: SolvedLevel | None = None

        for refinement in range(num_refinements_min, num_refinements_max + 1):
            print(f"Solving memo convergence level k={k}, refinement={refinement}")
            solver = _make_solver(
                N=N,
                k=k,
                refinement=refinement,
                varphi=varphi,
                params=params,
                policy=policy,
                nu_fixed=nu_fixed,
                runtime_request=resolved_runtime_request,
            )
            solver.assemble()
            if refinement == num_refinements_min:
                solver.print_dimensionless_parameters()

            transferred_state = None
            if previous_level is not None:
                transferred_state = solver.transfer_state_from(previous_level.solver, previous_level.state)
                cached_previous = _cache_solved_level(previous_level, cache_dir)
                cached_levels.append(cached_previous)
                diagnostic_levels.append(cached_previous.summary)
                previous_level = None

            state, performance_diagnostics = _solve_level_state(solver, transferred_state)
            previous_level = SolvedLevel(
                refinement=refinement,
                solver=solver,
                state=state,
                performance_diagnostics=performance_diagnostics,
            )

        assert previous_level is not None
        reference = previous_level
        reference_summary = _freeze_solved_level(reference)
        diagnostic_levels.append(reference_summary)

        for cached in cached_levels:
            coarse_solver = _make_solver(
                N=N,
                k=k,
                refinement=cached.summary.refinement,
                varphi=varphi,
                params=params,
                policy=policy,
                nu_fixed=nu_fixed,
                runtime_request=resolved_runtime_request,
            )
            coarse_solver.assemble()
            coarse_state = _load_state(cached.state_path)
            report = _field_errors(coarse_solver, coarse_state, reference.solver, reference.state)
            error_reports.append((cached.summary, report))
            errors = report.absolute_errors()
            observables = cached.summary.diagnostics["outlet_observables"]
            rows.append(
                {
                    "refinement": cached.summary.refinement,
                    "h-min": cached.summary.h,
                    "P": errors["P"],
                    "s": errors["S"],
                    "Vg": errors["V_G"],
                    "Vs": errors["V_S"],
                    "Ug": errors["U_G"],
                    "Ul": errors["U_L"],
                    "T": errors["T"],
                    "Nv": cached.summary.num_dofs,
                    "E_MBG": observables.eg_mixed,
                    "E_MBL": observables.el_mixed,
                    "E_Ugbot": observables.eg_mixed_bot,
                }
            )

    file_name = base_path.with_name(f"{base_path.name}.csv")
    header = ["refinement", "h-min", "P", "Vg", "Ug", "s", "Vs", "Ul", "T", "Nv", "E_MBG", "E_MBL", "E_Ugbot"]
    with file_name.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    _write_diagnostics_sidecars(
        base_path=base_path,
        solved_levels=diagnostic_levels,
        runtime_request=resolved_runtime_request,
        policy=policy,
    )
    _write_field_error_sidecar(
        base_path=base_path,
        reference=reference_summary,
        reports=error_reports,
        policy=policy,
    )
    _write_scorecard_sidecar(
        base_path=base_path,
        reference=reference_summary,
        solved_levels=diagnostic_levels,
        reports=error_reports,
        runtime_request=resolved_runtime_request,
        policy=policy,
        nu_fixed=nu_fixed,
        k=k,
        varphi=varphi,
        refinement_min=num_refinements_min,
        refinement_max=num_refinements_max,
    )
    return str(file_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--N",
        type=int,
        default=4,
        help="Shared 1D Y-mesh parameter: N active-layer intervals before uniform refinement.",
    )
    parser.add_argument("--varphi", type=float, default=0.1, help="Active-width fraction.")
    parser.add_argument("--ks", default="1,2,3,4", help="Comma-separated manuscript k-values; memo degree is d=k-1.")
    parser.add_argument(
        "--refinement-min",
        type=int,
        default=None,
        help="Optional lower bound for the refinement window.",
    )
    parser.add_argument(
        "--refinement-max",
        type=int,
        default=None,
        help="Optional upper bound for the refinement window.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Only write the convergence CSVs.",
    )
    parser.add_argument(
        "--solver-policy",
        choices=solver_policy_choices(include_legacy_alias=True),
        default=DEFAULT_SOLVER_POLICY,
        help=(
            "Gate-3 nonlinear iteration policy. "
            "The fixed policies resolve theta, mu, and nu from REGULARIZATION_EXPERIMENT_PLAN.md; "
            "'auto' keeps the theory-guided adaptive controls. "
            "'exact-newton-nu-only' remains as a legacy Gate-1 alias."
        ),
    )
    parser.add_argument(
        "--nu-fixed",
        type=float,
        default=DEFAULT_EXACT_NEWTON_NU_ONLY,
        help=(
            "Legacy fixed-nu value used only by --solver-policy=exact-newton-nu-only. "
            "Ignored by the Gate-3 named policies."
        ),
    )
    parser.add_argument(
        "--implementation-backend",
        choices=("reference", "multiphenicsx"),
        default=DEFAULT_IMPLEMENTATION_BACKEND,
        help="Live implementation backend for the public memo solver.",
    )
    parser.add_argument(
        "--linear-backend",
        choices=("dense", "sparse", "iterative"),
        default=DEFAULT_LINEAR_BACKEND,
        help="Linear backend for the public memo solver.",
    )
    parser.add_argument(
        "--iterative-pc-preset",
        choices=iterative_fieldsplit_preset_names(),
        default=DEFAULT_ITERATIVE_PRECONDITIONER_PRESET,
        help="Named iterative fieldsplit preconditioner preset used when --linear-backend=iterative.",
    )
    parser.add_argument(
        "--iterative-q-pc-type",
        default=None,
        help="Optional PETSc PC type override for the q block when --linear-backend=iterative.",
    )
    parser.add_argument(
        "--iterative-w-pc-type",
        default=None,
        help="Optional PETSc PC type override for the w block when --linear-backend=iterative.",
    )
    parser.add_argument(
        "--factor-solver-type",
        default=None,
        help="Optional PETSc factor solver override, used for sparse direct solves and iterative retry factorization.",
    )
    args = parser.parse_args()

    ks = tuple(int(value.strip()) for value in args.ks.split(",") if value.strip())
    runtime_request = RuntimeRequest(
        implementation_backend=args.implementation_backend,
        linear_backend=args.linear_backend,
        iterative_preconditioner_preset=args.iterative_pc_preset,
        iterative_q_pc_type=args.iterative_q_pc_type,
        iterative_w_pc_type=args.iterative_w_pc_type,
        factor_solver_type=args.factor_solver_type,
    )
    for k in ks:
        csv_file = write_convergence_csv(
            N=args.N,
            k=k,
            varphi=args.varphi,
            num_refinements_min=args.refinement_min,
            num_refinements_max=args.refinement_max,
            policy=args.solver_policy,
            nu_fixed=args.nu_fixed,
            runtime_request=runtime_request,
        )
        print(f"Wrote {csv_file}")
        base = Path(csv_file).with_suffix("")
        print(f"Wrote {_artifact_path(base=base, suffix=DIAGNOSTICS_SUFFIX)}")
        print(f"Wrote {_artifact_path(base=base, suffix=ITERATION_HISTORY_SUFFIX)}")
        print(f"Wrote {_artifact_path(base=base, suffix=FIELD_ERRORS_SUFFIX)}")
        print(f"Wrote {_artifact_path(base=base, suffix=SCORECARD_SUFFIX)}")
    if not args.skip_plots:
        from plot_flowcell import build_manuscript_plots

        suffix = _solver_policy_suffix(policy=args.solver_policy, nu_fixed=args.nu_fixed)
        runtime_suffix = _runtime_suffix(runtime_request)
        build_manuscript_plots(
            file_template=f"output-flowcell-phi={args.varphi:0.2f}-k={{k}}-unstructured{suffix}{runtime_suffix}.csv",
            output_template=f"convergence-flow-cell-varphi{args.varphi:0.2f}-k={{k}}-all{suffix}{runtime_suffix}.png",
            ks=ks,
        )


if __name__ == "__main__":
    main()
