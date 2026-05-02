"""Localized stability diagnostics for the memo solver."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any

import numpy as np
from scipy import linalg as scipy_linalg
from scipy import sparse as scipy_sparse
from scipy.sparse import linalg as scipy_sparse_linalg

from flowcell_2d.memo_backend.assembly import assemble_linearized_q_matrix
from flowcell_2d.memo_backend.constitutive import compute_localized_parameter_estimates
from flowcell_2d.memo_backend.model import IterationParameters, LocalizedParameterEstimates, ParameterEstimates


_MU_MARGIN_EPS = 1.0e-12


@dataclass(frozen=True)
class StabilityCertificate:
    certificate_kind: str
    restricted_coercivity_lambda_min: float | None
    restricted_inverse_bound: float | None
    saddle_sigma_min: float | None
    certificate_passed: bool
    nullspace_dimension: int
    witness_constraint_residual_norm: float | None
    witness_q_gamma_norm: float | None
    margin_breakdown: dict[str, float | bool | None]
    bad_actors_summary: dict[str, Any]
    witness_localization_summary: dict[str, Any]

    def summary_dict(self, *, prefix: str = "") -> dict[str, float | int | str | bool | None]:
        return {
            f"{prefix}certificate_kind": self.certificate_kind,
            f"{prefix}restricted_coercivity_lambda_min": self.restricted_coercivity_lambda_min,
            f"{prefix}restricted_inverse_bound": self.restricted_inverse_bound,
            f"{prefix}saddle_sigma_min": self.saddle_sigma_min,
            f"{prefix}certificate_passed": self.certificate_passed,
            f"{prefix}nullspace_dimension": self.nullspace_dimension,
            f"{prefix}witness_constraint_residual_norm": self.witness_constraint_residual_norm,
            f"{prefix}witness_q_gamma_norm": self.witness_q_gamma_norm,
            f"{prefix}bad_actors_summary": json.dumps(self.bad_actors_summary, sort_keys=True),
            f"{prefix}witness_localization_summary": json.dumps(self.witness_localization_summary, sort_keys=True),
        }


def parameter_margin_breakdown(
    estimates: ParameterEstimates,
    *,
    theta: float,
    mu: float,
    nu: float | None,
    rho: float,
    sigma_theta: float,
    theta_previous: float,
    theta_increment: float,
    mu_margin_eps: float = _MU_MARGIN_EPS,
) -> dict[str, float | bool | None]:
    c_lgamma_sq = float(estimates.C_LGamma * estimates.C_LGamma)
    default_liquid_margin = float(estimates.gamma_S - estimates.eta_T * c_lgamma_sq)
    effective_eta_t = max(float(estimates.eta_T) - float(mu), 0.0)
    effective_liquid_margin = float(estimates.gamma_S - effective_eta_t * c_lgamma_sq)
    theta_bound_g = np.inf
    theta_bound_s = np.inf
    if estimates.B_G > 0.0:
        theta_bound_g = float(sigma_theta * estimates.gamma_G / estimates.B_G)
    if estimates.B_S > 0.0:
        theta_bound_s = float(sigma_theta * effective_liquid_margin / estimates.B_S)
    theta_bar = float(max(0.0, min(1.0, theta_bound_g, theta_bound_s)))
    theta_increment_cap = float(min(theta_previous + theta_increment, 1.0))
    m_s_theta = float(effective_liquid_margin - theta * estimates.B_S)
    full_newton_liquid_margin = float(effective_liquid_margin - estimates.B_S)
    mu_activated = bool(mu > mu_margin_eps)
    mu_saturated = bool(estimates.eta_T > 0.0 and mu >= float(estimates.eta_T) - mu_margin_eps)
    delta_g_bulk = float(estimates.gamma_G)
    delta_g_coupling = float(theta * estimates.B_G)
    delta_g = float(delta_g_bulk - delta_g_coupling)
    delta_tilde_s_nu: float | None = None
    delta_trace_penalty: float | None = None
    trace_young_penalty: float | None = None
    outlet_sign_penalty = float(effective_eta_t * c_lgamma_sq)
    delta_s_bulk = float(estimates.gamma_S)
    delta_s_theta_coupling = float(theta * estimates.B_S)
    if nu is not None:
        delta_trace_penalty = float((1.0 - float(rho)) * float(nu))
        if float(nu) > mu_margin_eps and float(rho) > mu_margin_eps:
            trace_young_penalty = float(
                (float(estimates.M_Gamma) ** 2) * c_lgamma_sq / (4.0 * float(rho) * float(nu))
            )
            delta_tilde_s_nu = float(
                delta_s_bulk
                - outlet_sign_penalty
                - delta_s_theta_coupling
                - trace_young_penalty
            )
    theorem_hypotheses_satisfied = bool(
        delta_tilde_s_nu is not None
        and delta_trace_penalty is not None
        and delta_g > 0.0
        and delta_tilde_s_nu > 0.0
        and delta_trace_penalty > 0.0
    )
    return {
        "default_liquid_margin": default_liquid_margin,
        "effective_liquid_margin": effective_liquid_margin,
        "effective_eta_T": effective_eta_t,
        "theta_bound_g": float(theta_bound_g),
        "theta_bound_s": float(theta_bound_s),
        "theta_bar": theta_bar,
        "theta_increment_cap": theta_increment_cap,
        "m_S_theta": m_s_theta,
        "m_S_theta_safe": float(max(m_s_theta, mu_margin_eps)),
        "full_newton_liquid_margin": full_newton_liquid_margin,
        "full_newton_liquid_margin_safe": float(max(full_newton_liquid_margin, mu_margin_eps)),
        "mu_activated": mu_activated,
        "mu_saturated": mu_saturated,
        "delta_G": delta_g,
        "delta_G_bulk": delta_g_bulk,
        "delta_G_theta_coupling": delta_g_coupling,
        "delta_tilde_S_nu": delta_tilde_s_nu,
        "delta_tilde_S_bulk": delta_s_bulk,
        "delta_tilde_S_outlet_sign_penalty": outlet_sign_penalty,
        "delta_tilde_S_theta_coupling": delta_s_theta_coupling,
        "delta_tilde_S_trace_young_penalty": trace_young_penalty,
        "delta_trace_penalty": delta_trace_penalty,
        "theorem_hypotheses_satisfied": theorem_hypotheses_satisfied,
    }


def q_gamma_gram_matrix(solver) -> np.ndarray:
    matrix = getattr(solver, "M_q_gamma", None)
    if matrix is not None:
        return np.asarray(matrix, dtype=float)
    if getattr(solver, "M_q", None) is None:
        raise RuntimeError("Solver mass matrices are not assembled")
    matrix = np.asarray(solver.M_q, dtype=float).copy()
    vg_trace = getattr(solver, "M_vg_outlet_trace", None)
    if vg_trace is not None:
        matrix[solver.q_layout.V_G, solver.q_layout.V_G] += np.asarray(vg_trace, dtype=float)
    return matrix


def _top_entries(
    records: list[dict[str, float | int]],
    *,
    field: str,
    top_n: int,
    reverse: bool,
) -> list[dict[str, float | int]]:
    ordered = sorted(records, key=lambda record: float(record[field]), reverse=reverse)
    return ordered[:top_n]


def localized_bad_actors_summary(
    localized: LocalizedParameterEstimates,
    *,
    top_n: int = 3,
) -> dict[str, Any]:
    cell_records = [
        {
            "cell": int(record.cell),
            "gamma_G": float(record.gamma_G),
            "gamma_S": float(record.gamma_S),
            "M_GP": float(record.M_GP),
            "M_GS": float(record.M_GS),
            "M_LS": float(record.M_LS),
            "M_LG": float(record.M_LG),
            "M_F": float(record.M_F),
        }
        for record in localized.cells
    ]
    edge_records = [
        {
            "cell": int(record.cell),
            "edge": int(record.edge),
            "eta_T": float(record.eta_T),
            "M_Gamma": float(record.M_Gamma),
        }
        for record in localized.outlet_edges
    ]
    return {
        "smallest_gamma_G_cells": _top_entries(cell_records, field="gamma_G", top_n=top_n, reverse=False),
        "smallest_gamma_S_cells": _top_entries(cell_records, field="gamma_S", top_n=top_n, reverse=False),
        "largest_M_GS_cells": _top_entries(cell_records, field="M_GS", top_n=top_n, reverse=True),
        "largest_M_LS_cells": _top_entries(cell_records, field="M_LS", top_n=top_n, reverse=True),
        "largest_eta_T_edges": _top_entries(edge_records, field="eta_T", top_n=top_n, reverse=True),
        "largest_M_Gamma_edges": _top_entries(edge_records, field="M_Gamma", top_n=top_n, reverse=True),
    }


def _local_mass_blocks(solver, cell: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = solver.cell_data[cell]
    scalar_mass = np.zeros((solver.scalar_dim, solver.scalar_dim), dtype=float)
    vector_mass = np.zeros((solver.vector_dim, solver.vector_dim), dtype=float)
    rt_mass = np.zeros((solver.rt_dim, solver.rt_dim), dtype=float)
    for q_idx, weight in enumerate(data.volume_weights):
        phi = data.scalar_values[q_idx]
        rt_val = data.rt_values[q_idx]
        scalar_mass += weight * np.outer(phi, phi)
        for i in range(solver.scalar_dim):
            for j in range(solver.scalar_dim):
                vector_mass[i, j] += weight * phi[i] * phi[j]
                vector_mass[solver.scalar_dim + i, solver.scalar_dim + j] += weight * phi[i] * phi[j]
        rt_mass += weight * (rt_val @ rt_val.T)
    return scalar_mass, vector_mass, rt_mass


def _edge_trace_blocks(solver, cell: int, edge: int) -> tuple[np.ndarray, np.ndarray]:
    data = solver.cell_data[cell]
    trace_basis = data.outlet_trace_basis[int(edge)]
    weights = data.trace_weights[int(edge)]
    rt_trace = data.outlet_rt_traces[int(edge)]
    trace_mass = np.zeros((solver.trace_dim, solver.trace_dim), dtype=float)
    vg_trace_mass = np.zeros((solver.rt_dim, solver.rt_dim), dtype=float)
    for q_idx, weight in enumerate(weights):
        psi = trace_basis[q_idx]
        rt_n = rt_trace[q_idx]
        trace_mass += weight * np.outer(psi, psi)
        vg_trace_mass += weight * np.outer(rt_n, rt_n)
    return trace_mass, vg_trace_mass


def witness_localization_summary(
    solver,
    witness: np.ndarray,
    *,
    top_n: int = 3,
) -> dict[str, Any]:
    q = np.asarray(witness, dtype=float)
    q_gamma_total = float(q @ (q_gamma_gram_matrix(solver) @ q))
    cell_entries: list[dict[str, float | int]] = []
    edge_entries: list[dict[str, float | int]] = []
    q_vg = q[solver.q_layout.V_G]
    q_t = q[solver.q_layout.T]

    for cell in range(len(solver.cell_data)):
        scalar_mass, vector_mass, rt_mass = _local_mass_blocks(solver, cell)
        p_loc = q[solver.q_layout.P.start + solver.scalar_cell_dofs[cell]]
        s_loc = q[solver.q_layout.S.start + solver.s_cell_dofs[cell]]
        vg_loc = solver.local_coeffs(q_vg, solver.rt_full_dofs[cell], transform=solver.cell_data[cell].rt_transform)
        vs_loc = q[solver.q_layout.V_S.start + solver.vector_cell_dofs[cell]]
        energy = float(
            p_loc @ scalar_mass @ p_loc
            + s_loc @ scalar_mass @ s_loc
            + vg_loc @ rt_mass @ vg_loc
            + vs_loc @ vector_mass @ vs_loc
        )
        cell_entries.append({"cell": int(cell), "energy": energy})
        for global_edge in solver.mesh.cell_edges[cell]:
            if solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            trace_dofs = solver.trace_local_dofs(int(global_edge))
            trace_mass, vg_trace_mass = _edge_trace_blocks(solver, cell, int(global_edge))
            t_loc = q_t[trace_dofs]
            edge_energy = float(t_loc @ trace_mass @ t_loc + vg_loc @ vg_trace_mass @ vg_loc)
            edge_entries.append({"cell": int(cell), "edge": int(global_edge), "energy": edge_energy})

    total_cell = sum(float(entry["energy"]) for entry in cell_entries)
    total_edge = sum(float(entry["energy"]) for entry in edge_entries)
    total_energy = max(q_gamma_total, total_cell + total_edge, _MU_MARGIN_EPS)
    top_cells = sorted(cell_entries, key=lambda entry: float(entry["energy"]), reverse=True)[:top_n]
    top_edges = sorted(edge_entries, key=lambda entry: float(entry["energy"]), reverse=True)[:top_n]
    for entry in top_cells:
        entry["share"] = float(entry["energy"]) / total_energy
    for entry in top_edges:
        entry["share"] = float(entry["energy"]) / total_energy
    return {
        "q_gamma_energy_total": q_gamma_total,
        "top_cell_q_gamma_energy": top_cells,
        "top_outlet_edge_q_gamma_energy": top_edges,
    }


def _restricted_nullspace_basis(matrix: np.ndarray, *, rcond: float | None = None) -> np.ndarray:
    return scipy_linalg.null_space(np.asarray(matrix, dtype=float), rcond=rcond)


def _smallest_singular_value(matrix: np.ndarray | scipy_sparse.spmatrix) -> float | None:
    if matrix.size == 0:
        return None
    if scipy_sparse.issparse(matrix):
        sparse_matrix = matrix.tocsr()
        dimension = max(sparse_matrix.shape)
        try:
            singular_values = scipy_sparse_linalg.svds(
                sparse_matrix,
                k=1,
                which="SM",
                return_singular_vectors=False,
                tol=1.0e-8,
                maxiter=max(2000, 10 * dimension),
            )
            return float(np.min(np.asarray(singular_values, dtype=float)))
        except Exception:
            if dimension <= 1536:
                dense = sparse_matrix.toarray()
                singular_values = scipy_linalg.svdvals(dense, check_finite=False)
                return float(singular_values[-1])
            return None

    dense_matrix = np.asarray(matrix, dtype=float)
    dimension = dense_matrix.shape[0]
    try:
        if dimension <= 768:
            singular_values = scipy_linalg.svdvals(dense_matrix, check_finite=False)
            return float(singular_values[-1])
        sparse_matrix = scipy_sparse.csr_matrix(dense_matrix)
        return _smallest_singular_value(sparse_matrix)
    except Exception:
        if dimension <= 1536:
            singular_values = scipy_linalg.svdvals(dense_matrix, check_finite=False)
            return float(singular_values[-1])
    return None


def _saddle_matrix_sparse(hessian: np.ndarray, constraint: np.ndarray) -> scipy_sparse.csr_matrix:
    constraint = np.asarray(constraint, dtype=float)
    zero_block = scipy_sparse.csr_matrix((constraint.shape[0], constraint.shape[0]), dtype=float)
    return scipy_sparse.bmat(
        [
            [scipy_sparse.csr_matrix(np.asarray(hessian, dtype=float)), scipy_sparse.csr_matrix(constraint.T)],
            [scipy_sparse.csr_matrix(constraint), zero_block],
        ],
        format="csr",
    )


def compute_discrete_stability_certificate(
    solver,
    q: np.ndarray,
    params: IterationParameters,
    *,
    localized_estimates: LocalizedParameterEstimates | None = None,
    nullspace_rcond: float | None = None,
    top_n: int = 3,
) -> StabilityCertificate:
    localized = localized_estimates if localized_estimates is not None else compute_localized_parameter_estimates(solver, q)
    hessian = assemble_linearized_q_matrix(solver, q, params)
    hessian_symmetric = 0.5 * (hessian + hessian.T)
    gram = q_gamma_gram_matrix(solver)
    null_basis = _restricted_nullspace_basis(np.asarray(solver.B, dtype=float), rcond=nullspace_rcond)

    restricted_lambda_min: float | None = None
    restricted_inverse_bound: float | None = None
    witness_constraint_residual_norm: float | None = None
    witness_q_gamma_norm: float | None = None
    witness_localization = {"q_gamma_energy_total": None, "top_cell_q_gamma_energy": [], "top_outlet_edge_q_gamma_energy": []}

    if null_basis.size:
        restricted_hessian = null_basis.T @ hessian_symmetric @ null_basis
        restricted_gram = null_basis.T @ gram @ null_basis
        eigenvalues, eigenvectors = scipy_linalg.eigh(
            restricted_hessian,
            restricted_gram,
            subset_by_index=[0, 0],
            check_finite=False,
        )
        restricted_lambda_min = float(eigenvalues[0])
        witness = np.asarray(null_basis @ eigenvectors[:, 0], dtype=float)
        witness_q_gamma_norm = float(math.sqrt(max(witness @ (gram @ witness), 0.0)))
        if witness_q_gamma_norm > _MU_MARGIN_EPS:
            witness = witness / witness_q_gamma_norm
            witness_q_gamma_norm = float(math.sqrt(max(witness @ (gram @ witness), 0.0)))
        witness_constraint_residual_norm = float(np.linalg.norm(solver.B @ witness))
        witness_localization = witness_localization_summary(solver, witness, top_n=top_n)
        if restricted_lambda_min > _MU_MARGIN_EPS:
            restricted_inverse_bound = float(1.0 / restricted_lambda_min)

    saddle_sigma_min = _smallest_singular_value(_saddle_matrix_sparse(hessian, np.asarray(solver.B, dtype=float)))
    margin_breakdown = parameter_margin_breakdown(
        localized.collapsed(),
        theta=float(params.theta),
        mu=float(params.mu),
        nu=float(params.nu),
        rho=float(solver.rho),
        sigma_theta=float(solver.sigma_theta),
        theta_previous=float(solver.theta_initial),
        theta_increment=float(solver.theta_increment),
    )
    bad_actors = localized_bad_actors_summary(localized, top_n=top_n)
    certificate_passed = bool(restricted_lambda_min is not None and restricted_lambda_min > 0.0)
    return StabilityCertificate(
        certificate_kind="assembled_q_block_restricted_coercivity_on_Z_h",
        restricted_coercivity_lambda_min=restricted_lambda_min,
        restricted_inverse_bound=restricted_inverse_bound,
        saddle_sigma_min=saddle_sigma_min,
        certificate_passed=certificate_passed,
        nullspace_dimension=int(null_basis.shape[1]),
        witness_constraint_residual_norm=witness_constraint_residual_norm,
        witness_q_gamma_norm=witness_q_gamma_norm,
        margin_breakdown=margin_breakdown,
        bad_actors_summary=bad_actors,
        witness_localization_summary=witness_localization,
    )


__all__ = [
    "StabilityCertificate",
    "compute_discrete_stability_certificate",
    "localized_bad_actors_summary",
    "parameter_margin_breakdown",
    "q_gamma_gram_matrix",
    "witness_localization_summary",
]
