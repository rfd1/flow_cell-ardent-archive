# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

from libc.math cimport INFINITY, fabs, pow, sqrt

cimport numpy as cnp


cdef inline double _horner_eval(cnp.float64_t[:] coeffs, double x) noexcept:
    cdef Py_ssize_t i
    cdef double result = 0.0
    for i in range(coeffs.shape[0]):
        result = result * x + coeffs[i]
    return result


cdef inline double _lm_l_below_cut(double s, double a, double m) noexcept:
    return pow(s, a) * pow(1.0 - pow(1.0 - pow(s, 1.0 / m), m), 2.0)


cdef inline double _lm_l_prime_below_cut(double s, double a, double m) noexcept:
    cdef double den = 1.0 - pow(1.0 - pow(s, 1.0 / m), m)
    return (
        a * pow(s, a - 1.0) * den * den
        + 2.0 * pow(s, a + 1.0 / m - 1.0) * pow(1.0 - pow(s, 1.0 / m), m) * den
        / (1.0 - pow(s, 1.0 / m))
    )


cdef inline double _p_c_prime_below_cut(double s, double R, double m) noexcept:
    return -R * (1.0 / m - 1.0) / (pow(s, 1.0 / m) * pow(1.0 - pow(s, 1.0 / m), m))


cdef inline double _p_c_primeprime_below_cut(double s, double R, double m) noexcept:
    return (
        -R
        * (1.0 - m)
        * (pow(s, 1.0 / m) * (m + 1.0) - 1.0)
        / (m * m * pow(s, 1.0 + 1.0 / m) * pow(1.0 - pow(s, 1.0 / m), m + 1.0))
    )


cdef inline double _negative_lmlpcp_p_below_cut(double s, double a, double m, double R) noexcept:
    return -(
        _lm_l_prime_below_cut(s, a, m) * _p_c_prime_below_cut(s, R, m)
        + _lm_l_below_cut(s, a, m) * _p_c_primeprime_below_cut(s, R, m)
    )


cdef inline double _lambda_g(double s, double lambda_g_b) noexcept:
    cdef double one_minus_s = 1.0 - s
    cdef double denom = 1.0 + lambda_g_b * one_minus_s
    return (1.0 + lambda_g_b) * one_minus_s / denom


cdef inline double _lambda_g_prime(double s, double lambda_g_b) noexcept:
    cdef double one_minus_s = 1.0 - s
    cdef double denom = 1.0 + lambda_g_b * one_minus_s
    return -(1.0 + lambda_g_b) / (denom * denom)


cdef inline void _lambda_l_and_s_eval(
    double value,
    double saturation_floor,
    double sc,
    double a,
    double m,
    double R,
    cnp.float64_t[:] ps_coeffs,
    cnp.float64_t[:] qs_coeffs,
    double* lambda_l,
    double* lambda_s,
) noexcept:
    cdef double safe
    if value <= sc:
        safe = value if value > saturation_floor else saturation_floor
        lambda_l[0] = _lm_l_below_cut(safe, a, m)
        lambda_s[0] = -lambda_l[0] * _p_c_prime_below_cut(safe, R, m)
    else:
        lambda_l[0] = _horner_eval(ps_coeffs, value)
        lambda_s[0] = _horner_eval(qs_coeffs, value)


cdef inline void _lambda_l_and_s_prime_eval(
    double value,
    double saturation_floor,
    double sc,
    double a,
    double m,
    double R,
    cnp.float64_t[:] ps_prime_coeffs,
    cnp.float64_t[:] qs_prime_coeffs,
    double* lambda_l_prime,
    double* lambda_s_prime,
) noexcept:
    cdef double safe
    if value <= sc:
        safe = value if value > saturation_floor else saturation_floor
        lambda_l_prime[0] = _lm_l_prime_below_cut(safe, a, m)
        lambda_s_prime[0] = _negative_lmlpcp_p_below_cut(safe, a, m, R)
    else:
        lambda_l_prime[0] = _horner_eval(ps_prime_coeffs, value)
        lambda_s_prime[0] = _horner_eval(qs_prime_coeffs, value)


cdef inline void _F_g_eval(
    double value,
    double P_gw,
    double pressure_floor,
    double* F,
    double* Fp,
) noexcept:
    cdef double denom = value - P_gw
    if denom < pressure_floor:
        denom = pressure_floor
    F[0] = value / denom - value
    Fp[0] = 1.0 / denom - value / (denom * denom) - 1.0


cdef inline void _F_l_eval(
    double value,
    double P_gw,
    double pressure_floor,
    double* F,
    double* Fp,
) noexcept:
    cdef double denom = value - P_gw
    if denom < pressure_floor:
        denom = pressure_floor
    F[0] = P_gw / denom - P_gw
    Fp[0] = -P_gw / (denom * denom)


cdef inline void _zero_1d(cnp.float64_t[:] values) noexcept:
    cdef Py_ssize_t i
    for i in range(values.shape[0]):
        values[i] = 0.0


cdef inline void _zero_2d(cnp.float64_t[:, :] values) noexcept:
    cdef Py_ssize_t i, j
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            values[i, j] = 0.0


cpdef tuple lambda_l_and_s_scalar(
    double value,
    double saturation_floor,
    double sc,
    double a,
    double m,
    double R,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_coeffs,
):
    cdef double lambda_l
    cdef double lambda_s
    cdef cnp.float64_t[:] ps_view = ps_coeffs
    cdef cnp.float64_t[:] qs_view = qs_coeffs
    _lambda_l_and_s_eval(
        value,
        saturation_floor,
        sc,
        a,
        m,
        R,
        ps_view,
        qs_view,
        &lambda_l,
        &lambda_s,
    )
    return lambda_l, lambda_s


cpdef tuple lambda_l_and_s_prime_scalar(
    double value,
    double saturation_floor,
    double sc,
    double a,
    double m,
    double R,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_prime_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_prime_coeffs,
):
    cdef double lambda_l_prime
    cdef double lambda_s_prime
    cdef cnp.float64_t[:] ps_view = ps_prime_coeffs
    cdef cnp.float64_t[:] qs_view = qs_prime_coeffs
    _lambda_l_and_s_prime_eval(
        value,
        saturation_floor,
        sc,
        a,
        m,
        R,
        ps_view,
        qs_view,
        &lambda_l_prime,
        &lambda_s_prime,
    )
    return lambda_l_prime, lambda_s_prime


cpdef void assemble_nonlinear_cell(
    double active_cell,
    cnp.ndarray[cnp.float64_t, ndim=2] K_G,
    cnp.ndarray[cnp.float64_t, ndim=2] K_L,
    cnp.ndarray[cnp.float64_t, ndim=1] P_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] S_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] V_G_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] V_S_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] volume_weights,
    cnp.ndarray[cnp.float64_t, ndim=2] scalar_values,
    cnp.ndarray[cnp.float64_t, ndim=3] rt_values,
    double lambda_g_b,
    double saturation_floor,
    double pressure_floor,
    double P_gw,
    double sc,
    double a,
    double m,
    double R,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] local_P,
    cnp.ndarray[cnp.float64_t, ndim=1] local_S,
    cnp.ndarray[cnp.float64_t, ndim=1] local_VG,
    cnp.ndarray[cnp.float64_t, ndim=1] local_VS,
):
    cdef cnp.float64_t[:, :] kg = K_G
    cdef cnp.float64_t[:, :] kl = K_L
    cdef cnp.float64_t[:] p_loc = P_loc
    cdef cnp.float64_t[:] s_loc = S_loc
    cdef cnp.float64_t[:] vg_loc = V_G_loc
    cdef cnp.float64_t[:] vs_loc = V_S_loc
    cdef cnp.float64_t[:] weights = volume_weights
    cdef cnp.float64_t[:, :] phi = scalar_values
    cdef cnp.float64_t[:, :, :] rt = rt_values
    cdef cnp.float64_t[:] out_p = local_P
    cdef cnp.float64_t[:] out_s = local_S
    cdef cnp.float64_t[:] out_vg = local_VG
    cdef cnp.float64_t[:] out_vs = local_VS
    cdef cnp.float64_t[:] ps_view = ps_coeffs
    cdef cnp.float64_t[:] qs_view = qs_coeffs
    cdef Py_ssize_t nq = weights.shape[0]
    cdef Py_ssize_t scalar_dim = p_loc.shape[0]
    cdef Py_ssize_t rt_dim = vg_loc.shape[0]
    cdef Py_ssize_t q_idx, i, r
    cdef double weight, p_q, s_q, vg_q0, vg_q1, vs_q0, vs_q1
    cdef double lambda_g_q, lambda_l_q, lambda_s_q
    cdef double F_g_q, F_l_q, ignore
    cdef double coeff0, coeff1, vg_scale
    cdef double K_G00 = kg[0, 0]
    cdef double K_G01 = kg[0, 1]
    cdef double K_G10 = kg[1, 0]
    cdef double K_G11 = kg[1, 1]
    cdef double K_L00 = kl[0, 0]
    cdef double K_L01 = kl[0, 1]
    cdef double K_L10 = kl[1, 0]
    cdef double K_L11 = kl[1, 1]

    _zero_1d(out_p)
    _zero_1d(out_s)
    _zero_1d(out_vg)
    _zero_1d(out_vs)

    for q_idx in range(nq):
        weight = weights[q_idx]
        p_q = 0.0
        s_q = 0.0
        vs_q0 = 0.0
        vs_q1 = 0.0
        for i in range(scalar_dim):
            p_q += phi[q_idx, i] * p_loc[i]
            s_q += phi[q_idx, i] * s_loc[i]
            vs_q0 += phi[q_idx, i] * vs_loc[i]
            vs_q1 += phi[q_idx, i] * vs_loc[scalar_dim + i]

        vg_q0 = 0.0
        vg_q1 = 0.0
        for r in range(rt_dim):
            vg_q0 += rt[q_idx, r, 0] * vg_loc[r]
            vg_q1 += rt[q_idx, r, 1] * vg_loc[r]

        lambda_g_q = _lambda_g(s_q, lambda_g_b)
        _lambda_l_and_s_eval(
            s_q,
            saturation_floor,
            sc,
            a,
            m,
            R,
            ps_view,
            qs_view,
            &lambda_l_q,
            &lambda_s_q,
        )
        _F_g_eval(p_q, P_gw, pressure_floor, &F_g_q, &ignore)
        _F_l_eval(p_q, P_gw, pressure_floor, &F_l_q, &ignore)

        coeff0 = K_G00 * (p_q * lambda_g_q * vg_q0) + K_G01 * (p_q * lambda_g_q * vg_q1)
        coeff1 = K_G10 * (p_q * lambda_g_q * vg_q0) + K_G11 * (p_q * lambda_g_q * vg_q1)
        vg_q0 = lambda_l_q * vg_q0 + lambda_s_q * vs_q0
        vg_q1 = lambda_l_q * vg_q1 + lambda_s_q * vs_q1
        vs_q0 = K_L00 * vg_q0 + K_L01 * vg_q1
        vs_q1 = K_L10 * vg_q0 + K_L11 * vg_q1

        for i in range(scalar_dim):
            out_p[i] -= weight * active_cell * F_g_q * phi[q_idx, i]
            out_s[i] += weight * active_cell * F_l_q * phi[q_idx, i]
            out_vs[i] += weight * vs_q0 * phi[q_idx, i]
            out_vs[scalar_dim + i] += weight * vs_q1 * phi[q_idx, i]

        for r in range(rt_dim):
            out_vg[r] += weight * (coeff0 * rt[q_idx, r, 0] + coeff1 * rt[q_idx, r, 1])


cpdef void assemble_nonlinear_outlet_edge(
    double K_L11,
    cnp.ndarray[cnp.float64_t, ndim=1] T_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] V_G_loc,
    cnp.ndarray[cnp.float64_t, ndim=2] trace_basis,
    cnp.ndarray[cnp.float64_t, ndim=2] rt_trace,
    cnp.ndarray[cnp.float64_t, ndim=1] weights,
    double saturation_floor,
    double sc,
    double a,
    double m,
    double R,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] boundary,
):
    cdef cnp.float64_t[:] t_loc = T_loc
    cdef cnp.float64_t[:] vg_loc = V_G_loc
    cdef cnp.float64_t[:, :] psi = trace_basis
    cdef cnp.float64_t[:, :] rt = rt_trace
    cdef cnp.float64_t[:] edge_weights = weights
    cdef cnp.float64_t[:] ps_view = ps_coeffs
    cdef cnp.float64_t[:] qs_view = qs_coeffs
    cdef cnp.float64_t[:] out_boundary = boundary
    cdef Py_ssize_t nq = edge_weights.shape[0]
    cdef Py_ssize_t trace_dim = t_loc.shape[0]
    cdef Py_ssize_t rt_dim = vg_loc.shape[0]
    cdef Py_ssize_t q_idx, i, r
    cdef double weight, t_q, vg_q, lambda_l_q, ignore

    _zero_1d(out_boundary)
    for q_idx in range(nq):
        weight = edge_weights[q_idx]
        t_q = 0.0
        vg_q = 0.0
        for i in range(trace_dim):
            t_q += psi[q_idx, i] * t_loc[i]
        for r in range(rt_dim):
            vg_q += rt[q_idx, r] * vg_loc[r]
        _lambda_l_and_s_eval(
            t_q,
            saturation_floor,
            sc,
            a,
            m,
            R,
            ps_view,
            qs_view,
            &lambda_l_q,
            &ignore,
        )
        for i in range(trace_dim):
            out_boundary[i] += weight * (K_L11 * lambda_l_q * vg_q) * psi[q_idx, i]


cpdef void assemble_a_l_cell(
    double active_cell,
    cnp.ndarray[cnp.float64_t, ndim=2] K_G,
    cnp.ndarray[cnp.float64_t, ndim=2] K_L,
    cnp.ndarray[cnp.float64_t, ndim=1] P_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] S_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] volume_weights,
    cnp.ndarray[cnp.float64_t, ndim=2] scalar_values,
    cnp.ndarray[cnp.float64_t, ndim=3] rt_values,
    double lambda_g_b,
    double saturation_floor,
    double pressure_floor,
    double P_gw,
    double sc,
    double a,
    double m,
    double R,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=2] local_PP,
    cnp.ndarray[cnp.float64_t, ndim=2] local_VGVG,
    cnp.ndarray[cnp.float64_t, ndim=2] local_VSVS,
):
    cdef cnp.float64_t[:, :] kg = K_G
    cdef cnp.float64_t[:, :] kl = K_L
    cdef cnp.float64_t[:] p_loc = P_loc
    cdef cnp.float64_t[:] s_loc = S_loc
    cdef cnp.float64_t[:] weights = volume_weights
    cdef cnp.float64_t[:, :] phi = scalar_values
    cdef cnp.float64_t[:, :, :] rt = rt_values
    cdef cnp.float64_t[:, :] out_pp = local_PP
    cdef cnp.float64_t[:, :] out_vgvg = local_VGVG
    cdef cnp.float64_t[:, :] out_vsvs = local_VSVS
    cdef cnp.float64_t[:] ps_view = ps_coeffs
    cdef cnp.float64_t[:] qs_view = qs_coeffs
    cdef Py_ssize_t nq = weights.shape[0]
    cdef Py_ssize_t scalar_dim = p_loc.shape[0]
    cdef Py_ssize_t rt_dim = out_vgvg.shape[0]
    cdef Py_ssize_t q_idx, i, j, r, s
    cdef double weight, p_q, s_q, lambda_g_q, lambda_s_q, ignore, F_g_p
    cdef double rt_r0, rt_r1, rt_s0, rt_s1
    cdef double K_G00 = kg[0, 0]
    cdef double K_G01 = kg[0, 1]
    cdef double K_G10 = kg[1, 0]
    cdef double K_G11 = kg[1, 1]
    cdef double K_L00 = kl[0, 0]
    cdef double K_L01 = kl[0, 1]
    cdef double K_L10 = kl[1, 0]
    cdef double K_L11 = kl[1, 1]
    cdef double scale

    _zero_2d(out_pp)
    _zero_2d(out_vgvg)
    _zero_2d(out_vsvs)

    for q_idx in range(nq):
        weight = weights[q_idx]
        p_q = 0.0
        s_q = 0.0
        for i in range(scalar_dim):
            p_q += phi[q_idx, i] * p_loc[i]
            s_q += phi[q_idx, i] * s_loc[i]

        lambda_g_q = _lambda_g(s_q, lambda_g_b)
        _lambda_l_and_s_eval(
            s_q,
            saturation_floor,
            sc,
            a,
            m,
            R,
            ps_view,
            qs_view,
            &ignore,
            &lambda_s_q,
        )
        _F_g_eval(p_q, P_gw, pressure_floor, &ignore, &F_g_p)

        for i in range(scalar_dim):
            for j in range(scalar_dim):
                scale = weight * phi[q_idx, i] * phi[q_idx, j]
                out_pp[i, j] -= active_cell * F_g_p * scale
                out_vsvs[i, j] += scale * lambda_s_q * K_L00
                out_vsvs[i, scalar_dim + j] += scale * lambda_s_q * K_L01
                out_vsvs[scalar_dim + i, j] += scale * lambda_s_q * K_L10
                out_vsvs[scalar_dim + i, scalar_dim + j] += scale * lambda_s_q * K_L11

        scale = weight * p_q * lambda_g_q
        for r in range(rt_dim):
            rt_r0 = rt[q_idx, r, 0]
            rt_r1 = rt[q_idx, r, 1]
            for s in range(rt_dim):
                rt_s0 = rt[q_idx, s, 0]
                rt_s1 = rt[q_idx, s, 1]
                out_vgvg[r, s] += scale * (
                    rt_r0 * (K_G00 * rt_s0 + K_G01 * rt_s1)
                    + rt_r1 * (K_G10 * rt_s0 + K_G11 * rt_s1)
                )


cpdef void assemble_a_l_outlet_edge(
    double K_L11,
    cnp.ndarray[cnp.float64_t, ndim=1] T_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] V_G_loc,
    cnp.ndarray[cnp.float64_t, ndim=2] trace_basis,
    cnp.ndarray[cnp.float64_t, ndim=2] rt_trace,
    cnp.ndarray[cnp.float64_t, ndim=1] weights,
    double saturation_floor,
    double sc,
    double a,
    double m,
    double R,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_prime_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_prime_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=2] local_TT,
):
    cdef cnp.float64_t[:] t_loc = T_loc
    cdef cnp.float64_t[:] vg_loc = V_G_loc
    cdef cnp.float64_t[:, :] psi = trace_basis
    cdef cnp.float64_t[:, :] rt = rt_trace
    cdef cnp.float64_t[:] edge_weights = weights
    cdef cnp.float64_t[:] ps_view = ps_prime_coeffs
    cdef cnp.float64_t[:] qs_view = qs_prime_coeffs
    cdef cnp.float64_t[:, :] out_tt = local_TT
    cdef Py_ssize_t nq = edge_weights.shape[0]
    cdef Py_ssize_t trace_dim = t_loc.shape[0]
    cdef Py_ssize_t rt_dim = vg_loc.shape[0]
    cdef Py_ssize_t q_idx, i, j, r
    cdef double weight, t_q, vg_q, lambda_l_p, ignore, coeff

    _zero_2d(out_tt)
    for q_idx in range(nq):
        weight = edge_weights[q_idx]
        t_q = 0.0
        vg_q = 0.0
        for i in range(trace_dim):
            t_q += psi[q_idx, i] * t_loc[i]
        for r in range(rt_dim):
            vg_q += rt[q_idx, r] * vg_loc[r]
        _lambda_l_and_s_prime_eval(
            t_q,
            saturation_floor,
            sc,
            a,
            m,
            R,
            ps_view,
            qs_view,
            &lambda_l_p,
            &ignore,
        )
        coeff = weight * K_L11 * lambda_l_p * vg_q
        for i in range(trace_dim):
            for j in range(trace_dim):
                out_tt[i, j] += coeff * psi[q_idx, i] * psi[q_idx, j]


cpdef void assemble_a_n_cell(
    double active_cell,
    cnp.ndarray[cnp.float64_t, ndim=2] K_G,
    cnp.ndarray[cnp.float64_t, ndim=2] K_L,
    cnp.ndarray[cnp.float64_t, ndim=1] P_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] S_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] V_G_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] V_S_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] volume_weights,
    cnp.ndarray[cnp.float64_t, ndim=2] scalar_values,
    cnp.ndarray[cnp.float64_t, ndim=3] rt_values,
    double lambda_g_b,
    double saturation_floor,
    double pressure_floor,
    double P_gw,
    double sc,
    double a,
    double m,
    double R,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_prime_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_prime_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=2] local_SP,
    cnp.ndarray[cnp.float64_t, ndim=2] local_VGP,
    cnp.ndarray[cnp.float64_t, ndim=2] local_VGS,
    cnp.ndarray[cnp.float64_t, ndim=2] local_VSS,
    cnp.ndarray[cnp.float64_t, ndim=2] local_VSVG,
):
    cdef cnp.float64_t[:, :] kg = K_G
    cdef cnp.float64_t[:, :] kl = K_L
    cdef cnp.float64_t[:] p_loc = P_loc
    cdef cnp.float64_t[:] s_loc = S_loc
    cdef cnp.float64_t[:] vg_loc = V_G_loc
    cdef cnp.float64_t[:] vs_loc = V_S_loc
    cdef cnp.float64_t[:] weights = volume_weights
    cdef cnp.float64_t[:, :] phi = scalar_values
    cdef cnp.float64_t[:, :, :] rt = rt_values
    cdef cnp.float64_t[:, :] out_sp = local_SP
    cdef cnp.float64_t[:, :] out_vgp = local_VGP
    cdef cnp.float64_t[:, :] out_vgs = local_VGS
    cdef cnp.float64_t[:, :] out_vss = local_VSS
    cdef cnp.float64_t[:, :] out_vsvg = local_VSVG
    cdef cnp.float64_t[:] ps_view = ps_coeffs
    cdef cnp.float64_t[:] qs_view = qs_coeffs
    cdef cnp.float64_t[:] ps_prime_view = ps_prime_coeffs
    cdef cnp.float64_t[:] qs_prime_view = qs_prime_coeffs
    cdef Py_ssize_t nq = weights.shape[0]
    cdef Py_ssize_t scalar_dim = p_loc.shape[0]
    cdef Py_ssize_t rt_dim = vg_loc.shape[0]
    cdef Py_ssize_t q_idx, i, j, r
    cdef double weight, p_q, s_q, vg_q0, vg_q1, vs_q0, vs_q1
    cdef double lambda_g_q, lambda_g_p, lambda_l_q, lambda_l_p, lambda_s_p
    cdef double ignore, F_l_p, scale
    cdef double vg_from_p0, vg_from_p1, vg_from_s0, vg_from_s1, vs_from_s0, vs_from_s1
    cdef double basis_p, basis_s
    cdef double rt_r0, rt_r1
    cdef double K_G00 = kg[0, 0]
    cdef double K_G01 = kg[0, 1]
    cdef double K_G10 = kg[1, 0]
    cdef double K_G11 = kg[1, 1]
    cdef double K_L00 = kl[0, 0]
    cdef double K_L01 = kl[0, 1]
    cdef double K_L10 = kl[1, 0]
    cdef double K_L11 = kl[1, 1]

    _zero_2d(out_sp)
    _zero_2d(out_vgp)
    _zero_2d(out_vgs)
    _zero_2d(out_vss)
    _zero_2d(out_vsvg)

    for q_idx in range(nq):
        weight = weights[q_idx]
        p_q = 0.0
        s_q = 0.0
        vs_q0 = 0.0
        vs_q1 = 0.0
        for i in range(scalar_dim):
            p_q += phi[q_idx, i] * p_loc[i]
            s_q += phi[q_idx, i] * s_loc[i]
            vs_q0 += phi[q_idx, i] * vs_loc[i]
            vs_q1 += phi[q_idx, i] * vs_loc[scalar_dim + i]

        vg_q0 = 0.0
        vg_q1 = 0.0
        for r in range(rt_dim):
            vg_q0 += rt[q_idx, r, 0] * vg_loc[r]
            vg_q1 += rt[q_idx, r, 1] * vg_loc[r]

        lambda_g_q = _lambda_g(s_q, lambda_g_b)
        lambda_g_p = _lambda_g_prime(s_q, lambda_g_b)
        _lambda_l_and_s_eval(
            s_q,
            saturation_floor,
            sc,
            a,
            m,
            R,
            ps_view,
            qs_view,
            &lambda_l_q,
            &ignore,
        )
        _lambda_l_and_s_prime_eval(
            s_q,
            saturation_floor,
            sc,
            a,
            m,
            R,
            ps_prime_view,
            qs_prime_view,
            &lambda_l_p,
            &lambda_s_p,
        )
        _F_l_eval(p_q, P_gw, pressure_floor, &ignore, &F_l_p)

        vg_from_p0 = K_G00 * (lambda_g_q * vg_q0) + K_G01 * (lambda_g_q * vg_q1)
        vg_from_p1 = K_G10 * (lambda_g_q * vg_q0) + K_G11 * (lambda_g_q * vg_q1)
        vg_from_s0 = K_G00 * (p_q * lambda_g_p * vg_q0) + K_G01 * (p_q * lambda_g_p * vg_q1)
        vg_from_s1 = K_G10 * (p_q * lambda_g_p * vg_q0) + K_G11 * (p_q * lambda_g_p * vg_q1)
        vs_q0 = lambda_l_p * vg_q0 + lambda_s_p * vs_q0
        vs_q1 = lambda_l_p * vg_q1 + lambda_s_p * vs_q1
        vs_from_s0 = K_L00 * vs_q0 + K_L01 * vs_q1
        vs_from_s1 = K_L10 * vs_q0 + K_L11 * vs_q1

        for i in range(scalar_dim):
            for j in range(scalar_dim):
                scale = weight * phi[q_idx, i] * phi[q_idx, j]
                out_sp[i, j] += active_cell * F_l_p * scale
                out_vss[i, j] += scale * vs_from_s0
                out_vss[scalar_dim + i, j] += scale * vs_from_s1

        for r in range(rt_dim):
            rt_r0 = rt[q_idx, r, 0]
            rt_r1 = rt[q_idx, r, 1]
            basis_p = weight * (rt_r0 * vg_from_p0 + rt_r1 * vg_from_p1)
            basis_s = weight * (rt_r0 * vg_from_s0 + rt_r1 * vg_from_s1)
            for j in range(scalar_dim):
                out_vgp[r, j] += basis_p * phi[q_idx, j]
                out_vgs[r, j] += basis_s * phi[q_idx, j]

        for i in range(scalar_dim):
            scale = weight * phi[q_idx, i] * lambda_l_q
            for r in range(rt_dim):
                out_vsvg[i, r] += scale * (rt[q_idx, r, 0] * K_L00 + rt[q_idx, r, 1] * K_L01)
                out_vsvg[scalar_dim + i, r] += scale * (rt[q_idx, r, 0] * K_L10 + rt[q_idx, r, 1] * K_L11)


cpdef void assemble_a_n_outlet_edge(
    double K_L11,
    cnp.ndarray[cnp.float64_t, ndim=1] T_loc,
    cnp.ndarray[cnp.float64_t, ndim=2] trace_basis,
    cnp.ndarray[cnp.float64_t, ndim=2] rt_trace,
    cnp.ndarray[cnp.float64_t, ndim=1] weights,
    double saturation_floor,
    double sc,
    double a,
    double m,
    double R,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=2] local_TVG,
):
    cdef cnp.float64_t[:] t_loc = T_loc
    cdef cnp.float64_t[:, :] psi = trace_basis
    cdef cnp.float64_t[:, :] rt = rt_trace
    cdef cnp.float64_t[:] edge_weights = weights
    cdef cnp.float64_t[:] ps_view = ps_coeffs
    cdef cnp.float64_t[:] qs_view = qs_coeffs
    cdef cnp.float64_t[:, :] out_tvg = local_TVG
    cdef Py_ssize_t nq = edge_weights.shape[0]
    cdef Py_ssize_t trace_dim = t_loc.shape[0]
    cdef Py_ssize_t rt_dim = out_tvg.shape[1]
    cdef Py_ssize_t q_idx, i, r
    cdef double weight, t_q, lambda_l_q, ignore

    _zero_2d(out_tvg)
    for q_idx in range(nq):
        weight = edge_weights[q_idx]
        t_q = 0.0
        for i in range(trace_dim):
            t_q += psi[q_idx, i] * t_loc[i]
        _lambda_l_and_s_eval(
            t_q,
            saturation_floor,
            sc,
            a,
            m,
            R,
            ps_view,
            qs_view,
            &lambda_l_q,
            &ignore,
        )
        for i in range(trace_dim):
            for r in range(rt_dim):
                out_tvg[i, r] += weight * K_L11 * lambda_l_q * psi[q_idx, i] * rt[q_idx, r]


cpdef tuple parameter_estimates_cell(
    double active_cell,
    double kG_min,
    double kL_min,
    double kL_norm,
    cnp.ndarray[cnp.float64_t, ndim=2] K_G,
    cnp.ndarray[cnp.float64_t, ndim=2] K_L,
    cnp.ndarray[cnp.float64_t, ndim=1] P_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] S_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] V_G_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] V_S_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] volume_weights,
    cnp.ndarray[cnp.float64_t, ndim=2] scalar_values,
    cnp.ndarray[cnp.float64_t, ndim=3] rt_values,
    double lambda_g_b,
    double saturation_floor,
    double pressure_floor,
    double P_gw,
    double sc,
    double a,
    double m,
    double R,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_prime_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_prime_coeffs,
):
    cdef cnp.float64_t[:, :] kg = K_G
    cdef cnp.float64_t[:, :] kl = K_L
    cdef cnp.float64_t[:] p_loc = P_loc
    cdef cnp.float64_t[:] s_loc = S_loc
    cdef cnp.float64_t[:] vg_loc = V_G_loc
    cdef cnp.float64_t[:] vs_loc = V_S_loc
    cdef cnp.float64_t[:] weights = volume_weights
    cdef cnp.float64_t[:, :] phi = scalar_values
    cdef cnp.float64_t[:, :, :] rt = rt_values
    cdef cnp.float64_t[:] ps_view = ps_coeffs
    cdef cnp.float64_t[:] qs_view = qs_coeffs
    cdef cnp.float64_t[:] ps_prime_view = ps_prime_coeffs
    cdef cnp.float64_t[:] qs_prime_view = qs_prime_coeffs
    cdef Py_ssize_t nq = weights.shape[0]
    cdef Py_ssize_t scalar_dim = p_loc.shape[0]
    cdef Py_ssize_t rt_dim = vg_loc.shape[0]
    cdef Py_ssize_t q_idx, i, r
    cdef double gamma_g = INFINITY
    cdef double gamma_s = INFINITY
    cdef double M_GP = 0.0
    cdef double M_GS = 0.0
    cdef double M_LS = 0.0
    cdef double M_LG = 0.0
    cdef double M_F = 0.0
    cdef double p_q, s_q, vg_q0, vg_q1, vs_q0, vs_q1
    cdef double lambda_g_q, lambda_g_p, lambda_l_q, lambda_s_q, lambda_l_p, lambda_s_p
    cdef double ignore, F_l_p
    cdef double tmp0, tmp1, value
    cdef double K_G00 = kg[0, 0]
    cdef double K_G01 = kg[0, 1]
    cdef double K_G10 = kg[1, 0]
    cdef double K_G11 = kg[1, 1]
    cdef double K_L00 = kl[0, 0]
    cdef double K_L01 = kl[0, 1]
    cdef double K_L10 = kl[1, 0]
    cdef double K_L11 = kl[1, 1]

    for q_idx in range(nq):
        p_q = 0.0
        s_q = 0.0
        vs_q0 = 0.0
        vs_q1 = 0.0
        for i in range(scalar_dim):
            p_q += phi[q_idx, i] * p_loc[i]
            s_q += phi[q_idx, i] * s_loc[i]
            vs_q0 += phi[q_idx, i] * vs_loc[i]
            vs_q1 += phi[q_idx, i] * vs_loc[scalar_dim + i]

        vg_q0 = 0.0
        vg_q1 = 0.0
        for r in range(rt_dim):
            vg_q0 += rt[q_idx, r, 0] * vg_loc[r]
            vg_q1 += rt[q_idx, r, 1] * vg_loc[r]

        lambda_g_q = _lambda_g(s_q, lambda_g_b)
        lambda_g_p = _lambda_g_prime(s_q, lambda_g_b)
        _lambda_l_and_s_eval(
            s_q,
            saturation_floor,
            sc,
            a,
            m,
            R,
            ps_view,
            qs_view,
            &lambda_l_q,
            &lambda_s_q,
        )
        _lambda_l_and_s_prime_eval(
            s_q,
            saturation_floor,
            sc,
            a,
            m,
            R,
            ps_prime_view,
            qs_prime_view,
            &lambda_l_p,
            &lambda_s_p,
        )
        _F_l_eval(p_q, P_gw, pressure_floor, &ignore, &F_l_p)

        value = kG_min * p_q * lambda_g_q
        if value < gamma_g:
            gamma_g = value
        value = kL_min * lambda_s_q
        if value < gamma_s:
            gamma_s = value

        tmp0 = K_G00 * (lambda_g_q * vg_q0) + K_G01 * (lambda_g_q * vg_q1)
        tmp1 = K_G10 * (lambda_g_q * vg_q0) + K_G11 * (lambda_g_q * vg_q1)
        value = sqrt(tmp0 * tmp0 + tmp1 * tmp1)
        if value > M_GP:
            M_GP = value

        tmp0 = K_G00 * (p_q * lambda_g_p * vg_q0) + K_G01 * (p_q * lambda_g_p * vg_q1)
        tmp1 = K_G10 * (p_q * lambda_g_p * vg_q0) + K_G11 * (p_q * lambda_g_p * vg_q1)
        value = sqrt(tmp0 * tmp0 + tmp1 * tmp1)
        if value > M_GS:
            M_GS = value

        tmp0 = K_L00 * (lambda_l_p * vg_q0 + lambda_s_p * vs_q0) + K_L01 * (lambda_l_p * vg_q1 + lambda_s_p * vs_q1)
        tmp1 = K_L10 * (lambda_l_p * vg_q0 + lambda_s_p * vs_q0) + K_L11 * (lambda_l_p * vg_q1 + lambda_s_p * vs_q1)
        value = sqrt(tmp0 * tmp0 + tmp1 * tmp1)
        if value > M_LS:
            M_LS = value

        value = kL_norm * fabs(lambda_l_q)
        if value > M_LG:
            M_LG = value

        if active_cell != 0.0:
            value = fabs(F_l_p)
            if value > M_F:
                M_F = value

    return gamma_g, gamma_s, M_GP, M_GS, M_LS, M_LG, M_F


cpdef tuple parameter_estimates_outlet_edge(
    double K_L11,
    double kL_norm,
    cnp.ndarray[cnp.float64_t, ndim=1] T_loc,
    cnp.ndarray[cnp.float64_t, ndim=1] V_G_loc,
    cnp.ndarray[cnp.float64_t, ndim=2] trace_basis,
    cnp.ndarray[cnp.float64_t, ndim=2] rt_trace,
    cnp.ndarray[cnp.float64_t, ndim=1] weights,
    double saturation_floor,
    double sc,
    double a,
    double m,
    double R,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] ps_prime_coeffs,
    cnp.ndarray[cnp.float64_t, ndim=1] qs_prime_coeffs,
):
    cdef cnp.float64_t[:] t_loc = T_loc
    cdef cnp.float64_t[:] vg_loc = V_G_loc
    cdef cnp.float64_t[:, :] psi = trace_basis
    cdef cnp.float64_t[:, :] rt = rt_trace
    cdef cnp.float64_t[:] edge_weights = weights
    cdef cnp.float64_t[:] ps_view = ps_coeffs
    cdef cnp.float64_t[:] qs_view = qs_coeffs
    cdef cnp.float64_t[:] ps_prime_view = ps_prime_coeffs
    cdef cnp.float64_t[:] qs_prime_view = qs_prime_coeffs
    cdef Py_ssize_t nq = edge_weights.shape[0]
    cdef Py_ssize_t trace_dim = t_loc.shape[0]
    cdef Py_ssize_t rt_dim = vg_loc.shape[0]
    cdef Py_ssize_t q_idx, i, r
    cdef double eta_T = 0.0
    cdef double M_Gamma = 0.0
    cdef double t_q, vg_q, lambda_l_q, lambda_l_p, ignore, coeff, value

    for q_idx in range(nq):
        t_q = 0.0
        vg_q = 0.0
        for i in range(trace_dim):
            t_q += psi[q_idx, i] * t_loc[i]
        for r in range(rt_dim):
            vg_q += rt[q_idx, r] * vg_loc[r]
        _lambda_l_and_s_eval(
            t_q,
            saturation_floor,
            sc,
            a,
            m,
            R,
            ps_view,
            qs_view,
            &lambda_l_q,
            &ignore,
        )
        _lambda_l_and_s_prime_eval(
            t_q,
            saturation_floor,
            sc,
            a,
            m,
            R,
            ps_prime_view,
            qs_prime_view,
            &lambda_l_p,
            &ignore,
        )
        coeff = K_L11 * lambda_l_p * vg_q
        value = -coeff
        if value > eta_T:
            eta_T = value
        value = kL_norm * fabs(lambda_l_q)
        if value > M_Gamma:
            M_Gamma = value
    return eta_T, M_Gamma


cpdef void assemble_trace_regularization_edge(
    double nu,
    cnp.ndarray[cnp.float64_t, ndim=2] rt_trace,
    cnp.ndarray[cnp.float64_t, ndim=1] weights,
    cnp.ndarray[cnp.float64_t, ndim=2] local,
):
    cdef cnp.float64_t[:, :] rt = rt_trace
    cdef cnp.float64_t[:] edge_weights = weights
    cdef cnp.float64_t[:, :] out_local = local
    cdef Py_ssize_t nq = edge_weights.shape[0]
    cdef Py_ssize_t rt_dim = out_local.shape[0]
    cdef Py_ssize_t q_idx, i, j
    cdef double weight

    _zero_2d(out_local)
    for q_idx in range(nq):
        weight = edge_weights[q_idx] * nu
        for i in range(rt_dim):
            for j in range(rt_dim):
                out_local[i, j] += weight * rt[q_idx, i] * rt[q_idx, j]
