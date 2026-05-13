"""Van Genuchten constitutive laws and derivative helpers."""

import numpy as np


VGM_TAIL_SC_G = 0.995
VGM_TAIL_Q = 2.0


def lm_g_below_cut(s, b, m):
    return (1 - s)**b*(1 - s**(1/m))**(2*m)


def lm_g_power_tail(s, b, m, sc_g=VGM_TAIL_SC_G, q=VGM_TAIL_Q):
    cutoff_value = lm_g_below_cut(sc_g, b, m)
    return cutoff_value*((1 - s)/(1 - sc_g))**q


def lm_g_vgm_tail(s, b, m, sc_g=VGM_TAIL_SC_G, q=VGM_TAIL_Q):
    values = np.asarray(s, dtype=float)
    return np.where(
        values <= sc_g,
        lm_g_below_cut(values, b, m),
        lm_g_power_tail(values, b, m, sc_g=sc_g, q=q),
    )


def lm_g_prime_below_cut(s, b, m):
    return -(1 - s)**(b - 1)*(1 - s**(1/m))**(2*m - 1)*(
        b*(1 - s**(1/m)) + 2*s**(1/m - 1)*(1 - s)
    )


def lm_g_primeprime_below_cut(s, b, m):
    return (1 - s)**b*(1 - s**(1/m))**(2*m)*(
        (b/(1 - s) + 2*s**(1/m - 1)/(1 - s**(1/m)))*(b/(1 - s) + 2*s**(1/m - 1)/(1 - s**(1/m)))
        - b/(1 - s)**2 - 2*(1/m - 1)*s**(1/m - 2)/(1 - s**(1/m))
        - 2/m*s**(2/m - 2)/(1 - s**(1/m))**2
    )


def lm_l_below_cut(s, a, m):
    return s**a*(1 - (1 - s**(1/m))**m)**2


def lm_l_prime_below_cut(s, a, m):
    den = 1 - (1 - s**(1/m))**m
    return (
        a*s**(a - 1)*den**2
        + 2*s**(a + 1/m - 1)*(1 - s**(1/m))**m*den/(
            1 - s**(1/m)
        )
    )


def lm_l_primeprime_below_cut(s, a, m):
    term = 1 - s**(1/m)
    return s**(a - 2)*(
        -4*a*m*s**(1/m)*term**(m + 3)*(term**m - 1)
        + a*m*(a - 1)*(s**(1/m) - 1)**4*(term**m - 1)**2
        - 2*s**(1/m)*term**(m + 2)*(
            -m*s**(1/m)*(2*term**m - 1)
            - m*term*(term**m - 1)
            + s**(1/m)*(term**m - 1) + term*(term**m - 1)
            )
        )/(m*term**4)


def p_c_below_cut(s, R, m):
    return R*(-1 + s**(-1/m))**(1 - m)


def p_c_prime_below_cut(s, R, m):
    return -R*(1/m-1)/(
        s**(1/m)*(1 - s**(1/m))**m
    )


def p_c_primeprime_below_cut(s, R, m):
    # return -R*(1/m-1)/(m*s**(1 + 1/m)*(1 - s**(1/m))**(m+1))*(
    #     s**(1/m)*(m+1) - 1
    # )
    return -R*(1-m)*(
        s**(1/m)*(m+1) - 1
    )/(m*m*s**(1 + 1/m)*(1 - s**(1/m))**(m+1))


def p_c_prime3_below_cut(s, R, m):
    term = 1 - 1/s**(1/m)
    return -R*(-1 + s**(-1/m))**(1 - m)*(m - 1)*(
        2 + 3/m + 3*(m - 1)/(m*s**(1/m)*term)
        + 3/(m*s**(1/m)*term)
        + m**(-2) + 3*(m - 1)/(m**2*s**(1/m)*term)
        + 3/(m**2*s**(1/m)*term)
        + (m - 1)**2/(m**2*s**(2/m)*term*term)
        + 3*(m - 1)/(m**2*s**(2/m)*term*term)
        + 2/(m**2*s**(2/m)*term*term)
        )/(m*s**3*s**(1/m)*term)


def negative_lml_pcp_below_cut(s, a, m, R):
    return -lm_l_below_cut(s, a, m)*p_c_prime_below_cut(s, R, m)


def negative_lmlpcp_p_below_cut(s, a, m, R):
    return -(
        lm_l_prime_below_cut(s, a, m)*p_c_prime_below_cut(s, R, m)
        + lm_l_below_cut(s, a, m)*p_c_primeprime_below_cut(s, R, m)
    )


def negative_lmlpcp_pp_below_cut(s, a, m, R):
    return -(
        lm_l_prime_below_cut(s, a, m)*p_c_primeprime_below_cut(s, R, m)
        + lm_l_primeprime_below_cut(s, a, m)*p_c_prime_below_cut(s, R, m)
        + lm_l_prime_below_cut(s, a, m)*p_c_primeprime_below_cut(s, R, m)
        + lm_l_below_cut(s, a, m)*p_c_prime3_below_cut(s, R, m)
    )


class VGM_Expressions:
    def __init__(self, a=0.5, b=0.5, m=0.59, R=0.0089, sc=0.995, q=0.5,
                 sc_g=0.3):
        self.a = a
        self.b = b
        self.m = m
        self.R = R
        self.sc = sc
        self.sc_g = sc_g
        self.q = q

        # estimate M1
        self.M1 = 5000  #lm_l_primeprime_below_cut(sc, self.a, self.m)
        self.M2 = 10000  #negative_lmlpcp_pp_below_cut(sc, self.a, self.m, self.R)

        self.ps_coeffs_ascending = self.get_coeffs_lml()
        self.qs_coeffs_ascending = self.get_coeffs_negativelmlpcp()
        self.rs_coeffs_ascending = self.get_coeffs_lmg()
        self.ps_coeffs_desc = self.ps_coeffs_ascending[::-1].copy()
        self.qs_coeffs_desc = self.qs_coeffs_ascending[::-1].copy()
        self.rs_coeffs_desc = self.rs_coeffs_ascending[::-1].copy()
        self.ps_prime_coeffs_desc = np.polyder(self.ps_coeffs_desc)
        self.qs_prime_coeffs_desc = np.polyder(self.qs_coeffs_desc)
        self.rs_prime_coeffs_desc = np.polyder(self.rs_coeffs_desc)
        self.ps_second_coeffs_desc = np.polyder(self.ps_coeffs_desc, m=2)
        self.qs_second_coeffs_desc = np.polyder(self.qs_coeffs_desc, m=2)
        self.rs_second_coeffs_desc = np.polyder(self.rs_coeffs_desc, m=2)

        self.ps = np.poly1d(self.ps_coeffs_desc)
        self.qs = np.poly1d(self.qs_coeffs_desc)
        self.rs = np.poly1d(self.rs_coeffs_desc)

    # def estimate_M1(self):
    #     fpstar = lm_l_prime_below_cut(self.sc, self.a, self.m)
    #     fppstar = lm_l_primeprime_below_cut(self.sc, self.a, self.m)
    #     return 2.*fppstar*(1. - self.sc) + fpstar

    # def estimate_M2(self):
    #     fpstar = negative_lmlpcp_p_below_cut(self.sc, self.a, self.m, self.R)
    #     fppstar = negative_lmlpcp_pp_below_cut(self.sc, self.a, self.m, self.R)
    #     return 2.*fppstar*(1. - self.sc) + fpstar

    def get_coeffs_lml(self):
        sc = self.sc
        sc2 = sc*sc
        sc3 = sc2*sc
        X = np.array([
            [1., sc, sc2, sc3, sc3*sc],
            [0., 1., 2.*sc, 3.*sc2, 4*sc3],
            [0., 0., 2., 6.*sc, 12.*sc2],
            [0., 0., 2., 6., 12.],
            [1., 1., 1., 1., 1.]
        ])
        B = np.array([
            lm_l_below_cut(sc, self.a, self.m),
            lm_l_prime_below_cut(sc, self.a, self.m),
            lm_l_primeprime_below_cut(sc, self.a, self.m),
            self.M1,   # second derivative at s == 1 is M1
            1.  # value at 1 is 1
        ], dtype=float)
        return np.linalg.solve(X, B)

    def get_coeffs_lmg(self):
        sc = self.sc_g
        sc2 = sc*sc
        sc3 = sc2*sc
        X = np.array([
            [1., sc, sc2, sc3, sc3*sc],
            [0., 1., 2.*sc, 3.*sc2, 4*sc3],
            [0., 0., 2., 6.*sc, 12.*sc2],
            [0., 1., 2., 3., 4.],
            [1., 1., 1., 1., 1.],
        ])
        B = np.array([
            lm_g_below_cut(sc, self.b, self.m),
            lm_g_prime_below_cut(sc, self.b, self.m),
            lm_g_primeprime_below_cut(sc, self.b, self.m),
            -2,   # derivative at s == 1 is this
            0.  # value at s=1 is 0
        ], dtype=float)
        return np.linalg.solve(X, B)

    def get_coeffs_negativelmlpcp(self):
        sc = self.sc
        sc2 = sc*sc
        sc3 = sc2*sc
        X = np.array([
            [1., sc, sc2, sc3],
            [0., 1., 2.*sc, 3.*sc2],
            [0., 0., 2., 6.*sc],
            [0., 0., 2., 6.],
        ])
        B = np.array([
            negative_lml_pcp_below_cut(sc, self.a, self.m, self.R),
            negative_lmlpcp_p_below_cut(sc, self.a, self.m, self.R),
            negative_lmlpcp_pp_below_cut(sc, self.a, self.m, self.R),
            self.M2   # derivative at s == 1 is M2
        ], dtype=float)
        return np.linalg.solve(X, B)

    def lm_l(self, s: np.array):
        conditions = [s <= self.sc, s > self.sc]
        choices = [lm_l_below_cut(s, self.a, self.m), np.polyval(self.ps_coeffs_desc, s)]
        return np.select(conditions, choices)

    def lm_g(self, s: np.array):
        conditions = [s <= self.sc_g, s > self.sc_g]
        choices = [lm_g_below_cut(s, self.b, self.m), np.polyval(self.rs_coeffs_desc, s)]
        return np.select(conditions, choices)

    def lm_l_pp(self, s: np.array):
        conditions = [s <= self.sc, s > self.sc]
        choices = [lm_l_primeprime_below_cut(s, self.a, self.m), np.polyval(self.ps_second_coeffs_desc, s)]
        return np.select(conditions, choices)

    def lm_l_p(self, s: np.array):
        conditions = [s <= self.sc, s > self.sc]
        choices = [lm_l_prime_below_cut(s, self.a, self.m), np.polyval(self.ps_prime_coeffs_desc, s)]
        return np.select(conditions, choices)

    def lm_g_p(self, s: np.array):
        conditions = [s <= self.sc_g, s > self.sc_g]
        choices = [lm_g_prime_below_cut(s, self.b, self.m), np.polyval(self.rs_prime_coeffs_desc, s)]
        return np.select(conditions, choices)

    def lm_g_pp(self, s: np.array):
        conditions = [s <= self.sc_g, s > self.sc_g]
        choices = [lm_g_primeprime_below_cut(s, self.b, self.m), np.polyval(self.rs_second_coeffs_desc, s)]
        return np.select(conditions, choices)

    def negative_lml_pcp(self, s):
        conditions = [s <= self.sc, s > self.sc]
        choices = [
            negative_lml_pcp_below_cut(s, self.a, self.m, self.R),
            np.polyval(self.qs_coeffs_desc, s)
        ]
        return np.select(conditions, choices)

    def negative_lml_pcp_p(self, s):
        conditions = [s <= self.sc, s > self.sc]
        choices = [
            negative_lmlpcp_p_below_cut(s, self.a, self.m, self.R),
            np.polyval(self.qs_prime_coeffs_desc, s)
        ]
        return np.select(conditions, choices)

    def negative_lml_pcp_pp(self, s):
        conditions = [s <= self.sc, s > self.sc]
        choices = [
            negative_lmlpcp_pp_below_cut(s, self.a, self.m, self.R),
            np.polyval(self.qs_second_coeffs_desc, s)
        ]
        return np.select(conditions, choices)
