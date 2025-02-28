import numpy as np


def lm_g(s, b, m):
    return (1 - s)**b*(1 - s**(1/m))**(2*m)


def lm_g_prime(s, b, m):
    term = 1 - s**(1/m)
    num = term**(2*m)
    return (
        -b*(1 - s)**b*num/(1 - s)
        - 2*s**(1/m)*(1 - s)**b*num/(s*term)
        )


def lm_g_primeprime(s, b, m):
    return (1 - s)**b*(1 - s**(1/m))**(2*m)*(
        b*(b - 1)/(s - 1)**2
        + 4*b*s**(1/m)/(s*(s - 1)*(s**(1/m) - 1))
        + 2*s**(1/m)*(
            2*s**(1/m)/(s**(1/m) - 1)
            - 1 - s**(1/m)/(m*(s**(1/m) - 1)) + 1/m
            )/(s**2*(s**(1/m) - 1))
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
    return -R*(-1 + s**(-1/m))**(1 - m)*(1-m)/(
        m*s*(1 - s**(1/m))
    )


def p_c_primeprime_below_cut(s, R, m):
    return (
        R*s**(-1/m)*(-1 + s**(-1/m))**(1 - m)*(m-1)*(
            1 + 1/m + s**(-1/m)*(m-1)/(m*(1 - s**(-1/m)))
            + s**(-1/m)/(m*(1 - s**(-1/m)))
        )/(m*s*s*(1 - s**(-1/m)))
    )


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


class VGM_Expressions:
    def __init__(self, a=0.5, b=0.5, m=0.59, R=0.0089, sc=0.995):
        self.a = a
        self.b = b
        self.m = m
        self.R = R
        self.sc = sc

        self.ps = np.poly1d(self.get_coeffs_lml()[::-1])
        self.qs = np.poly1d(self.get_coeffs_pc()[::-1])

    def get_coeffs_lml(self):
        sc = self.sc
        sc2 = sc*sc
        sc3 = sc2*sc
        X = np.array([
            [1., 1., 1., 1., 1.],
            [1., sc, sc2, sc3, sc2*sc2],
            [0., 1., 2.*sc, 3.*sc2, 4.*sc3],
            [0., 0., 2., 6.*sc, 12*sc2],
            [0., 0., 2., 6., 12.],
        ])
        B = np.array([
            1.,
            lm_l_below_cut(sc, self.a, self.m),
            lm_l_prime_below_cut(sc, self.a, self.m),
            lm_l_primeprime_below_cut(sc, self.a, self.m),
            0.   # second derivative at s == 1 is 0
        ], dtype=float)
        return np.linalg.solve(X, B)

    def get_coeffs_pc(self):
        sc = self.sc
        sc2 = sc*sc
        sc3 = sc2*sc
        sc4 = sc2*sc2
        X = np.array([
            [1., 1., 1., 1., 1., 1.],
            [1., sc, sc2, sc3, sc4, sc4*sc],
            [0., 1., 2.*sc, 3.*sc2, 4.*sc3, 5.*sc4],
            [0., 0., 2., 6.*sc, 12*sc2, 20.*sc3],
            [0., 0., 0., 6., 24.*sc, 60.*sc2],
            [0., 0., 0., 6., 24., 60.]
        ])
        B = np.array([
            0.,
            p_c_below_cut(sc, self.R, self.m),
            p_c_prime_below_cut(sc, self.R, self.m),
            p_c_primeprime_below_cut(sc, self.R, self.m),
            p_c_prime3_below_cut(sc, self.R, self.m),
            0.
        ], dtype=float)
        return np.linalg.solve(X, B)

    def p_c(self, s: np.array):
        conditions = [s <= self.sc, s > self.sc]
        choices = [p_c_below_cut(s, self.R, self.m), self.qs(s)]
        return np.select(conditions, choices)

    def p_c_p(self, s: np.array):
        poly = np.polyder(self.qs)
        conditions = [s <= self.sc, s > self.sc]
        choices = [p_c_prime_below_cut(s, self.R, self.m), poly(s)]
        return np.select(conditions, choices)

    def p_c_pp(self, s: np.array):
        poly = np.polyder(self.qs, m=2)
        conditions = [s <= self.sc, s > self.sc]
        choices = [p_c_primeprime_below_cut(s, self.R, self.m), poly(s)]
        return np.select(conditions, choices)

    def lm_l(self, s: np.array):
        conditions = [s <= self.sc, s > self.sc]
        choices = [lm_l_below_cut(s, self.a, self.m), self.ps(s)]
        return np.select(conditions, choices)

    def lm_l_p(self, s: np.array):
        poly = np.polyder(self.ps)
        conditions = [s <= self.sc, s > self.sc]
        choices = [lm_l_prime_below_cut(s, self.a, self.m), poly(s)]
        return np.select(conditions, choices)

    def lm_l_pp(self, s: np.array):
        poly = np.polyder(self.ps, m=2)
        conditions = [s <= self.sc, s > self.sc]
        choices = [lm_l_primeprime_below_cut(s, self.a, self.m), poly(s)]
        return np.select(conditions, choices)

    def lm_g(self, s):
        return lm_g(s, self.b, self.m)

    def lm_g_p(self, s):
        return lm_g_prime(s, self.b, self.m)

    def lm_g_pp(self, s):
        return lm_g_primeprime(s, self.b, self.m)

    def lml_pcp(self, s):
        return self.lm_l(s)*self.p_c_p(s)

    def lml_pcp_p(self, s):
        return self.lm_l(s)*self.p_c_pp(s) + self.lm_l_p(s)*self.p_c_p(s)
