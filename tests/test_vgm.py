from sympy.abc import a, b, R
from sympy import diff
from sympy import Symbol
from sympy import simplify
import numpy as np

m = Symbol('m', positive=True, real=True)
s = Symbol('s', positive=True, real=True)
n = 1/(1 - m)
lm_l = s**a*(1 - (1 - s**(1/m))**m)**2
lm_g = (1 - s)**b*(1 - s**(1/m))**(2*m)
p_c = R*(1/s**(1/m) - 1)**(1/n)


def test_lml():
    from src.van_genuchten_m import lm_l_below_cut as f
    assert simplify(f(s, a, m) - lm_l) == 0


def test_lmg():
    from src.van_genuchten_m import lm_g as f
    assert simplify(f(s, b, m) - lm_g) == 0


def test_pc():
    from src.van_genuchten_m import p_c_below_cut as f
    assert simplify(f(s, R, m) - p_c) == 0


def test_pcp():
    from src.van_genuchten_m import p_c_prime_below_cut as f
    assert simplify(f(s, R, m)*(-1 + s**(-1/m))
                    - (-1 + s**(-1/m))*diff(p_c, s)) == 0


def test_lmlp():
    from src.van_genuchten_m import lm_l_prime_below_cut as f
    assert simplify(f(s, a, m) - diff(lm_l, s)) == 0


def test_pcpp():
    from src.van_genuchten_m import p_c_primeprime_below_cut as f
    print(simplify(f(s, R, m) / diff(p_c, s, s)))
    assert simplify(f(s, R, m) - diff(p_c, s, s)) == 0


def test_lmlpp():
    from src.van_genuchten_m import lm_l_primeprime_below_cut as f
    assert simplify(f(s, a, m) - diff(lm_l, s, s)) == 0


def test_lml_coeffs():
    from src.van_genuchten_m import VGM_Expressions, lm_l_below_cut
    from src.van_genuchten_m import lm_l_prime_below_cut, lm_l_primeprime_below_cut

    kls = VGM_Expressions()
    ps = kls.get_coeffs_lml()
    sc2 = kls.sc*kls.sc
    sc3 = kls.sc*sc2
    assert np.isclose(1., ps[0] + ps[1] + ps[2] + ps[3] + ps[4])
    assert np.isclose(ps[0] + ps[1]*kls.sc + ps[2]*sc2
                      + ps[3]*sc3 + ps[4]*sc3*kls.sc,
                      lm_l_below_cut(kls.sc, kls.a, kls.m))
    assert np.isclose(ps[1] + 2.*ps[2]*kls.sc
                      + 3.*ps[3]*sc2 + 4.*ps[4]*sc3,
                      lm_l_prime_below_cut(kls.sc, kls.a, kls.m))
    assert np.isclose(2.*ps[2]
                      + 6.*ps[3]*kls.sc + 12.*ps[4]*sc2,
                      lm_l_primeprime_below_cut(kls.sc, kls.a, kls.m))


def test_pc_coeffs():
    from src.van_genuchten_m import VGM_Expressions, p_c_below_cut
    from src.van_genuchten_m import p_c_prime_below_cut, p_c_primeprime_below_cut

    kls = VGM_Expressions()
    ps = kls.get_coeffs_pc()
    sc2 = kls.sc*kls.sc
    sc3 = kls.sc*sc2
    sc4 = kls.sc*sc3
    print(ps[0] + ps[1] + ps[2] + ps[3] + ps[4] + ps[5])
    assert np.abs(ps[0] + ps[1] + ps[2] + ps[3] + ps[4] + ps[5]<1e-7)
    l = ps[0] + ps[1]*kls.sc + ps[2]*sc2 + ps[3]*sc3 + ps[4]*sc4 + ps[5]*sc4*kls.sc
    r = p_c_below_cut(kls.sc, kls.R, kls.m)
    assert np.isclose(l, r, atol=1e-6, rtol=1e-8)
    assert np.isclose(ps[1] + 2.*ps[2]*kls.sc
                      + 3.*ps[3]*sc2 + 4.*ps[4]*sc3 + 5.*ps[5]*sc4,
                      p_c_prime_below_cut(kls.sc, kls.R, kls.m))
    assert np.isclose(2.*ps[2]
                      + 6.*ps[3]*kls.sc + 12.*ps[4]*sc2 + 20.*ps[5]*sc3,
                      p_c_primeprime_below_cut(kls.sc, kls.R, kls.m))


def test_lm_g():
    from src.van_genuchten_m import lm_g_prime, lm_g_primeprime 
    assert simplify(lm_g_prime(s, b, m) - diff(lm_g, s)) == 0
    assert simplify(lm_g_primeprime(s, b, m) - diff(lm_g, s, s)) == 0


def test_pc_ppp():
    from src.van_genuchten_m import p_c_prime3_below_cut
    assert simplify(p_c_prime3_below_cut(s, R, m) - diff(p_c, s, s, s)) == 0


if __name__ == '__main__':
    test_lml()
    test_lmg()
    test_pc()
    test_pcp()
    test_lmlp()
    test_pcpp()
    test_lmlpp()
    test_lml_coeffs()
    test_pc_coeffs()
    test_pc_ppp()
