import numpy as np
from src.units import (
    celcius_to_kelvin, psig_to_Pa,
    inches_to_meters, R_SI_UNITS,
    bar_to_Pa, GPU_to_SI)
from src.van_genuchten_m import VGM_Expressions


def get_default_matrix(K):
    import ufl
    if K is None:
        return ufl.Identity(2)
    elif isinstance(K, np.ndarray):
        return ufl.as_matrix(K)
    else:
        raise Exception("Type {} not accounted for in K".format(type(K)))


def get_p_wg(T):
    """Get saturation pressure of water

    Note
    ----
    Quadratic used for fit over small regime


    Parameters
    ----------
    T : float
        temperature in kelvin

    Returns
    -------
    float
        saturation pressure of water
    """
    a1 = 875278.  # Pa
    a2 = -5958.08  # Pa/K
    a3 = 10.18  # Pa/K/K
    return a1 + a2*T + a3*T*T


def maximum_real_root(a3, a2, a1, a0):
    """Computes maximum real root
    of cubic a3*x^3 + a2*x^2 + a1*x + a0 = 0

    """
    A = a2 / a3
    B = a1 / a3
    C = a0 / a3
    p = (-A * A / 3 + B) / 3
    q = (9 * A * B - 2 * A * A * A - 27 * C) / 54
    disc = q*q + p*p*p
    if (disc > 0):
        h = q + np.sqrt(disc)
        y = np.abs(h) ** (1 / 3)
        if (h < 0):
            y = -y
        return y - p / y - A / 3
    else:
        theta = np.atan(np.sqrt(-disc) / q)
        c1 = np.cos(theta / 3)
        if (q < 0):
            s1 = np.sin(theta / 3)
            c1 = (c1 - s1 * np.sqrt(3)) / 2
        z1 = 2 * np.sqrt(-p) * c1 - A / 3
        m = A + z1
        r = np.sqrt(m * m - 4 * (B + m * z1))
        z2 = (-m + r) / 2
        z3 = (-m - r) / 2
        return np.max([z1, z2, z3])


def compute_Z_RK(Tr, Pr):
    """Get compressibility factor from Redlich-Kwong

    Parameters
    ----------
    T : float
        temperature in kelvin
    P : float
        pressure in pa
    a : float
        gas parameter
    b : float
        gas parameter

    Returns
    -------
    float
        compressibility factor
    """
    A = 0.42747*Pr/Tr**2.5
    B = 0.08664*Pr/Tr
    r = A*B
    q = B*B + B - A
    return maximum_real_root(1, -1, -q, -r)


def compute_Z_virial(T, P):
    """Get compressibility factor from virial
    using mean parameters for propane/propylene

    Parameters
    ----------
    T : float
        temperature in kelvin
    P : float
        pressure in pa

    Returns
    -------
    float
        compressibility factor
    """
    a0, b0, c0 = 0.083, 0.422, 1.6
    a1, b1, c1 = 0.139, 0.172, 4.2
    w, Tc, Pc = 0.145, 368., 4.4e6

    Tr = T/Tc
    Pr = P/Pc
    Z = 1 + Pr/Tr*(
        a0 - b0*pow(Tr, -c0)
        + w*(a1 - b1*pow(Tr, -c1))
    )
    return Z


class Parameters:
    def __init__(self, Q=30., c_in_o=0.5,
                 c_in_w=0., p_r=psig_to_Pa(140.),
                 T_in=celcius_to_kelvin(50.),
                 p_out=psig_to_Pa(2.),
                 p_w=psig_to_Pa(34.),
                 t_w=celcius_to_kelvin(50.),
                 pi_o_GPU=95.,
                 pi_a_GPU=5.,
                 pi_w_GPU=1600) -> None:
        """Initialize

        Parameters
        ----------
        Q : float, optional
            feed flow rate SLPM, by default 30.
        c_in : float, optional
            feed composition olefin, by default 0.5
        p_r : float, optional
            retentate pressure Pa, by default psig_to_Pa(150.)
        t_fin : float, optional
            feed temperature in K, by default celcius_to_kelvin(50.)
        p_out : float, optional
            outlet permeate pressure, by default psig_to_Pa(10.)
        p_w : float, optional
            inlet pressure of water, by default psig_to_Pa(28.)
        t_w : float, optional
            inlet temperature of liquid, by default celcius_to_kelvin(50.)
        """
        self.Tc_propane = 369.8  # K
        self.Tc_propylene = 365.57  # K
        self.Pc_propane = 4.23e6  # Pa
        self.Pc_propylene = 4.66e6  # Pa
        self.Pc = (
            self.Pc_propane + self.Pc_propylene
        )/2.
        self.Tc = (
            self.Tc_propane + self.Tc_propylene
        )/2.
        self.alpha = 0.42747*R_SI_UNITS*R_SI_UNITS*self.Tc**2.5/self.Pc
        self.beta = 0.08664*R_SI_UNITS*self.Tc/self.Pc

        self.c_in_o = c_in_o
        self.c_in_w = c_in_w
        self.p_r = p_r
        self.T_in = T_in
        self.Z_in = compute_Z_RK(T_in/self.Tc, p_r/self.Pc)
        # print("Z_in is: ", self.Z_in)
        self.Q = Q
        self.p_out = p_out
        self.p_w = p_w
        self.t_w = t_w
        self.pp_w = get_p_wg(T_in)

        # see properties/viscosity.py for details on viscosity params
        self.v2o, self.v1o = -0.0006855045021126581, 0.3187278723595441
        self.v2a, self.v1a = -0.0005736905915648217, 0.2938889873604018
        self.v2w, self.v1w = 2.974142769065173e-05, -0.007776019124832266
        self.v2o *= 1e6
        self.v1o *= 1e6
        self.v2a *= 1e6
        self.v1a *= 1e6
        self.v2w *= 1e6
        self.v1w *= 1e6

        self.k_f = np.array([
            [1e-8, 0.],
            [0., 1e-8]
        ])
        self.k_g = np.array([
            [1e-10, 0.],
            [0., 8e-10]
        ])
        self.k_l = np.array([
            [1e-10, 0.],
            [0., 5e-11]
        ])
        self.D_f = 5e-4  # meters times meters per second
        self.D_g = 5e-4  # meters times meters per second
        self.pi_o = GPU_to_SI(pi_o_GPU)
        self.pi_a = GPU_to_SI(pi_a_GPU)
        self.pi_w = GPU_to_SI(pi_w_GPU)
        self.length = inches_to_meters(30.)
        self.kf_T = 10.  # watts per meters per kelvin
        self.kg_T = 10.  # watts per meters per kelvin
        self.W_f = inches_to_meters(20./1000.)  # meters (20 mil = 20/1000 in)
        self.W_g = 2.*inches_to_meters(12./1000.)  # meters

        # specific heat capacities in J/mol/K
        self.a_fa = 23.78
        self.a_fo = 12.94
        self.a_gw = 33.67
        self.a_l = 72.58

        self.U = 10.  # W/m/m/K
        self.d_l = 55000.  # mol/m3 at 40 deg C from NIST webbok
        self.dh = 43000.  # enthalpy of vaporization of water.
        # ^NOTE: this should really be dh at the inlet temperature
        self.r = bar_to_Pa(0.0990)
        self.cgw = get_p_wg(self.t_w)/self.p_out

        # derived parameters
        self.V = self.Q/60.*0.001*(self.T_in/273.15)*(101325./self.p_r)
        # m^3/s
        self.din_hat = self.p_r/(R_SI_UNITS*self.T_in*self.Z_in)
        self.dr_hat = self.p_r/(R_SI_UNITS*self.T_in)
        self.a_in = self.a_fa + self.c_in_o*(self.a_fo - self.a_fa)
        self.emm = self.V*self.din_hat/(self.W_f*self.length)

        self.scale()

    def scale(self):
        self.dimensionless_params_cp = [
            "K_f", "K_g", "K_l", "P_out",
            "P_w", "Pe_f", "Pe_g", "m",
            "R", "Sh", "sigma_a", "c_in_o",
            "c_in_w", "w",
            "sigma_w", 'cgw', 'Pfw',
            "nu2o", "nu1a", "nu2a", 'nu2w'
        ]
        Fhat = self.pi_o*self.p_r
        self.dimensionless_params = [
            'K_f', 'Sh', 'sigma_a', 'Pe_f', 'Pe_T',
            'Le', 'A_fo', 'A_fa', 'Z_in', 'sigma_w',
            'c_in_o', 'c_in_w', 'cgw', 'Pfw',
            "nu2o", "nu1a", "nu2a",
        ]
        # feed
        self.K_f = self.din_hat*self.p_r*self.v1o/(
            self.emm*self.length)*self.k_f
        self.Sh = self.din_hat*self.V/(
            Fhat*self.length*self.length)
        self.sigma_a = self.pi_a / self.pi_o
        self.sigma_w = self.pi_w / self.pi_o
        self.Pe_f = self.V/(self.D_f*self.W_f)
        self.Pe_T = self.length*R_SI_UNITS*self.emm/(
            self.kf_T)
        self.Le = self.U*self.length*self.length/(
            self.din_hat*self.V*R_SI_UNITS)
        self.A_fo = self.a_fo / R_SI_UNITS
        self.A_fa = self.a_fa / R_SI_UNITS
        self.Pfw = self.pp_w / self.p_r
        # viscosity
        self.nu2o = self.v2o*self.T_in/self.v1o
        self.nu1a = self.v1a/self.v1o
        self.nu2a = self.v2a*self.T_in/self.v1o

        # permeate side
        self.K_g = self.dr_hat*self.p_r*self.v1o/(
            self.emm*self.length
        )*self.k_g
        self.w = self.W_g/self.W_f
        self.P_w = self.p_w / self.p_r
        self.P_out = self.p_out / self.p_r
        self.R = self.r/self.p_r
        self.K_l = self.d_l*self.p_r*self.v1w/(
            self.emm*self.length)*self.k_l
        self.Pe_g = self.V/(self.W_f*self.D_g*self.Z_in)
        self.dH = self.dh/(R_SI_UNITS*self.T_in)
        self.E = 3.*self.alpha/(
            2.*self.beta*R_SI_UNITS*self.T_in*np.sqrt(self.T_in)
            )
        self.B_g = self.beta*self.dr_hat
        self.B_f = self.beta*self.din_hat
        self.kappa = self.kg_T/self.kf_T
        self.A_in = self.a_in / R_SI_UNITS
        self.T_w = self.t_w / self.T_in
        self.A_l = self.a_l / R_SI_UNITS
        vgm = VGM_Expressions()
        self.m = vgm.m
        self.nu2w = self.v2w*self.T_in/self.v1w
        self.dimensionless_params += [
            'K_g', 'w', 'P_w', 'P_out', 'R',
            'K_l', 'Pe_g', 'B_g', 'B_f',
            'dH', 'E', 'kappa', 'A_in',
            'T_w', 'm', 'A_l', 'nu2w'
        ]

        # other
        self.A_go = self.A_fo
        self.A_ga = self.A_fa
        self.A_gw = self.a_gw / R_SI_UNITS
        self.dimensionless_params += [
            'A_go', 'A_ga', 'A_gw'
        ]

    def print_dimensionless_params(self):
        for attr in sorted(self.dimensionless_params):
            value = getattr(self, attr)
            print(f"{attr} = ", value)

    def get_dimensionless_params_dict(self):
        return {
            key: getattr(self, key)
            for key in self.dimensionless_params
        }

    def get_dimensionless_cp_params_dict(self):
        return {
            key: getattr(self, key)
            for key in self.dimensionless_params_cp
        }
