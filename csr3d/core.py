import numpy as np
from numba import float64, njit, vectorize
from numpy import abs, cbrt, cos, sign, sin, sqrt
from scipy.optimize import root_scalar

import csr3d.special as my_ss

# ----------------------------------------------
# Alpha calc (old method)


def alpha_where_z_not_zero(x, y, z, gamma):
    """

    Eq. (6) from Ref[X] using the solution in
    Eq. (A4) from Ref[1]


    """

    beta2 = 1 - 1 / gamma**2

    # Terms of the depressed quartic equation
    eta = -6 * z / (beta2 * (1 + x))
    nu = 3 * (1 / beta2 - 1 - x) / (1 + x)
    zeta = (3 / 4) * (4 * z**2 / beta2 - x**2 - y**2) / (1 + x)

    # Omega calc and cube root
    temp = eta**2 / 16 - zeta * nu / 6 + nu**3 / 216
    Omega = temp + sqrt(temp**2 - (zeta / 3 + nu**2 / 36) ** 3)
    omega3 = cbrt(Omega)

    # Eq. (A2) from Ref[1]
    m = -nu / 3 + (zeta / 3 + nu**2 / 36) / omega3 + omega3

    arg1 = np.sqrt(2 * abs(m))
    arg2 = -2 * (m + nu)
    arg3 = 2 * eta / arg1

    zsign = sign(z)

    return (zsign * arg1 + sqrt(abs(arg2 - zsign * arg3))) / 2


def alpha_where_z_equals_zero(x, y, gamma):
    """
    Evaluate alpha(x, y, z) when z is zero.
    Eq. (6) from Ref[1] simplifies to a quadratic equation for alpha^2.
    """
    beta2 = 1 - 1 / gamma**2

    # b = 3 * (1/beta2 - 1 - x) / (1+x)
    b = 3 * (1 - beta2 - beta2 * x) / beta2 / (1 + x)
    c = -3 * (x**2 + y**2) / (4 * (1 + x))

    root1 = (-b + sqrt(b**2 - 4 * c)) / 2
    # root2 = (-b - np.sqrt(b**2 - 4*c))/2
    # since b>0, root2 is always negative and discarded

    return sqrt(root1)


def old_alpha(x, y, z, gamma):
    """
    Retarded angle alpha

    Eq. (6) from Ref[X] using the solution in
    Eq. (A4) from Ref[1]


    """

    on_x_axis = z == 0
    # Check for scalar, then return the normal functions
    if not isinstance(z, np.ndarray):
        if on_x_axis:
            return alpha_where_z_equals_zero(x, y, gamma)
        else:
            return alpha_where_z_not_zero(x, y, z, gamma)
    # Array z
    out = np.empty(z.shape)
    ix1 = np.where(on_x_axis)
    ix2 = np.where(~on_x_axis)

    if len(ix1) == 0:
        print("ix1:", ix1)
        print(z)
    # Check for arrays
    if isinstance(x, np.ndarray):
        x1 = x[ix1]
        x2 = x[ix2]
    else:
        x1 = x
        x2 = x
    if isinstance(y, np.ndarray):
        y1 = y[ix1]
        y2 = y[ix2]
    else:
        y1 = y
        y2 = y

    out[ix1] = alpha_where_z_equals_zero(x1, y1, gamma)
    out[ix2] = alpha_where_z_not_zero(x2, y2, z[ix2], gamma)
    return out


@np.vectorize
def alpha_exact(x, y, z, gamma):
    """
    Exact alpha calculation using numerical root finding.


    Eq. (5) from Ref[X]
    """
    beta = sqrt(1 - 1 / gamma**2)

    def f(a):
        return a - beta / 2 * np.sqrt(x**2 + y**2 + 4 * (1 + x) * np.sin(a) ** 2) - z

    res = root_scalar(f, bracket=(-1, 1))

    return res.root


# ----------------------------------------------
# Numba


@vectorize([float64(float64, float64, float64, float64)])
def alpha(x, y, z, gamma):
    """
    Numba vectorized form of alpha.
    See: https://numba.pydata.org/numba-doc/dev/user/vectorize.html


    Eq. (6) from Ref[X] using the solution in
    Eq. (A4) from Ref[1]


    """

    beta2 = 1 - 1 / gamma**2

    if z == 0:
        # Quadratic solution

        b = 3 * (1 - beta2 - beta2 * x) / beta2 / (1 + x)
        c = -3 * (x**2 + y**2) / (4 * (1 + x))

        root1 = (-b + np.sqrt(b**2 - 4 * c)) / 2

        return np.sqrt(root1)

    # Quartic solution

    # Terms of the depressed quartic equation
    eta = -6 * z / (beta2 * (1 + x))
    nu = 3 * (1 / beta2 - 1 - x) / (1 + x)
    zeta = (3 / 4) * (4 * z**2 / beta2 - x**2 - y**2) / (1 + x)

    # Omega calc and cube root
    temp = eta**2 / 16 - zeta * nu / 6 + nu**3 / 216
    Omega = temp + np.sqrt(temp**2 - (zeta / 3 + nu**2 / 36) ** 3)
    # omega3 = np.cbrt(Omega) # Not supported in Numba! See: https://github.com/numba/numba/issues/5385
    omega3 = Omega ** (1 / 3)

    # Eq. (A2) from Ref[1]
    m = -nu / 3 + (zeta / 3 + nu**2 / 36) / omega3 + omega3

    arg1 = np.sqrt(2 * abs(m))
    arg2 = -2 * (m + nu)
    arg3 = 2 * eta / arg1

    zsign = np.sign(z)

    return (zsign * arg1 + np.sqrt(abs(arg2 - zsign * arg3))) / 2


@vectorize([float64(float64, float64, float64, float64)], target="parallel")
def psi_s(x, y, z, gamma):
    """

    Numba, parallel

    Eq. 24 from Ref[X] without the prefactor e beta^2 / (2 rho^2)
    """

    # Check for the origin
    if x == 0 and y == 0 and z == 0:
        return 0

    beta2 = 1 - 1 / gamma**2
    beta = sqrt(beta2)

    alp = alpha(x, y, z, gamma)
    kap = 2 * (alp - z) / beta  # Simpler form of kappa
    # kap = sqrt(x**2 + y**2 + 4*(1+x) * sin(alp)**2)

    psi_s_out = (cos(2 * alp) - 1 / (1 + x)) / (kap - beta * (1 + x) * sin(2 * alp))

    # Add SC term
    psi_s_out += -1 / ((gamma**2 - 1) * (1 + x) * (kap - beta * (1 + x) * sin(2 * alp)))

    return psi_s_out


# ----------------------------------------------
# Transverse potentials
#
# These are the potentials of the full transverse Lorentz force in the curved frame,
#
#   (1+x) (Ex - beta*By) = (e beta^2 / rho^2) * d(psi_x)/dz / 2       see Fx_case_B
#   (1+x) (Ey + beta*Bx) = (e beta^2 / rho^2) * d(psi_y)/dz / 2       see Fy_case_B
#
# where x, y, z are the scaled chi, zeta, xi of Ref[1]. The forces are the ones used in
# C.E. Mayes, https://www.osti.gov/servlets/purl/1869907
#
# Ref[1] has the curvature factor (1+x) on the magnetic field only (Eqs. 17 and 19), so its psi_x and psi_y
# (Eqs. 24, 25 and B7) are different functions. Up to v0.2.0, psi_x, psi_xhat and psi_y reproduced those.
#
# The closed forms hold only for the radiation and space charge fields together.
#
# The algebra is in _psi_x_closed and _psi_y_closed. They use arithmetic only, so that the tests can
# evaluate the same expressions in extended precision through their .py_func attribute.


@njit(error_model="numpy")
def _psi_x_closed(x, y, kap, sin2a, cos2a, F, E, xy, beta, beta2):
    xp = 1 + x
    y2 = y * y
    p = x * (2 + x)
    d1 = x * x + y2
    d2 = (2 + x) * (2 + x) + y2
    den = kap * kap - beta2 * (xp * sin2a) * (xp * sin2a)

    out = (1 / xp + beta2) * F / (beta2 * xy)
    out += ((p - y2) / xp - beta2 * (p + y2)) * E / (beta2 * d2 * xy)
    out += ((1 + y2) / xp - beta2 + (beta2 * xp - 1) * cos2a) / (beta * den)
    out += (
        kap
        * sin2a
        * (
            2 * (p - y2)
            + beta2 * ((p + y2) * (d1 - xp * xp) - 2 * (p - y2))
            + beta2 * beta2 * xp * (p - y2)
            + beta2 * xp * (beta2 * xp * (p + y2) - (p - y2)) * cos2a
        )
        / (beta2 * d1 * d2 * den)
    )
    return xp * out


@njit(error_model="numpy")
def _psi_y_closed(x, y, kap, sin2a, cos2a, F, E, xy, beta, beta2):
    xp = 1 + x
    y2 = y * y
    d1 = x * x + y2
    d2 = (2 + x) * (2 + x) + y2
    f = 2 + 2 * x + d1
    den = kap * kap - beta2 * (xp * sin2a) * (xp * sin2a)

    out = F / (xp * xy)
    out += (2 - beta2 * (2 + d1 / xp)) * E / (beta2 * d2 * xy)
    out += (beta2 * cos2a - 1) / (beta * den)
    out += (
        kap
        * sin2a
        * (
            4 * xp
            - beta2 * (xp * f + 4 * xp + 2 * d1)
            + 2 * beta2 * beta2 * xp * xp
            + beta2 * xp * (beta2 * f - 2 * xp) * cos2a
        )
        / (beta2 * d1 * d2 * den)
    )
    return xp * y * out


@vectorize([float64(float64, float64, float64, float64)])
def psi_x(x, y, z, gamma):
    """
    Potential of the horizontal force (1+x) (Ex - beta*By), without the prefactor e beta^2 / (2 rho^2).

    Radiation and space charge. See the derivation in docs/derivation.md.
    """

    beta2 = 1 - 1 / gamma**2
    beta = sqrt(beta2)

    alp = alpha(x, y, z, gamma)
    kap = 2 * (alp - z) / beta  # Simpler form of kappa

    xy = np.sqrt(x**2 + y**2)
    arg2 = -4 * (1 + x) / xy**2

    # Use my numba wrapped routines
    # Incomplete elliptic integral of the first kind K(phi, m), also called F(phi, m)
    F = my_ss.ellipkinc(alp, arg2)
    # Incomplete elliptic integral of the second kind E(phi, m)
    E = my_ss.ellipeinc(alp, arg2)

    return _psi_x_closed(x, y, kap, sin(2 * alp), cos(2 * alp), F, E, xy, beta, beta2)


@vectorize([float64(float64, float64, float64, float64)])
def psi_phi(x, y, z, gamma):
    """

    Psi_phi from Eq. 24 from Ref[X] without the prefactor e beta^2 / (2 rho^2)
    """

    beta2 = 1 - 1 / gamma**2

    alp = alpha(x, y, z, gamma)
    xy2 = x**2 + y**2
    xy = np.sqrt(xy2)

    arg2 = -4 * (x + 1) / xy2
    F = my_ss.ellipkinc(alp, arg2)

    psi_phi_out = (2 / beta2) * F / xy

    return psi_phi_out


@vectorize([float64(float64, float64, float64, float64)])
def psi_xhat(x, y, z, gamma):
    """
    psi_x - psi_phi, without the prefactor e beta^2 / (2 rho^2)

    This is the horizontal force less the potential term phi/rho, for use with a total energy variable.
    """
    return psi_x(x, y, z, gamma) - psi_phi(x, y, z, gamma)


@vectorize(
    [float64(float64, float64, float64, float64, float64, float64, float64)],
    target="parallel",
)
def psi_phi0(x, y, z, gamma, dx, dy, dz):
    """
    Same as psi_phi, but checks for evaluation on the z and x axes.

    Numba, parallel

    There are singularities along the z and x axes.
    This attempts to average them out.

    """

    # There are singularities along these axes.
    #
    if x == 0 and y == 0:
        # Along z axis
        # print('Along z axis')
        res = (
            psi_phi(-dx / 2, y, z, gamma) + psi_phi(dx / 2, y, z, gamma)
        ) / 2  # Average over x (same as CSR2D)

    elif y == 0 and z == 0:
        # Along x axis
        # print('Along x axis')
        res = (
            psi_phi(x, -dy / 2, z, gamma) + psi_phi(x, dy / 2, z, gamma)
        ) / 2  # Average over y

    else:
        res = psi_phi(x, y, z, gamma)

    return res


@vectorize(
    [float64(float64, float64, float64, float64, float64, float64, float64)],
    target="parallel",
)
def psi_x0(x, y, z, gamma, dx, dy, dz):
    """
    Same as psi_x, but checks for evaluation on the z and x axes.

    Numba, parallel

    There are singularities along the z and x axes.
    This attempts to average them out.

    """

    # There are singularities along these axes.
    #
    if x == 0 and y == 0:
        # Along z axis
        # print('Along z axis')
        res = (
            psi_x(-dx / 2, y, z, gamma) + psi_x(dx / 2, y, z, gamma)
        ) / 2  # Average over x (same as CSR2D)

    elif y == 0 and z == 0:
        # Along x axis
        # print('Along x axis')
        res = (
            psi_x(x, -dy / 2, z, gamma) + psi_x(x, dy / 2, z, gamma)
        ) / 2  # Average over y

    else:
        res = psi_x(x, y, z, gamma)

    return res


@vectorize(
    [float64(float64, float64, float64, float64, float64, float64, float64)],
    target="parallel",
)
def psi_xhat0(x, y, z, gamma, dx, dy, dz):
    """
    Same as psi_xhat, but checks for evaluation on the z and x axes.

    Numba, parallel

    There are singularities along the z and x axes.
    This attempts to average them out.

    """

    # There are singularities along these axes.
    #
    if x == 0 and y == 0:
        # Along z axis
        # print('Along z axis')
        res = (
            psi_xhat(-dx / 2, y, z, gamma) + psi_xhat(dx / 2, y, z, gamma)
        ) / 2  # Average over x (same as CSR2D)

    elif y == 0 and z == 0:
        # Along x axis
        # print('Along x axis')
        res = (
            psi_xhat(x, -dy / 2, z, gamma) + psi_xhat(x, dy / 2, z, gamma)
        ) / 2  # Average over y

    else:
        res = psi_xhat(x, y, z, gamma)

    return res


@vectorize([float64(float64, float64, float64, float64)])
def psi_y(x, y, z, gamma):
    """
    Potential of the vertical force (1+x) (Ey + beta*Bx), without the prefactor e beta^2 / (2 rho^2).

    Radiation and space charge. See the derivation in docs/derivation.md.
    """

    # Odd in y
    if y == 0:
        return 0.0

    beta2 = 1 - 1 / gamma**2
    beta = sqrt(beta2)

    alp = alpha(x, y, z, gamma)
    kap = 2 * (alp - z) / beta  # Simpler form of kappa

    xy = np.sqrt(x**2 + y**2)
    arg2 = -4 * (1 + x) / xy**2

    # Use my numba wrapped routines
    # Incomplete elliptic integral of the first kind K(phi, m), also called F(phi, m)
    F = my_ss.ellipkinc(alp, arg2)
    # Incomplete elliptic integral of the second kind E(phi, m)
    E = my_ss.ellipeinc(alp, arg2)

    return _psi_y_closed(x, y, kap, sin(2 * alp), cos(2 * alp), F, E, xy, beta, beta2)


@vectorize(
    [float64(float64, float64, float64, float64, float64, float64, float64)],
    target="parallel",
)
def psi_y0(x, y, z, gamma, dx, dy, dz):
    """
    Same as psi_y, in parallel and with the same arguments as psi_x0.

    psi_y is odd in y, so it is zero on the z and x axes and needs no averaging there.
    """
    return psi_y(x, y, z, gamma)


############ Fields #################
@vectorize([float64(float64, float64, float64, float64)], target="parallel")
def Es_case_B(x, y, z, gamma):
    """
    Eq.(9) from Ref[1] with no constant factor e*beta**2/rho**2.

    This is the radiation (acceleration) field only. It leaves out the space charge (velocity) field,
    which psi_s, Fx_case_B and Fy_case_B include.

    Note that 'x' here corresponds to 'chi = x/rho',
    and 'z' here corresponds to 'xi = z/2/rho' in the paper.
    """

    if z == 0 and x == 0 and y == 0:
        return 0

    beta2 = 1 - 1 / gamma**2
    beta = sqrt(beta2)

    alp = alpha(x, y, z, gamma)
    kap = 2 * (alp - z) / beta

    sin2a = sin(2 * alp)
    cos2a = cos(2 * alp)

    N1 = cos2a - (1 + x)
    N2 = (1 + x) * sin2a - beta * kap
    N3 = -(y**2) * sin2a
    D = kap - beta * (1 + x) * sin2a

    return (N1 * N2 + N3) / D**3


@vectorize([float64(float64, float64, float64, float64)])
def Fx_case_B(x, y, z, gamma):
    """
    Force Fx by combining Ex and By from Ref. [1]

    Fx ~ (1+x/rho) (Ex - beta*c*By)

    with no constant factor e*beta**2/rho**2

    Note that 'x' here corresponds to 'chi = x/rho',
    and 'z' here corresponds to 'xi = z/2/rho' in the paper.
    """

    if z == 0 and x == 0 and y == 0:
        return 0

    beta2 = 1 - 1 / gamma**2
    beta = sqrt(beta2)

    alp = alpha(x, y, z, gamma)
    kap = 2 * (alp - z) / beta

    sin2a = sin(2 * alp)
    cos2a = cos(2 * alp)

    N1 = sin2a - beta * kap
    N2 = (1 + x) * sin2a - beta * kap
    N3 = y**2 * (cos2a - beta2)
    D = kap - beta * (1 + x) * sin2a

    # Acceleration term only
    # Fx_acc = (1+x)*(N1*N2 + N3)/D**3

    # Velocity term
    # with prefactor 1/(gamma*beta)^2 = 1/(gamma^2-1)
    N4 = (1 + beta2 - beta * kap * sin2a + x - cos2a * (1 + beta2 * (1 + x))) / (
        gamma**2 - 1
    )

    # Total force
    Fx_total = (1 + x) * (N1 * N2 + N3 + N4) / D**3

    return Fx_total


@vectorize([float64(float64, float64, float64, float64)])
def Fy_case_B(x, y, z, gamma):
    """
    Force Fy by combining Ey and Bx from Ref. [1]

    Fy ~ (1+x/rho) (Ey + beta*c*Bx)

    with no constant factor e*beta**2/rho**2
    Note that 'x' here corresponds to 'chi = x/rho',
    and 'z' here corresponds to 'xi = z/2/rho' in the paper.


    """

    if z == 0 and x == 0 and y == 0:
        return 0

    beta2 = 1 - 1 / gamma**2
    beta = sqrt(beta2)

    alp = alpha(x, y, z, gamma)
    kap = 2 * (alp - z) / beta

    sin2a = sin(2 * alp)
    cos2a = cos(2 * alp)

    # without overall y
    N1_acc = 1 + beta2 - beta * kap * sin2a + beta2 * x - cos2a * (1 + beta2 + x)

    N1_sc = (1 - beta2 * cos2a) / (gamma**2 - 1)  # with prefactor

    # denominator term
    D = kap - beta * (1 + x) * sin2a

    Fy_total = (1 + x) * y * (N1_sc + N1_acc) / D**3

    return Fy_total


# Names up to v0.2.0
Fx_case_B_Chris = Fx_case_B
Fy_case_B_Chris = Fy_case_B
