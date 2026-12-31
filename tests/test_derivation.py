"""
The potentials of csr3d.core, derived from the Lienard-Wiechert potentials with computer algebra.

This follows docs/derivation.md step by step and checks that the result is identical to the closed forms in the code.
Lengths are in units of rho, and x, y, xi are the scaled coordinates of csr3d.core.
"""

import pytest

sp = pytest.importorskip("sympy")

from csr3d import core  # noqa: E402

# c, s = cos, sin of 2 alpha. r^2 = x^2 + y^2
x, y, beta, c, s, kappa, F, E, r = sp.symbols("x y beta c s kappa F E r")
q = 1 + x
a = 1 + q**2 + y**2
kappa2 = a - 2 * q * c  # kappa^2
inv_kappa = kappa / kappa2
# D = kappa - beta q s
inv_D = (kappa + beta * q * s) / (kappa2 - beta**2 * q**2 * (1 - c**2))
m = -4 * q / r**2  # parameter of the elliptic integrals F and E

# Derivatives of F(alpha|m) and E(alpha|m) with respect to m, where sqrt(1 - m sin^2 alpha) = kappa/r
dF_dm = E / (2 * m * (1 - m)) - F / (2 * m) - s * r * inv_kappa / (4 * (1 - m))
dE_dm = (E - F) / (2 * m)

# d alpha/dx and d alpha/dy at fixed xi = alpha - beta kappa/2
dalpha = {x: beta * (q - c) * inv_D / 2, y: beta * y * inv_D / 2}


def d(f, v):
    """d/dv of a function of x, y and r"""
    return sp.diff(f, v) + sp.diff(f, r) * v / r


def d_fixed_xi(coefficient_F, coefficient_E, d_dalpha, v):
    """d/dv at fixed xi of coefficient_F*F + coefficient_E*E, a function whose alpha derivative is d_dalpha"""
    return (
        d(coefficient_F, v) * F
        + d(coefficient_E, v) * E
        + (coefficient_F * dF_dm + coefficient_E * dE_dm) * d(m, v)
        + d_dalpha * dalpha[v]
    )


# U = integral of phi over xi. V = integral of q (phi - beta A_s) over xi.
# Each is (coefficient of F, coefficient of E, derivative with respect to alpha).
U = (1 / r, 0, inv_kappa)
V = ((q - beta**2 * a / 2) / r, beta**2 * r / 2, q * (1 - beta**2 * c) * inv_kappa)

derived = {
    "x": 2 / beta**2 * (-d_fixed_xi(*V, x) + F / r) + x * s * inv_D,
    "y": -2 / beta**2 * d_fixed_xi(*V, y),
}

in_the_code = {
    "x": core._psi_x_closed.py_func(x, y, kappa, s, c, F, E, r, beta, beta**2),
    "y": core._psi_y_closed.py_func(x, y, kappa, s, c, F, E, r, beta, beta**2),
}

# psi_x in the code has this constant added. A constant in xi has no effect on the force, the wake or the IGF.
constant = {"x": 1 / beta, "y": 0}


def is_zero(expression):
    """True if the expression vanishes for all alpha, given s^2 = 1 - c^2, kappa^2 = a - 2 q c and y^2 = r^2 - x^2"""
    numerator = sp.fraction(
        sp.together(expression.subs({kappa**2: kappa2, s**2: 1 - c**2}))
    )[0]
    for relation, v in (
        (s**2 - (1 - c**2), s),
        (kappa**2 - kappa2, kappa),
        (y**2 - (r**2 - x**2), y),
    ):
        numerator = sp.rem(sp.expand(numerator), sp.expand(relation), v)
    return sp.expand(numerator) == 0


@pytest.mark.parametrize("component", ["x", "y"])
@pytest.mark.parametrize("part", ["F", "E", "rest"])
def test_transverse_potentials(component, part):
    difference = derived[component] + constant[component] - in_the_code[component]
    if part == "rest":
        assert is_zero(difference.subs({F: 0, E: 0}))
    else:
        assert is_zero(sp.diff(difference, {"F": F, "E": E}[part]))


def test_results_as_written_in_the_document():
    """Eqs. 18 and 19 of docs/derivation.md"""
    d = r**2 + 4 * q
    u_minus, u_plus = q**2 - 1 - y**2, q**2 - 1 + y**2
    g = 2 * q - beta**2 * a
    eq2 = (
        (1 + beta**2 * q) * F / (beta**2 * r)
        + (u_minus - beta**2 * q * u_plus) * E / (beta**2 * r * d)
        + g * u_minus * s * inv_kappa / (beta**2 * r**2 * d)
        - q * (q - c) * (1 - beta**2 * c) * inv_kappa * inv_D / beta
        + x * s * inv_D
    )
    eq3 = y * (
        F / r
        + g * E / (beta**2 * r * d)
        + 2 * q * g * s * inv_kappa / (beta**2 * r**2 * d)
        - q * (1 - beta**2 * c) * inv_kappa * inv_D / beta
    )
    for written, component in ((eq2, "x"), (eq3, "y")):
        difference = written - derived[component]
        assert is_zero(sp.diff(difference, F))
        assert is_zero(sp.diff(difference, E))
        assert is_zero(difference.subs({F: 0, E: 0}))


@pytest.mark.parametrize("point", [(0.1, -0.2, 0.4, 0.9), (-0.03, 0.01, -0.2, 0.999)])
def test_forces_as_written_in_the_document(point):
    """
    The forces in terms of the retarded angle are (beta^2/2) d(psi)/d(xi).

    docs/check_potentials.wl shows this for all values. Here it is evaluated at two points with 60 digits.
    """
    D = kappa - beta * q * s
    h = 1 - beta**2 * q * c
    Fs = h * (s - beta * kappa * c) - beta**2 * kappa * D * s
    Fx = q * h * (q - c - beta * kappa * s + beta**2 * (1 - q * c))
    Fx += q * beta**2 * D * (kappa * c - beta * q * s)
    Fy = q * y * (h * (1 - beta**2 * c) - beta**3 * D * s)

    X, Y, alpha, b = [sp.Rational(str(v)) for v in point]
    values = {x: X, y: Y, beta: b, c: sp.cos(2 * alpha), s: sp.sin(2 * alpha)}
    values[r] = sp.sqrt(X**2 + Y**2)
    values[kappa] = sp.sqrt(kappa2.subs(values))
    values |= {F: 1, E: 1}  # they do not contribute, so any value will do

    for psi, force in (
        (-h / (beta**2 * q * D), Fs / D**3),
        (derived["x"], Fx / D**3),
        (derived["y"], Fy / D**3),
    ):
        d_dalpha = (
            -2 * s * sp.diff(psi, c)
            + 2 * c * sp.diff(psi, s)
            + 2 * q * s / kappa * sp.diff(psi, kappa)
            + r / kappa * sp.diff(psi, F)
            + kappa / r * sp.diff(psi, E)
        )
        difference = beta**2 / 2 * d_dalpha * kappa / D / force - 1
        assert abs(difference.evalf(60, subs=values)) < 1e-50


def test_the_check_can_fail():
    assert not is_zero((derived["x"] - in_the_code["x"]).subs({F: 0, E: 0}))


def test_longitudinal_potential():
    """psi_s = -(phi - beta q A_s)/(beta^2 q), with phi = 1/D and A_s = beta cos(2 alpha)/D"""
    X, Y, Z, gamma = 2e-5, -1e-5, 3e-6, 500.0
    b = (1 - 1 / gamma**2) ** 0.5
    alp = core.alpha(X, Y, Z, gamma)
    D = 2 * (alp - Z) / b - b * (1 + X) * sp.sin(2 * alp)
    expected = -(1 - b**2 * (1 + X) * sp.cos(2 * alp)) / (b**2 * (1 + X) * D)
    assert core.psi_s(X, Y, Z, gamma) == pytest.approx(float(expected), rel=1e-9)


def formulas_of_cai_and_ding(sign):
    """
    Psi_x and Psi_y of PRAB 23, 014402: Eq. 24 and 25 for the radiation field, plus Eq. B7 for the space charge
    field, without the prefactor e beta^2/(2 rho^2). sign = +1 is Eq. B7 as printed. sign = -1 reverses its last term.
    """
    p, y2, f1, f2 = x * (2 + x), y**2, 2 + 2 * x + x**2, (2 + x) ** 2
    den = kappa2 - beta**2 * q**2 * (1 - c**2)
    d1, d2 = r**2, y2 + f2
    d3 = y2**2 + x**2 * f2 + 2 * y2 * f1
    space_charge = (1 - beta**2) / beta**2  # 1/(gamma beta)^2
    psi_x = (
        f1 * F / (q * r)
        - (x**2 * f2 + y2 * f1) * E / (q * d2 * r)
        + (kappa2 - 2 * beta**2 * q**2 + beta**2 * q * f1 * c) / (beta * q * den)
        + kappa * (y2**2 - x**2 * f2 - 2 * beta**2 * y2 * q**2) * s / (d1 * d2 * den)
        + kappa * beta**2 * q * (x**2 * f2 + y2 * f1) * s * c / (d1 * d2 * den)
        + space_charge
        * (
            F / (q * r)
            + (p - y2) * E / (q * d2 * r)
            + beta * (c - q) / den
            - kappa
            * (p * (beta**2 * q**2 - 2) + y2 * (2 + beta**2 * q**2))
            * s
            / (d3 * den)
            - kappa * beta**2 * q * (p - y2) * s * c / (d3 * den)
        )
    )
    psi_y = y * (
        F / r
        - (p + y2) * E / (d2 * r)
        - beta * (1 - q * c) / den
        + kappa * q * (-(2 + beta**2) * y2 + (-2 + beta**2) * p) * s / (d3 * den)
        + kappa * beta**2 * q**2 * (y2 + p) * s * c / (d3 * den)
        + space_charge
        * (
            2 * E / (d2 * r)
            - beta / den
            + sign
            * kappa
            * q
            * (beta**2 * (f1 + y2) - 4 + 2 * beta**2 * q * c)
            * s
            / (d3 * den)
        )
    )
    return psi_x, psi_y


def test_formulas_of_cai_and_ding():
    """
    A test particle that rotates with the source has the velocity beta q, and feels the force
    Ex - beta q By, Ey + beta q Bx. That force is minus the gradient of phi - beta q A_s. Its integral over xi is
    W = V - x U, and it gives the potentials of Cai and Ding, if the last term of Psi_y in Eq. B7 has the other sign.
    """
    W = (V[0] - x * U[0], V[1], V[2] - x * U[2])
    psi_x, psi_y = formulas_of_cai_and_ding(-1)
    for difference in (
        -2 / beta**2 * d_fixed_xi(*W, x) + 1 / (beta * q) - psi_x,
        -2 / beta**2 * d_fixed_xi(*W, y) - psi_y,
    ):
        assert is_zero(sp.diff(difference, F))
        assert is_zero(sp.diff(difference, E))
        assert is_zero(difference.subs({F: 0, E: 0}))

    as_printed = formulas_of_cai_and_ding(+1)[1]
    assert not is_zero(
        (-2 / beta**2 * d_fixed_xi(*W, y) - as_printed).subs({F: 0, E: 0})
    )
