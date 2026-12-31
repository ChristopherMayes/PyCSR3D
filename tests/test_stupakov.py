"""
The horizontal wake against the analytic force of G. Stupakov, Phys. Rev. Accel. Beams 25, 014401 (2022).

Eq. 42 there is the steady-state force Ex - By on a small bunch for gamma = infinity. It is derived without
Green functions, so it is independent of the formulas in csr3d.
"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import exp1
from test_wake import GAMMA, SIGMA, wake


def line_density(u):
    return np.exp(-(u**2) / (2 * SIGMA**2)) / (np.sqrt(2 * np.pi) * SIGMA)


def slope(u):
    return -u / SIGMA**2 * line_density(u)


def eq42(x, z, kappa=1.0):
    """Eq. 42 in 1/m^2 for a round Gaussian bunch at y = 0, with Eq. 43 for G in closed form."""
    t = x**2 / (2 * SIGMA**2)
    G = np.euler_gamma - np.log(2) if t == 0 else -np.log(2 * t) - exp1(t)
    local = (
        line_density(z)
        * kappa
        * (-2 / 3 * np.log(kappa * SIGMA) + 2 * np.log(2) - 2 + np.log(3) / 3 + G)
    )

    def integrand(s):
        return np.log(s) * (slope(z - s * SIGMA) / 3 - slope(z + s * SIGMA)) * SIGMA

    return local + kappa * (quad(integrand, 0, 1)[0] + quad(integrand, 1, 12)[0])


def space_charge(x, z):
    """Force of a straight round Gaussian beam at y = 0, which Eq. 42 leaves out. It is zero for gamma = infinity."""
    if x == 0:
        return 0.0
    return line_density(z) * 2 * (1 - np.exp(-(x**2) / (2 * SIGMA**2))) / (x * GAMMA**2)


@pytest.fixture(scope="module", params=["Fx_IGF", "x"])
def Wx(request):
    return wake(request.param)[0]


# Mesh index of the observer in x and z. (32, 64) is the centre, and 8 points in x or 16 in z are 1.25 sigma.
@pytest.mark.parametrize(
    "ix, iz", [(32, 64), (40, 64), (24, 64), (32, 76), (32, 52), (40, 76)]
)
def test_Wx(Wx, ix, iz):
    x, z = (ix - 32) * 10 * SIGMA / 64, (iz - 64) * 10 * SIGMA / 128
    assert Wx[ix, 32, iz] == pytest.approx(eq42(x, z) + space_charge(x, z), rel=1e-2)
