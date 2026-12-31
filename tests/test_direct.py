"""
The bunch wake against a direct sum of exact Lienard-Wiechert fields.

This uses none of the formulas in csr3d. Each source moves at speed beta on its own circle, with radius rho + x' and
height y'. The observer is at radius rho + x and height y.
"""

from functools import lru_cache

import numpy as np
import pytest
from test_wake import GAMMA, SIGMA, wake


def cross(a, b):
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    )


@lru_cache(maxsize=None)
def direct_force(x, y, z=0.0, rho=1.0, nr=60, nphi=48, nt=500):
    """Ex - beta*By, Ey + beta*Bx and Es in 1/m^2 from a round Gaussian bunch."""
    beta = np.sqrt(1 - 1 / GAMMA**2)

    # Transverse source position, in polar coordinates about the observer
    a, w = np.polynomial.legendre.leggauss(nr)
    rmax = 12 * SIGMA
    r, wr = ((a + 1) * rmax / 2)[:, None, None], (w * rmax / 2)[:, None, None]
    phi = ((np.arange(nphi) + 0.5) * 2 * np.pi / nphi)[None, :, None]

    # Retarded angle theta = r/rho sinh(t), which resolves both theta ~ r/rho and the long tail
    a, w = np.polynomial.legendre.leggauss(nt)
    lo, hi = -np.arcsinh((6 * SIGMA + abs(z)) / r), np.arcsinh(0.2 * rho / r)
    t = lo + (hi - lo) * (a + 1) / 2
    theta = r / rho * np.sinh(t)
    dtheta = r / rho * np.cosh(t) * (hi - lo) / 2 * w

    xs, ys = x - r * np.cos(phi), y - r * np.sin(phi)
    Rs = rho + xs
    S, C, zero = np.sin(theta), np.cos(theta), 0 * theta

    # Axes: radial, vertical, along s, all at the observer
    R = np.array([(x - xs) + 2 * Rs * np.sin(theta / 2) ** 2, y - ys + zero, Rs * S])
    dist = np.sqrt((R**2).sum(axis=0))
    n = R / dist
    v = beta * np.array([S, zero, C])
    acc = beta**2 / Rs * np.array([-C, zero, S])
    D = 1 - (n * v).sum(axis=0)
    E = (n - v) / (GAMMA**2 * D**3 * dist**2) + cross(n, cross(n - v, acc)) / (
        D**3 * dist
    )
    F = E + cross(np.array([zero, zero, beta + zero]), cross(n, E))

    # Present position of the source along s, and the density there
    zs = z + rho * (-theta + beta * dist / Rs)
    dzs = np.abs(rho * (-1 + beta * (rho + x) * S / dist))
    density = np.exp(-(xs**2 + ys**2 + zs**2) / (2 * SIGMA**2)) / (
        (2 * np.pi) ** 1.5 * SIGMA**3
    )
    weight = density * dzs * dtheta * r * wr * 2 * np.pi / nphi
    return [(f * weight).sum() for f in F]


@pytest.fixture(
    scope="module",
    params=[("x", "y", "s"), ("Fx_IGF", "Fy_IGF", "Es_IGF")],
    ids=["potentials", "IGF"],
)
def wakes(request):
    return [wake(component)[0] for component in request.param]


# Mesh index of the observer in x and y. 32 is the centre, 40 is +1.25 sigma and 24 is -1.25 sigma.
@pytest.mark.parametrize(
    "ix, iy", [(32, 32), (40, 32), (24, 32), (32, 40), (40, 40), (24, 40)]
)
def test_wakes(wakes, ix, iy):
    x, y = (ix - 32) * 10 * SIGMA / 64, (iy - 32) * 10 * SIGMA / 64
    Fx, Fy, Es = direct_force(x, y)
    assert wakes[0][ix, iy, 64] == pytest.approx(Fx, rel=3e-3)
    assert wakes[1][ix, iy, 64] == pytest.approx(Fy, rel=5e-3, abs=1)
    assert wakes[2][ix, iy, 64] == pytest.approx(Es, rel=5e-3)


# The mesh error is largest away from z = 0, where the density has a slope.
# For Ws it comes from the space charge field, so it is a larger fraction of the wake in a weak bend.
@pytest.mark.parametrize("rho, limit_s", [(1.0, 0.05), (5.0, 0.05), (25.0, 0.12)])
def test_igf_away_from_the_centre(rho, limit_s):
    """This also checks the 1/rho^2 in the prefactor. The limits are fractions of the largest value along the bunch."""
    Wx, Wy, Ws = [
        wake(component, rho=rho)[0] for component in ("Fx_IGF", "Fy_IGF", "Es_IGF")
    ]
    d = 10 * SIGMA / 64
    for ix, iy, iz in ((0, 0, 6), (0, 0, -6), (8, 0, 6), (0, 8, -6), (-8, 8, 13)):
        Fx, Fy, Es = direct_force(ix * d, iy * d, iz * d / 2, rho)
        i = (32 + ix, 32 + iy, 64 + iz)
        assert abs(Wx[i] - Fx) < 0.01 * abs(Wx).max()
        assert abs(Wy[i] - Fy) < 0.03 * abs(Wy).max()
        assert abs(Ws[i] - Es) < limit_s * abs(Ws).max()


def test_igf_is_more_accurate_than_the_potential():
    """Longitudinal wake at z = +1.25 sigma on a coarse mesh"""
    Es = direct_force(0.0, 0.0, 1.25 * SIGMA)[2]
    error = {
        c: abs(wake(c, shape=(33, 33, 65))[0][16, 16, 40] - Es) for c in ("Es_IGF", "s")
    }
    assert error["Es_IGF"] < error["s"] / 4
