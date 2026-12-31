"""
Checks of the potentials and forces in csr3d.core against exact Lienard-Wiechert fields.

A charge moves on a circle of radius 1. The observer is at (1+x, y) in the same bend plane, and alpha is half of the
angle between the observer and the retarded position of the charge. All fields leave out the charge e.
"""

import mpmath as mp
import numpy as np
import pytest

from csr3d import core

mp.mp.dps = 40


def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def dot(a, b):
    return sum(i * j for i, j in zip(a, b))


def exact(x, y, alp, gamma):
    """z, dz/dalpha and the exact forces, in a right handed frame (x, y, s) at the observer."""
    x, y, alp, gamma = map(mp.mpf, (x, y, alp, gamma))
    beta = mp.sqrt(1 - 1 / gamma**2)
    S, C = mp.sin(2 * alp), mp.cos(2 * alp)

    R = [1 + x - C, y, S]  # retarded position to observer
    kap = mp.sqrt(dot(R, R))
    n = [i / kap for i in R]
    v = [beta * S, 0, beta * C]  # retarded velocity
    a = [-(beta**2) * C, 0, beta**2 * S]  # retarded acceleration
    nv = [i - j for i, j in zip(n, v)]
    D = 1 - dot(n, v)

    acc = [i / (D**3 * kap) for i in cross(n, cross(nv, a))]
    vel = [i / (gamma**2 * D**3 * kap**2) for i in nv]
    E = [i + j for i, j in zip(acc, vel)]
    vxB = cross([0, 0, beta], cross(n, E))  # the test charge moves along s

    return dict(
        z=alp - beta * kap / 2,
        dz=1 - beta * (1 + x) * S / kap,
        s=E[2],
        s_acc=acc[2],
        x=(1 + x) * (E[0] + vxB[0]),
        y=(1 + x) * (E[1] + vxB[1]),
        phi=1 / (D * kap),
        beta=beta,
        kap=kap,
    )


def random_points(n=12):
    """Points of order 1 with low gamma, then points of the size of a bunch with high gamma."""
    rng = np.random.default_rng(1)
    pts = [
        (
            rng.uniform(-0.4, 0.6),
            rng.uniform(-0.7, 0.7),
            rng.uniform(-0.3, 1.0),
            rng.uniform(1.1, 20),
        )
        for _ in range(n)
    ]
    pts += [
        (
            rng.uniform(-5e-5, 5e-5),
            rng.uniform(-5e-5, 5e-5),
            rng.uniform(1e-3, 2e-2),
            rng.choice([500.0, 5000.0, 50000.0]),
        )
        for _ in range(n)
    ]
    return pts


@pytest.mark.parametrize("component", ["x", "y"])
def test_closed_forms_in_extended_precision(component):
    """d(psi)/dz is the exact force. This differentiates the same algebra that psi_x and psi_y compile."""
    closed = {"x": core._psi_x_closed, "y": core._psi_y_closed}[component].py_func

    for x, y, alp, gamma in random_points():
        x, y, alp, gamma = map(mp.mpf, (float(x), float(y), float(alp), float(gamma)))

        def psi(a):
            e = exact(x, y, a, gamma)
            xy = mp.sqrt(x**2 + y**2)
            m = -4 * (1 + x) / xy**2
            return closed(
                x,
                y,
                e["kap"],
                mp.sin(2 * a),
                mp.cos(2 * a),
                mp.ellipf(a, m),
                mp.ellipe(a, m),
                xy,
                e["beta"],
                e["beta"] ** 2,
            )

        e = exact(x, y, alp, gamma)
        force = mp.diff(psi, alp) / e["dz"] * e["beta"] ** 2 / 2
        assert abs(force / e[component] - 1) < mp.mpf(10) ** -15


BUNCH_POINTS = [(1e-5, 2e-5), (-2e-5, 1e-5), (3e-5, -4e-5), (-4e-5, -1e-5)]


@pytest.mark.parametrize("gamma", [500.0, 5000.0])
@pytest.mark.parametrize("component", ["s", "x", "y", "phi"])
def test_potentials(component, gamma):
    """The compiled potentials change by the integral of the exact force between two z, for positions in a bunch."""
    psi = getattr(core, f"psi_{component}")
    for x, y in BUNCH_POINTS:
        a1, a2 = mp.mpf("1e-3"), mp.mpf("2e-2")

        def integrand(a):
            e = exact(x, y, a, gamma)
            return e[component] * e["dz"]

        e1, e2 = exact(x, y, a1, gamma), exact(x, y, a2, gamma)
        expected = float(
            mp.quad(integrand, mp.linspace(a1, a2, 9)) * 2 / e1["beta"] ** 2
        )
        got = psi(x, y, float(e2["z"]), gamma) - psi(x, y, float(e1["z"]), gamma)
        assert got == pytest.approx(expected, rel=2e-3)


# csr3d.core.alpha is an approximation, good to about 1e-6 here. The forces magnify that error where they change quickly,
# to 3% at one of these points for gamma = 5000. The formulas themselves are exact.
@pytest.mark.parametrize("gamma, rel", [(500.0, 1e-2), (5000.0, 5e-2)])
def test_forces(gamma, rel):
    for x, y in BUNCH_POINTS:
        for alp in (2e-3, 5e-3, 1e-2):
            e = exact(x, y, alp, gamma)
            for f, name in (
                (core.Fx_case_B, "x"),
                (core.Fy_case_B, "y"),
                (core.Es_case_B, "s_acc"),
            ):
                got = f(x, y, float(e["z"]), gamma) * float(e["beta"]) ** 2
                assert got == pytest.approx(float(e[name]), rel=rel), (f, x, y, alp)


def test_symmetry_in_y():
    x, y, z, gamma = 1e-5, 2e-5, 3e-6, 500.0
    assert core.psi_y(x, -y, z, gamma) == -core.psi_y(x, y, z, gamma)
    assert core.psi_y(x, 0.0, z, gamma) == 0
    assert core.psi_x(x, -y, z, gamma) == core.psi_x(x, y, z, gamma)


def test_psi_xhat():
    p = (1e-5, 2e-5, 3e-6, 500.0)
    assert core.psi_xhat(*p) == pytest.approx(
        core.psi_x(*p) - core.psi_phi(*p), rel=1e-12
    )


@pytest.mark.parametrize("rho", [1.0, -2.0])
@pytest.mark.parametrize(
    "component, horizontal", [("x", True), ("xhat", True), ("y", False)]
)
def test_green_mesh(component, horizontal, rho):
    """green_mesh scales the coordinates by rho, and mirrors x for a bend to the other side."""
    from csr3d.wake import green_mesh

    shape, deltas, gamma = (5, 5, 9), (4e-6, 3e-6, 2e-6), 500.0
    G = green_mesh(shape, deltas, rho=rho, gamma=gamma, component=component)
    i, j, k = 7, 6, 11
    x, y, z = [(m - n + 1) * d for m, n, d in zip((i, j, k), shape, deltas)]
    expected = getattr(core, "psi_" + component)(
        x / rho, y / abs(rho), z / abs(2 * rho), gamma
    )
    assert G[i, j, k] == pytest.approx(
        expected if rho > 0 or not horizontal else -expected, rel=1e-12
    )
