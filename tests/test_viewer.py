"""The formulas in docs/viewer/viewer.mjs, which are JavaScript, against csr3d. This needs Node.js."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ellipeinc, ellipkinc

from csr3d.core import _psi_x_closed, _psi_y_closed
from csr3d.particles import particle_wake

VIEWER = Path(__file__).parents[1] / "docs" / "viewer" / "viewer.mjs"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def viewer(points):
    """The quantities of the viewer at points with x, y, z and gamma"""
    script = (
        f"import {{ evaluate }} from {json.dumps(VIEWER.as_uri())};"
        f"const points = {json.dumps(points)};"
        "console.log(JSON.stringify(points.map((p) => evaluate(...p))));"
    )
    command = [NODE, "--input-type=module", "--eval", script]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(result.stdout, parse_int=float)


@pytest.fixture(scope="module", params=[1.5, 20, 500, 1e4])
def points(request):
    """From far inside of the space charge field to the other side of the circle"""
    gamma = request.param
    rng = np.random.default_rng(0)
    size = 10 ** rng.uniform(-3, 2, 40)
    x, y = np.clip(size / gamma**2 * rng.normal(size=(2, 40)), -0.8, 2)
    z = np.clip(size / gamma**3 * rng.normal(size=40), -2.5, 2.5)
    return [(*p, gamma) for p in np.array([x, y, z]).T.tolist()]


def test_forces(points):
    for (x, y, z, gamma), js in zip(points, viewer(points)):
        origin = [np.zeros(1)] * 3
        Es, Fx, Fy = [
            float(np.squeeze(w))
            for w in particle_wake(origin, (x, y, z), gamma, 1.0, backend="cpu")
        ]
        force = [js["Es"], js["Fx"] / (1 + x), js["Fy"] / (1 + x)]
        scale = np.sqrt(Es**2 + Fx**2 + Fy**2)
        np.testing.assert_allclose(force, [Es, Fx, Fy], rtol=0, atol=1e-9 * scale)


def test_spiral():
    """Far from the orbit the field is strongest at the light that was emitted straight ahead, on each turn"""
    gamma, t = 10.0, np.array([1.0, 10, 100])
    x, z = np.sqrt(1 + t**2) - 1, np.arctan(t) - np.sqrt(1 - 1 / gamma**2) * t
    for xi, zi in zip(x, np.angle(np.exp(1j * z))):
        around = zi + np.linspace(-0.05, 0.05, 101)
        phi = [p["phi"] for p in viewer([(xi, 0, a, gamma) for a in around])]
        assert abs(np.argmax(phi) - 50) <= 1


def test_potentials(points):
    """With the exact retarded angle, for which csr3d uses an approximation"""
    for (x, y, z, gamma), js in zip(points, viewer(points)):
        beta2 = 1 - 1 / gamma**2
        beta, r = np.sqrt(beta2), np.hypot(x, y)
        if (
            r < 1e-6
        ):  # csr3d subtracts nearly equal terms, and loses digits close to the particle
            continue

        def kappa(a):
            return np.sqrt(r**2 + 4 * (1 + x) * np.sin(a) ** 2)

        a = brentq(lambda a: 2 * a - z - beta * kappa(a), -4, 6, xtol=1e-16, rtol=1e-15)
        F, E = [f(a, -4 * (1 + x) / r**2) for f in (ellipkinc, ellipeinc)]
        rest = kappa(a), np.sin(2 * a), np.cos(2 * a), F, E, r, beta, beta2
        assert js["angle"] == pytest.approx(2 * a, rel=1e-6)
        # psi_x in csr3d has an additional constant
        assert js["px"] + 1 / beta == pytest.approx(
            _psi_x_closed(x, y, *rest), rel=1e-4
        )
        assert js["py"] == pytest.approx(_psi_y_closed(x, y, *rest), rel=1e-4)
        # The scalar potential, and the potentials psi_s and psi_x - psi_phi as in csr3d
        D = kappa(a) - beta * (1 + x) * np.sin(2 * a)
        assert js["phi"] == pytest.approx(1 / D, rel=1e-4)
        ps = (np.cos(2 * a) - (1 + 1 / (gamma**2 - 1)) / (1 + x)) / D
        assert js["ps"] == pytest.approx(ps, rel=1e-4)
        assert js["pe"] == pytest.approx(js["px"] - 2 * F / (beta2 * r), rel=1e-6)


def test_derivatives(points):
    """The potentials are the integrals of the forces along z, and phi is the difference to the effective force"""
    for (x, y, z, gamma), js in zip(points, viewer(points)):
        step = 1e-4 * (abs(z) + abs(x) / gamma + abs(y) / gamma)
        low, high = viewer([(x, y, z - step, gamma), (x, y, z + step, gamma)])
        scale = np.sqrt(js["Es"] ** 2 + js["Fx"] ** 2 + js["Fy"] ** 2)
        for potential, force in dict(ps="Es", px="Fx", py="Fy", pe="Fe").items():
            # d/d(xi) is 2 d/dz
            slope = (1 - 1 / gamma**2) * (high[potential] - low[potential]) / (2 * step)
            assert slope == pytest.approx(js[force], rel=1e-3, abs=1e-3 * scale)
