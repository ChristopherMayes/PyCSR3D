"""The direct sum over particles, against exact fields of single particles and of a bunch, and on the CPU and the GPU."""

import re

import numpy as np
import pytest
from mpmath import mp
from test_direct import direct_force
from test_wake import GAMMA, SIGMA

from csr3d import particles
from csr3d.particles import particle_fields, particle_wake


def exact_fields(particle, point, gamma, rho):
    """x, y, s components of E and cB of one particle: the textbook Lienard-Wiechert fields, with 40 digits."""
    x, y, z, xp, yp, delta = [mp.mpf(float(v)) for v in particle]
    gamma, rho = mp.mpf(gamma), mp.mpf(rho)

    # Fixed axes, with the origin at the center of the design orbit. A particle at z is at the angle z/rho.
    def axes(z):
        c, s = mp.cos(z / rho), mp.sin(z / rho)
        return np.array([c, 0, s]), np.array([0, 1, 0]), np.array([-s, 0, c])

    def position(x, y, z):
        ex, ey, _ = axes(z)
        return (rho + x) * ex + y * ey

    ex, ey, es = axes(z)
    slope = xp * ex + yp * ey + es
    p0 = mp.sqrt(gamma**2 - 1)
    p = p0 * (1 + delta)
    energy = mp.sqrt(1 + p**2)
    v0 = slope / mp.sqrt(slope @ slope) * p / energy
    turn = p0 / rho / energy  # angle per distance c*t in the vertical field
    start = position(x, y, z)

    def past(s):
        """Position, velocity and acceleration at the time -s/c"""
        c, q = mp.cos(turn * s), mp.sin(turn * s)
        vx, vy, vs = v0
        moved = [(vs * (1 - c) + vx * q) / turn, vy * s, (vs * q - vx * (1 - c)) / turn]
        velocity = [vs * q + vx * c, vy, vs * c - vx * q]
        acceleration = [-turn * velocity[2], 0, turn * velocity[0]]
        return start - np.array(moved), np.array(velocity), np.array(acceleration)

    observer = position(*[mp.mpf(float(v)) for v in point])

    def early(s):
        R = observer - past(s)[0]
        return s < mp.sqrt(R @ R)

    low, high = mp.mpf(0), mp.mpf(1e-9)
    while early(high):
        high *= 2
    for _ in range(130):
        middle = (low + high) / 2
        low, high = (middle, high) if early(middle) else (low, middle)
    s = high

    where, v, acceleration = past(s)
    n = (observer - where) / s
    E = (n - v) * (1 - v @ v) / s**2 + np.cross(n, np.cross(n - v, acceleration)) / s
    E = E / (1 - n @ v) ** 3
    at_point = np.array(axes(mp.mpf(float(point[2]))))
    return at_point @ E, at_point @ np.cross(n, E)


def random_particle(rng, scale, angle):
    return np.append(scale * rng.normal(size=3), angle * rng.normal(size=3))


@pytest.mark.parametrize("rho", [1.0, -1.0, 10.0])
@pytest.mark.parametrize(
    "gamma, scale, angle",
    [(500, 1e-5, 1e-3), (10000, 1e-5, 1e-4), (20, 0.1, 1e-2), (2, 0.1, 0.1)],
)
def test_single_particle(rho, gamma, scale, angle):
    """Any direction and energy of the particle, and large and small distances"""
    rng = np.random.default_rng(1)
    with mp.workdps(40):
        for _ in range(5):
            particle = random_particle(rng, scale, angle)
            point = scale * rng.normal(size=3)
            E, B = exact_fields(particle, point, gamma, rho)
            beta = mp.sqrt(1 - 1 / mp.mpf(gamma) ** 2)
            exact = [E[2], E[0] - beta * B[1], E[1] + beta * B[0]]

            arguments = particle[:, None], point, gamma, rho
            wake = np.array(particle_wake(*arguments, backend="cpu"))
            np.testing.assert_allclose(
                wake, np.array(exact, float), rtol=0, atol=1e-8 * abs(wake).max()
            )
            fields = np.array(particle_fields(*arguments, backend="cpu"))
            np.testing.assert_allclose(
                fields, np.array([E, B], float), rtol=0, atol=1e-8 * abs(fields).max()
            )


def bunch(n, seed=0):
    """Round Gaussian bunch with an energy spread and a divergence"""
    rng = np.random.default_rng(seed)
    return list(SIGMA * rng.normal(size=(3, n))) + list(1e-3 * rng.normal(size=(3, n)))


def test_bunch():
    """Against the numerical integral over the same bunch. The noise of Wx is about 2%, and of Ws much larger."""
    x, z = np.array([0, 1.25, 0]) * SIGMA, np.array([0, 0, -1]) * SIGMA
    _, Wx, _ = particle_wake(bunch(1_000_000)[:3], (x, 0, z), GAMMA, 1.0, backend="cpu")
    exact = [direct_force(a, 0.0, b)[0] for a, b in zip(x, z)]
    np.testing.assert_allclose(Wx, exact, rtol=0.05)


def test_arguments():
    """Weights, scalars instead of arrays, and the shape of the result"""
    source = bunch(1000)
    points = np.linspace(-SIGMA, SIGMA, 3)[:, None], 0, np.linspace(0, SIGMA, 2)
    wake = np.array(particle_wake(source, points, GAMMA, 1.0, backend="cpu"))
    assert wake.shape == (3, 3, 2)

    # A particle with twice the weight is the same as two particles
    twice = [np.append(v, v[:500]) for v in source]
    weights = np.where(np.arange(1000) < 500, 2.0, 1.0)
    np.testing.assert_allclose(
        particle_wake(source, points, GAMMA, 1.0, weights=weights, backend="cpu"),
        particle_wake(twice, points, GAMMA, 1.0, backend="cpu"),
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        particle_wake(source[:3], points, GAMMA, 1.0, backend="cpu"),
        particle_wake(source[:3] + [0, 0, 0], points, GAMMA, 1.0, backend="cpu"),
    )
    # A particle has no force on itself
    alone = [v[:1] for v in source[:3]]
    assert not np.any(particle_wake(alone, alone, GAMMA, 1.0, backend="cpu"))
    with pytest.raises(ValueError):
        particle_wake(source[:4], points, GAMMA, 1.0)
    with pytest.raises(ValueError):
        particle_wake([source[0], source[1], source[2][:5]], points, GAMMA, 1.0)


def test_gpu_source_is_single_precision():
    """Metal has no double, and would not compile a constant such as 1.0 without the f"""
    source = particles.GPU_HEADER + particles.GPU_SOURCE
    assert "double" not in source
    assert not re.findall(
        r"\b\d+\.\d*(?:e-?\d+)?(?![\df])|\b\d+e-?\d+(?![\df])", source
    )


@pytest.mark.skipif(particles.gpu_name() is None, reason="needs a GPU and MLX")
@pytest.mark.parametrize("function", [particle_wake, particle_fields])
@pytest.mark.parametrize("rho", [1.0, -1.0, 10.0])
@pytest.mark.parametrize("gamma", [20, 500, 10000])
def test_gpu(function, gamma, rho, monkeypatch):
    """
    The GPU sum is a separate program, in single precision.

    Nearly all of the difference is due to the rounding of the positions, for the particles closest to a point.
    """
    monkeypatch.setattr(particles, "PAIRS", 200_000)  # so that it takes several calls
    source = bunch(100_000)
    x, y, z = SIGMA * np.random.default_rng(1).normal(size=(3, 7))
    points = x, y, np.append(z[:6], 0.01)  # the last one is far ahead of the bunch
    cpu, gpu = [
        np.array(function(source, points, gamma, rho, backend=b))
        for b in ("cpu", "gpu")
    ]
    for a, b in zip(cpu.reshape(-1, 7), gpu.reshape(-1, 7)):
        np.testing.assert_allclose(b, a, rtol=0, atol=5e-3 * abs(a).max())
