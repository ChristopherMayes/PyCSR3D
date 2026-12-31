"""The direct sum over particles, against exact fields of single particles and of a bunch, and on the CPU and the GPU."""

import re

import numpy as np
import pytest
from mpmath import mp
from scipy.constants import c as c_light
from scipy.constants import epsilon_0
from test_direct import direct_force
from test_wake import GAMMA, SIGMA

from csr3d import particles
from csr3d.csr1d import mec2
from csr3d.particles import SPECIES, particle_fields, particle_force, particle_wake

K_COULOMB = 1 / (4 * np.pi * epsilon_0)


def vector(v):
    return np.array([mp.mpf(float(u)) for u in v])


def exact_fields(position, u, k0, point):
    """
    E and cB at a point for one particle of unit charge in 1/m^2: the textbook Lienard-Wiechert fields, with 40 digits.

    The axes x, y, z are straight, and u is the momentum divided by m*c. The particle turns toward -x for positive k0,
    by the angle k0/gamma per distance c*t.
    """
    energy = mp.sqrt(1 + u @ u)
    v0, turn = u / energy, k0 / energy

    def past(s):
        """Position, velocity and acceleration at the time -s/c"""
        c, q = mp.cos(turn * s), mp.sin(turn * s)
        vx, vy, vz = v0
        if turn == 0:
            moved = s * v0
        else:
            moved = np.array(
                [(vz * (1 - c) + vx * q) / turn, vy * s, (vz * q - vx * (1 - c)) / turn]
            )
        velocity = np.array([vz * q + vx * c, vy, vz * c - vx * q])
        acceleration = np.array([-turn * velocity[2], 0, turn * velocity[0]])
        return position - moved, velocity, acceleration

    def early(s):
        R = point - past(s)[0]
        return s < mp.sqrt(R @ R)

    low, high = mp.mpf(0), mp.mpf(1e-9)
    while early(high):
        high *= 2
    for _ in range(130):
        middle = (low + high) / 2
        low, high = (middle, high) if early(middle) else (low, middle)
    s = high

    where, v, acceleration = past(s)
    n = (point - where) / s
    E = (n - v) * (1 - v @ v) / s**2 + np.cross(n, np.cross(n - v, acceleration)) / s
    E = E / (1 - n @ v) ** 3
    return E, np.cross(n, E)


def assert_close(value, exact, digits=8):
    value, exact = np.squeeze(value), np.array(exact, float)
    np.testing.assert_allclose(
        value, exact, rtol=0, atol=10.0**-digits * abs(exact).max()
    )


@pytest.mark.parametrize("rho", [1.0, -1.0, 10.0])
@pytest.mark.parametrize(
    "gamma, scale", [(500, 1e-5), (10000, 1e-5), (20, 0.1), (2, 0.1)]
)
def test_wake_of_a_particle(gamma, scale, rho):
    """A particle in a bend, on its axes: at z the angle is z/rho, and the center of the bend is at -rho"""

    def axes(z):
        c, s, zero = mp.cos(z / rho), mp.sin(z / rho), mp.mpf(0)
        return np.array([[c, zero, s], [zero, mp.mpf(1), zero], [-s, zero, c]])

    def place(x, y, z):
        return np.array([rho + x, y, mp.mpf(0)]) @ axes(z)

    rng = np.random.default_rng(1)
    with mp.workdps(40):
        u0 = mp.sqrt(mp.mpf(gamma) ** 2 - 1)
        for _ in range(5):
            source, point = scale * rng.normal(size=(2, 3))
            a, b = vector(source), vector(point)
            direction = axes(b[2])[2]
            E, B = exact_fields(place(*a), u0 * axes(a[2])[2], u0 / rho, place(*b))
            F = axes(b[2]) @ (E + u0 / gamma * np.cross(direction, B))
            wake = particle_wake(source[:, None], point, gamma, rho, backend="cpu")
            assert_close(wake, [F[2], F[0], F[1]])


def check_particle(source, test, b_field, species):
    """Both are x, y, z, px, py, pz"""
    mc2, charge = SPECIES[species]
    q = 2e-12
    with mp.workdps(40):
        a, b = vector(source), vector(test)
        E, B = exact_fields(
            a[:3], a[3:] / mp.mpf(mc2), mp.mpf(charge * c_light * b_field / mc2), b[:3]
        )
        u = b[3:] / mp.mpf(mc2)
        F = E + np.cross(u / mp.sqrt(1 + u @ u), B)
        E, B, F = [np.array(v, float) * q * K_COULOMB for v in (E, B, F)]

    source = np.array(source)[:, None]
    arguments = dict(weights=q, b_field=b_field, species=species, backend="cpu")
    result = particle_fields(source, test[:3], **arguments)
    assert_close(result[0], np.sign(charge) * E)
    assert_close(result[1], np.sign(charge) * B / c_light)
    # All species here have one elementary charge
    assert_close(particle_force(source, test, **arguments), F)


def momenta(rng, gamma, spread, n, mc2=mec2):
    """px, py, pz in eV/c, with a relative spread around that along z. For a large spread, any direction."""
    p0 = mc2 * np.sqrt(gamma**2 - 1)
    return p0 * (np.array([[0], [0], [1]]) + spread * rng.normal(size=(3, n)))


@pytest.mark.parametrize(
    "species, b_field",
    [("electron", -0.85), ("electron", 0.85), ("proton", 5), ("H-", 0)],
)
@pytest.mark.parametrize(
    "gamma, scale, spread",
    [
        (500, 1e-5, 1e-3),
        (10000, 1e-5, 1e-4),
        (20, 0.01, 1e-2),
        (2, 0.1, 0.1),
        (500, 1e-5, 3),
        (2, 0.01, 3),
    ],
)
def test_single_particle(gamma, scale, spread, species, b_field):
    """Any momentum of the particle and of the test particle, and large and small distances"""
    rng = np.random.default_rng(1)
    for _ in range(3):
        both = momenta(rng, gamma, spread, 2, SPECIES[species][0])
        source, test = np.vstack([scale * rng.normal(size=(3, 2)), both]).T
        check_particle(source, test, b_field, species)


SPECIAL = [(0, 0, 0), (0, 3e6, 0), (3e6, 0, 0), (0, 0, -3e6)]


@pytest.mark.parametrize("b_field", [-0.85, 0])
@pytest.mark.parametrize("p_test", SPECIAL)
@pytest.mark.parametrize("p", SPECIAL)
def test_special_directions(p, p_test, b_field):
    """At rest, vertical, horizontal and backward"""
    source, test = [1e-3, 2e-3, 3e-3, *p], [-1e-3, 1e-3, 5e-3, *p_test]
    check_particle(source, test, b_field, "electron")


def test_retarded_distance():
    """The light that arrives now has traveled as far as the distance to the particle was, for any motion"""
    rng = np.random.default_rng(0)
    for _ in range(20_000):
        a, b, y = 10 ** rng.uniform(-6, 1) * rng.normal(size=3)
        gamma, angle = 1 + 10 ** rng.uniform(-4, 4), rng.uniform(0, np.pi)
        beta = np.sqrt(1 - 1 / gamma**2)
        bp, by = beta * np.sin(angle), beta * np.cos(angle)
        K = 10 ** rng.uniform(-1, 3) / gamma

        def early(s):
            th = K * s
            u = a + bp * np.sin(th) / K
            n = b + bp * 2 * np.sin(th / 2) ** 2 / K
            return s < np.sqrt(u**2 + n**2 + (y + by * s) ** 2)

        s = particles._retarded(a, b, y, K, 1 / gamma**2, bp, by)
        # Close to the speed of light the distances here are nearly equal over a long range of s
        assert early(s * (1 - 1e-5)) and not early(s * (1 + 1e-5))


def bunch(n, gamma=GAMMA, spread=1e-3):
    """Round Gaussian bunch with an energy spread and a divergence"""
    rng = np.random.default_rng(0)
    return [*(SIGMA * rng.normal(size=(3, n))), *momenta(rng, gamma, spread, n)]


def test_bunch():
    """Against the numerical integral over the same bunch. The noise of Wx is about 2%, and of Ws much larger."""
    x, z = np.array([0, 1.25, 0]) * SIGMA, np.array([0, 0, -1]) * SIGMA
    _, Wx, _ = particle_wake(bunch(1_000_000)[:3], (x, 0, z), GAMMA, 1.0, backend="cpu")
    exact = [direct_force(a, 0.0, b)[0] for a, b in zip(x, z)]
    np.testing.assert_allclose(Wx, exact, rtol=0.05)


@pytest.mark.parametrize("rho", [2.0, -2.0])
def test_same_bend(rho):
    """particle_force of electrons in the magnetic field of a bend is the same as particle_wake"""
    n, Q = 1000, 1e-9
    x, y, z = bunch(n)[:3]
    p0 = mec2 * np.sqrt(GAMMA**2 - 1)
    # The same positions and directions on straight axes, which are those of the bend at z = 0
    angle = z / rho
    source = [(rho + x) * np.cos(angle) - rho, y, (rho + x) * np.sin(angle)]
    source += [-p0 * np.sin(angle), 0 * z, p0 * np.cos(angle)]
    test = SIGMA, SIGMA / 2, 0
    force = particle_force(
        source, (*test, 0, 0, p0), -p0 / c_light / rho, Q / n, backend="cpu"
    )
    Ws, Wx, Wy = particle_wake([x, y, z], test, GAMMA, rho, backend="cpu")
    assert_close(force, Q * K_COULOMB * np.array([Wx, Wy, Ws]))


def test_arguments():
    """Weights, scalars instead of arrays, and the shape of the result"""
    source = bunch(1000)
    points = np.linspace(-SIGMA, SIGMA, 3)[:, None], 0, np.linspace(0, SIGMA, 2)
    p0 = mec2 * np.sqrt(GAMMA**2 - 1)
    cpu = dict(b_field=-0.85, backend="cpu")
    fields = particle_fields(source, points, weights=1e-12, **cpu)
    assert fields[0].shape == fields[1].shape == (3, 3, 2)
    force = particle_force(source, (*points, 0, 0, p0), weights=1e-12, **cpu)
    assert force.shape == (3, 3, 2)
    wake = np.array(particle_wake(source[:3], points, GAMMA, 1.0, backend="cpu"))
    assert wake.shape == (3, 3, 2)

    # A particle with twice the weight is the same as two particles
    twice = [np.append(v, v[:500]) for v in source]
    weights = np.where(np.arange(1000) < 500, 2.0, 1.0)
    np.testing.assert_allclose(
        particle_wake(source[:3], points, GAMMA, 1.0, weights=weights, backend="cpu"),
        particle_wake(twice[:3], points, GAMMA, 1.0, backend="cpu"),
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        particle_force(source, (*points, 0, 0, p0), weights=1e-12 * weights, **cpu),
        particle_force(twice, (*points, 0, 0, p0), weights=1e-12, **cpu),
        rtol=1e-9,
    )
    # A momentum can be one number
    np.testing.assert_allclose(
        particle_fields([*source[:3], 0, 0, p0], points, weights=1e-12, **cpu),
        particle_fields(
            [*source[:3], *np.outer([0, 0, p0], np.ones(1000))],
            points,
            weights=1e-12,
            **cpu,
        ),
    )
    for bad in (source[:3], [*source[:5], source[5][:7]]):
        with pytest.raises(ValueError):
            particle_fields(bad, points, weights=1e-12, **cpu)
    with pytest.raises(ValueError, match="weights"):
        particle_fields(source, points, **cpu)
    with pytest.raises(ValueError):
        particle_wake(source, points, GAMMA, 1.0)
    with pytest.raises(ValueError, match="Unknown species"):
        particle_fields(source, points, 0, 1e-12, species="quark")


def test_particle_group():
    """The same as its arrays. Particles that are not alive have no field."""
    ParticleGroup = pytest.importorskip("beamphysics").ParticleGroup
    n = 100
    coordinates = dict(zip(particles.COORDINATES, bunch(n)))
    status = np.where(np.arange(n) < 90, 1, 0)
    weight = np.linspace(1, 2, n) * 1e-12
    data = dict(coordinates, t=np.zeros(n), weight=weight, status=status)
    P = ParticleGroup(data=dict(data, species="positron"))

    source = [v[:90] for v in coordinates.values()]
    arrays = dict(weights=weight[:90], species="positron", backend="cpu")
    points = SIGMA, 0, [0, SIGMA]
    np.testing.assert_array_equal(
        particle_fields(P, points, 0.85, backend="cpu"),
        particle_fields(source, points, 0.85, **arrays),
    )
    force = particle_force(P, P, 0.85, backend="cpu")
    assert force.shape == (3, n)
    np.testing.assert_array_equal(
        force, particle_force(source, list(coordinates.values()), 0.85, **arrays)
    )
    with pytest.raises(ValueError, match="own weights"):
        particle_fields(P, points, 0.85, weights=1e-12)

    # Only the particles that are alive must be at the same time, and also the test particles
    later = ParticleGroup(data=dict(data, t=np.full(n, 1e-9), species="positron"))
    with pytest.raises(ValueError, match="same time"):
        particle_force(P, later, 0.85, backend="cpu")
    P.t = np.where(status == 1, 0, 1e-9)
    np.testing.assert_array_equal(particle_force(P, P, 0.85, backend="cpu"), force)
    P.t = np.arange(n) * 1e-15
    with pytest.raises(ValueError, match="same time"):
        particle_fields(P, points, 0.85)
    with pytest.raises(ValueError, match="same time"):
        particle_force(source, P, 0.85, **arrays)

    P = ParticleGroup(data=dict(data, status=np.zeros(n), species="positron"))
    with pytest.raises(ValueError, match="no particles"):
        particle_fields(P, points, 0.85)


BACKENDS = ["cpu", *(["gpu"] if particles.gpu_name() else [])]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_force_on_itself(backend, dtype):
    """
    A particle has no force on itself, also after rounding, and if the bunch is far from the origin.

    In single precision a particle would otherwise be at a distance of the rounding error from itself.
    """
    source = bunch(300)
    source[2] = source[2] + 0.5
    source = [v.astype(dtype) for v in source]
    test = [v.astype(float) for v in source]
    force = particle_force(source, test, -0.85, 1e-12, backend=backend)
    np.testing.assert_allclose(
        force,
        particle_force(test, test, -0.85, 1e-12, backend="cpu"),
        rtol=0,
        atol=1e-2 * abs(force).max(),
    )
    for i in range(5):
        others = [np.delete(v, i) for v in source]
        alone = [v[i] for v in source]
        np.testing.assert_allclose(
            force[:, i],
            particle_force(others, alone, -0.85, 1e-12, backend="cpu"),
            rtol=0,
            atol=1e-2 * abs(force).max(),
        )


def test_gpu_source_is_single_precision():
    """Metal has no double, and would not compile a constant such as 1.0 without the f"""
    source = particles.GPU_HEADER + particles.GPU_SOURCE
    assert "double" not in source
    assert not re.findall(
        r"\b\d+\.\d*(?:e-?\d+)?(?![\df])|\b\d+e-?\d+(?![\df])", source
    )


@pytest.mark.skipif(particles.gpu_name() is None, reason="needs a GPU and MLX")
@pytest.mark.parametrize("npoint", [7, 40])
@pytest.mark.parametrize("rho", [1.0, -1.0, 10.0])
@pytest.mark.parametrize(
    "function, gamma, spread, atol",
    [
        *[
            (f, gamma, 1e-3, 5e-3)
            for f in (particle_wake, particle_fields, particle_force)
            for gamma in (20, 500, 10000)
        ],
        (particle_fields, 500, 3, 3e-2),
        (particle_force, 500, 3, 3e-2),
    ],
)
def test_gpu(function, npoint, gamma, spread, atol, rho, monkeypatch):
    """
    The GPU sum is a separate program, in single precision.

    Nearly all of the difference is due to the rounding of the positions, for the particles closest to a point.
    It is larger for particles in all directions, because some of them radiate straight at a point.

    From 32 points on, the threads are in a different order. The 40 points are the same 7 repeated, because the
    rounding error depends on the points.
    """
    monkeypatch.setattr(particles, "PAIRS", 200_000)  # so that it takes several calls
    source = bunch(100_000, gamma, spread)
    rng = np.random.default_rng(1)
    x, y, z = SIGMA * rng.normal(size=(3, 7))
    z[6] = 0.01  # far ahead of the bunch
    test = [np.resize(v, npoint) for v in (x, y, z, *momenta(rng, gamma, spread, 7))]
    if function is particle_wake:
        arguments = source[:3], test[:3], gamma, rho
    else:
        b_field = -mec2 * np.sqrt(gamma**2 - 1) / c_light / rho
        test = test[:3] if function is particle_fields else test
        arguments = source, test, b_field, 1e-14
    cpu, gpu = [np.array(function(*arguments, backend=b)) for b in ("cpu", "gpu")]
    for a, b in zip(cpu.reshape(-1, npoint), gpu.reshape(-1, npoint)):
        np.testing.assert_allclose(b, a, rtol=0, atol=atol * abs(a).max())
