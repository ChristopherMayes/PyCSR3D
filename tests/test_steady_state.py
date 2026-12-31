"""The object for a ParticleGroup, against the functions that it uses and against the exact force of a bunch"""

import numpy as np
import pytest
from test_direct import direct_force
from test_particles import K_COULOMB, bunch
from test_wake import GAMMA, SIGMA

from csr3d.csr1d import c_light, mec2
from csr3d.particles import COORDINATES, particle_fields, particle_force
from csr3d.steady_state import SteadyStateCSR3D, deposit

ParticleGroup = pytest.importorskip("beamphysics").ParticleGroup

P0 = mec2 * np.sqrt(GAMMA**2 - 1)


def group(n, spread=1e-3):
    data = dict(zip(COORDINATES, bunch(n, spread=spread)))
    data |= dict(t=np.zeros(n), status=np.ones(n), weight=np.full(n, 1e-9 / n))
    return ParticleGroup(data=dict(data, species="electron"))


@pytest.fixture
def P():
    return group(200)


def test_magnetic_field(P):
    csr = SteadyStateCSR3D(P, rho=2.0)
    np.testing.assert_allclose(csr.b_field, -P0 / c_light / 2, rtol=1e-3)
    np.testing.assert_allclose(csr.rho, 2.0)
    np.testing.assert_allclose(SteadyStateCSR3D(P, b_field=csr.b_field).rho, 2.0)
    assert SteadyStateCSR3D(P, b_field=0).rho == np.inf
    for both in ({}, dict(b_field=1, rho=1)):
        with pytest.raises(ValueError):
            SteadyStateCSR3D(P, **both)


def test_deposit():
    """The total and the average position are exact, also for particles on the last mesh point"""
    rng = np.random.default_rng(0)
    shape = 5, 6, 7
    cells = rng.uniform(size=(3, 100)) * (np.array(shape)[:, None] - 1)
    cells[:, 0] = np.array(shape) - 1
    weights = rng.uniform(size=100)
    mesh = deposit(cells, weights, shape)
    np.testing.assert_allclose(mesh.sum(), weights.sum())
    for index, u in zip(np.indices(shape), cells):
        np.testing.assert_allclose((mesh * index).sum(), (weights * u).sum())


@pytest.mark.parametrize("sign", [1, -1])
def test_mesh_against_integral(sign):
    """The force on the mesh is that of the exact integral over a Gaussian bunch. The rest is noise."""
    csr = SteadyStateCSR3D(group(1_000_000), rho=sign * 1.0)
    x, y, z = np.array([[0, 0, 0], [1, 1, 0], [-1, 0, -1], [0.5, -1, 1]]).T * SIGMA
    force = csr.force_at(sign * x, y, z)
    exact = np.array([direct_force(*v) for v in zip(x, y, z)]).T * 1e-9 * K_COULOMB
    exact[0] *= sign
    # The averages over the mesh cells lower Fy by 1% to 2% here, and it is much smaller than Fx. Es is less accurate
    # than the others on a mesh, as described in docs/igf.md. The noise is less than 1%.
    for value, reference, error in zip(force, exact, (0.02, 0.05, 0.06)):
        np.testing.assert_allclose(
            value, reference, rtol=0, atol=error * abs(reference).max()
        )


def test_methods_agree():
    """Mesh and direct sum, on average over groups of particles because of the noise of the sum"""
    csr = SteadyStateCSR3D(group(100_000), rho=1.0)
    chosen = np.random.default_rng(0).choice(100_000, 1000, replace=False)
    position = [csr[k][chosen] for k in "xyz"]
    mesh, direct = [csr.force_at(*position, method=m) for m in ("mesh", "particles")]
    np.testing.assert_allclose(np.median(direct[0]), np.median(mesh[0]), rtol=0.03)
    slope = [np.median(f[1] * np.sign(position[1])) for f in (mesh, direct)]
    np.testing.assert_allclose(*slope, rtol=0.1)


@pytest.mark.parametrize("angle", [0.01, 2, -np.pi / 2])
@pytest.mark.parametrize("method", ["mesh", "particles"])
def test_direction(method, angle):
    """If the bunch is turned in the horizontal plane, the force turns with it"""

    def turned(x, y, z):
        cos, sin = np.cos(angle), np.sin(angle)
        return np.array([cos * x + sin * z, y, cos * z - sin * x])

    # The average direction is exactly along z, so that the bend is the same
    P = group(2000)
    P.px = P.px - P.avg("px")
    Q = P.copy()
    Q.x, Q.y, Q.z = turned(P.x, P.y, P.z)
    Q.px, Q.py, Q.pz = turned(P.px, P.py, P.pz)
    force, other = [
        SteadyStateCSR3D(v, rho=1.0, backend="cpu").force(method) for v in (P, Q)
    ]
    np.testing.assert_allclose(
        other, turned(*force), rtol=0, atol=1e-6 * abs(force).max()
    )


def test_particle_method(P):
    csr = SteadyStateCSR3D(P, b_field=-0.85, backend="cpu")
    np.testing.assert_array_equal(
        csr.force("particles"), particle_force(P, P, -0.85, backend="cpu")
    )
    point = SIGMA, 0.0, np.array([0, SIGMA])
    test = *point, *[P.avg(k) for k in COORDINATES[3:]]
    np.testing.assert_array_equal(
        csr.force_at(*point, method="particles"),
        particle_force(P, test, -0.85, backend="cpu"),
    )
    np.testing.assert_array_equal(
        csr.fields_at(*point), particle_fields(P, point, -0.85, backend="cpu")
    )
    with pytest.raises(ValueError, match="magnetic field"):
        SteadyStateCSR3D(P, b_field=0).force()
    with pytest.raises(ValueError, match="Unknown method"):
        csr.force("magic")


def test_sample(P):
    """The force of the whole bunch on some of its particles, without that of a particle on itself"""
    csr = SteadyStateCSR3D(P, rho=1.0)
    index, force = csr.sample(20)
    assert len(set(index)) == 20 and "particles" not in csr._forces
    # The order of the sum is different on a GPU, so the rounding error is too
    expected = csr.force("particles")[:, index]
    np.testing.assert_allclose(force, expected, rtol=0, atol=1e-5 * abs(expected).max())
    same, mesh = csr.sample(20, "mesh")
    np.testing.assert_array_equal(same, index)
    np.testing.assert_array_equal(mesh, csr.force()[:, index])
    assert set(csr.sample(20, seed=1)[0]) != set(index)
    index, force = csr.sample()
    np.testing.assert_array_equal(index, np.arange(P.n_particle))
    np.testing.assert_array_equal(force, csr.force("particles"))
    with pytest.raises(ValueError):
        csr.sample(20, "both")


def test_apply(P):
    """Only the momenta change, by force times time, and not those of the original"""
    csr = SteadyStateCSR3D(P, rho=1.0)
    before = P.px.copy()
    new = csr.apply(0.1)
    np.testing.assert_allclose(
        new.px - P.px, csr["Fx"] * 0.1 / P.avg("beta"), rtol=1e-6
    )
    np.testing.assert_allclose(
        new.pz - P.pz, csr["Fz"] * 0.1 / P.avg("beta"), rtol=1e-6
    )
    np.testing.assert_array_equal(new.x, P.x)
    np.testing.assert_array_equal(P.px, before)
    assert np.all(np.isfinite(csr.force()))


def test_interactive(P):
    """The short import, and the keys that the tab key offers"""
    import csr3d

    assert csr3d.SteadyStateCSR3D is SteadyStateCSR3D
    assert "SteadyStateCSR3D" in dir(csr3d)
    with pytest.raises(AttributeError):
        csr3d.unknown
    csr = SteadyStateCSR3D(P, rho=1.0)
    for key in csr._ipython_key_completions_():
        assert csr[key].shape == (P.n_particle,)


@pytest.mark.parametrize("plane", ["zx", "xy", [(0, 0, 2), (1, 1, 0)]])
def test_map(plane):
    """Each pixel is the force at its position, also away from the center and in a tilted plane"""
    pytest.importorskip("matplotlib").use("Agg")
    csr = SteadyStateCSR3D(group(2000), rho=1.0)
    center = np.array([1e-6, 2e-6, -3e-6])
    where = dict(zip("xyz", center))
    fig = csr.plot_map("Fx", plane, **where, n=5, sigmas=1, return_figure=True)
    ax = fig.axes[0]
    image = ax.collections[0].get_array().reshape(5, 5)

    axes = dict(zip("xyz", np.eye(3))) if isinstance(plane, str) else None
    a, b = [axes[k] if axes else np.divide(k, np.linalg.norm(k)) for k in plane]
    cov = csr.particles.cov("x", "y", "z")
    corner = center + a * np.sqrt(a @ cov @ a) - b * np.sqrt(b @ cov @ b)
    # The image is in units with an SI prefix
    expected = csr.force_at(*corner)[0] / csr.force_at(*center)[0]
    np.testing.assert_allclose(image[0, -1] / image[2, 2], expected, rtol=1e-6)


def test_map_arguments(P):
    csr = SteadyStateCSR3D(P, rho=1.0)
    for plane in (
        "xx",
        "x",
        "xyz",
        "ab",
        [(1, 0, 0), (1, 1, 0)],
        [(0, 0, 0), (1, 0, 0)],
    ):
        with pytest.raises(ValueError):
            csr.plot_map("Fx", plane)
    with pytest.raises(ValueError, match="outside"):
        csr.plot_map("Fx", y=1e-3)


def test_not_ready(P):
    """Lost particles are left out, and the others are drifted to the same time without changing the original"""
    P.status = np.where(np.arange(200) < 150, 1, 0)
    P.t = np.linspace(-1, 1, 200) * 1e-15
    z = P.z.copy()
    csr = SteadyStateCSR3D(P, b_field=-0.85)
    assert csr.force().shape == (3, 150)
    np.testing.assert_array_equal(P.z, z)


def test_plots(P):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    csr = SteadyStateCSR3D(P, rho=1.0, backend="cpu")
    for n in (50, 1000):  # some or all of the particles
        fig = csr.plot("Fx", method="both", n=n, return_figure=True)
        assert fig.axes[0].get_ylabel().startswith("$F_x$")
    for method in ("mesh", "particles"):
        fig = csr.plot_map("Fz", "xy", method=method, n=9, return_figure=True)
        assert fig.axes[0].get_xlabel().startswith("x")
