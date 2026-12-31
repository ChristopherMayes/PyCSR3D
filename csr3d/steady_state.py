"""An object that calculates, plots and applies the CSR forces of a ParticleGroup of openPMD-beamphysics."""

import itertools

import numpy as np
from scipy.constants import c as c_light
from scipy.constants import epsilon_0
from scipy.ndimage import map_coordinates

from .convolution import fftconvolve3
from .particles import COORDINATES, SPECIES, particle_fields, particle_force
from .wake import green_mesh

KEYS = "Fx", "Fy", "Fz"


class SteadyStateCSR3D:
    """
    Three-dimensional CSR forces of a bunch in a bend, in the steady state. They include space charge.

    There are two methods, which are independent of each other:

    'mesh'      : Convolution of the charge density with integrated Green functions. This is smooth and fast. All
                  particles are assumed to have the average momentum.
    'particles' : Direct sum over the particles, with the momentum of each. This is best on a GPU. The random part of
                  the force is much larger than in a real bunch, because each particle stands for many.

    Everything is calculated when it is first needed.

    Example:
        from csr3d import SteadyStateCSR3D

        csr = SteadyStateCSR3D(P, rho=1.0)
        csr.plot("Fz")
        csr.plot("Fz", method="both")
        index, force = csr.sample(1000)
        P2 = csr.apply(length=0.1)

    Parameters
    ----------
    particles : ParticleGroup
        The bunch, moving in any horizontal direction. Particles that are not at the same time are drifted to the
        average time, and those that are not alive are left out.

    b_field : float
        Magnetic field along y in T. Negative for electrons in a bend with positive rho.

    rho : float
        Bending radius in m of a particle with the average momentum, as an alternative to b_field.
        If this is positive the bunch turns to the right, seen from above. For motion along z this is toward
        negative x.

    mesh_shape : tuple(int, int, int)
        Number of mesh points in x, y and z. The mesh contains all of the particles.

    backend : str
        'gpu' or 'cpu' for the sum over particles. Default: the GPU if there is one, otherwise the CPU
    """

    def __init__(
        self,
        particles,
        *,
        b_field=None,
        rho=None,
        mesh_shape=(64, 64, 128),
        backend=None,
    ):
        if (b_field is None) == (rho is None):
            raise ValueError("Give either b_field or rho")
        P = particles
        if P.n_dead:
            P = P.where(P.status == 1)
        if np.ptp(P.t) > 0:
            P = P.copy()
            P.drift_to_t()
        self.particles = P
        self.mesh_shape = tuple(mesh_shape)
        self.backend = backend
        if b_field is None:
            b_field = self._momentum_over_charge / rho
        self.b_field = float(b_field)
        self._forces = {}
        self._mesh = None
        self._sample = None

    @property
    def _momentum_over_charge(self):
        """Average, in T*m"""
        P = self.particles
        return P.avg("p") / (SPECIES[P.species][1] * c_light)

    @property
    def rho(self):
        """Bending radius in m of a particle with the average momentum"""
        return self._momentum_over_charge / self.b_field if self.b_field else np.inf

    def force(self, method="mesh"):
        """
        x, y and z components of the force on each particle in eV/m. Shape (3, n_particle).

        The time for method='particles' is proportional to the square of the number of particles.
        """
        _check_method(method)
        if method not in self._forces:
            P = self.particles
            if method == "mesh":
                force = self._interpolated(P.x, P.y, P.z)
            else:
                force = particle_force(P, P, self.b_field, backend=self.backend)
            self._forces[method] = force
        return self._forces[method]

    def __getitem__(self, key):
        """'Fx', 'Fy' or 'Fz' on each particle in eV/m with the mesh, or any key of the ParticleGroup"""
        if key in KEYS:
            return self.force()[KEYS.index(key)]
        return self.particles[key]

    def _ipython_key_completions_(self):
        """For the tab key after csr[' in IPython and Jupyter"""
        return [*KEYS, *COORDINATES]

    def force_at(self, x, y, z, method="mesh"):
        """
        Force in eV/m on test particles with the average momentum of the bunch. Shape (3, ...).

        With the mesh this is NaN outside of the mesh.
        """
        _check_method(method)
        if method == "mesh":
            return self._interpolated(x, y, z)
        P = self.particles
        test = x, y, z, *[P.avg(k) for k in COORDINATES[3:]]
        return particle_force(P, test, self.b_field, backend=self.backend)

    def sample(self, n=10_000, method="particles", seed=0):
        """
        Force of the whole bunch on a random sample of its particles.

        For method='particles' the time is proportional to n times the number of particles, so this is practical for
        a bunch that is too large for force(method='particles'). With one particle per electron it shows how much the
        force varies between the electrons, which the mesh does not.

        The largest of these forces are from single particles that are very close. They follow a distribution with
        such a long tail that the rms does not converge. Use percentiles instead.

        Parameters
        ----------
        n : int
            Number of particles in the sample. If the bunch has fewer, all of them are used.

        method : str
            'particles' or 'mesh'. The sample is the same for both.

        seed : int
            For another sample

        Returns
        -------
        index : array of int
            Indices of the sample, for the arrays in the attribute particles

        force : array
            x, y and z components in eV/m. Shape (3, len(index)).
        """
        _check_method(method)
        P = self.particles
        if self._sample is None or self._sample[0] != (n, seed):
            index = np.arange(P.n_particle)
            if P.n_particle > n:
                index = np.random.default_rng(seed).choice(index, n, replace=False)
            self._sample = (n, seed), index, {}
        _, index, forces = self._sample
        if method not in forces:
            if method == "mesh" or method in self._forces or P.n_particle <= n:
                forces[method] = self.force(method)[:, index]
            else:
                test = [P[k][index] for k in COORDINATES]
                forces[method] = particle_force(
                    P, test, self.b_field, backend=self.backend
                )
        return index, forces[method]

    def fields_at(self, x, y, z):
        """E in V/m and B in T of the bunch, each with the shape (3, ...), from the sum over particles"""
        return particle_fields(
            self.particles, (x, y, z), self.b_field, backend=self.backend
        )

    def apply(self, length, method="mesh"):
        """
        A new ParticleGroup, with the momenta changed by the force over a length along the bend in m.

        Only the momenta are changed. The particles are not moved or bent, and the force is assumed to be constant.
        Use the mesh for this. In the sum over particles the force between two that are very close is large, but only
        until they have moved apart, and the assumption of a constant force makes the kick much too large.
        """
        P = self.particles.copy()
        kick = self.force(method) * length / P.avg("beta")
        P.px, P.py, P.pz = [
            p + dp for p, dp in zip((P.px, P.py, P.pz), kick, strict=True)
        ]
        return P

    # ----------------------------------------------
    # Mesh

    def _rotated(self, x, y, z, sign=1):
        """Components along axes with z in the average horizontal direction of motion, or back for sign=-1"""
        px, pz = self.particles.avg("px"), self.particles.avg("pz")
        cos, sin = pz / np.hypot(px, pz), sign * px / np.hypot(px, pz)
        return cos * x - sin * z, y, sin * x + cos * z

    def _calculate_mesh(self):
        """Position of the first mesh point, cell size, and the force in eV/m on the mesh, along the rotated axes"""
        if self._mesh is None:
            if not self.b_field:
                raise ValueError("Without a magnetic field use method='particles'")
            P = self.particles
            position = np.array(self._rotated(P.x, P.y, P.z))
            low, size = position.min(axis=1), np.ptp(position, axis=1)
            size = np.maximum(size, 1e-3 * size.max())
            deltas = size / (np.array(self.mesh_shape) - 1)
            charge = deposit((position - low[:, None]) / deltas[:, None], P.weight, self.mesh_shape)  # fmt: skip

            gamma, rho = np.hypot(1, P.avg("p") / P.mass), self.rho
            greens = [
                green_mesh(self.mesh_shape, deltas, rho=rho, gamma=gamma, component=c)
                for c in ("Fx_IGF", "Fy_IGF", "Es_IGF")
            ]
            factor = (1 - 1 / gamma**2) / rho**2 / (4 * np.pi * epsilon_0)
            self._mesh = low, deltas, factor * np.array(fftconvolve3(charge, *greens))
        return self._mesh

    def _interpolated(self, *position):
        low, deltas, force = self._calculate_mesh()
        position = np.broadcast_arrays(*self._rotated(*position))
        shape = position[0].shape
        cells = [(v.ravel() - a) / d for v, a, d in zip(position, low, deltas)]
        # The particles at the edges can be outside by the rounding error
        cells = [
            np.where(abs(u - np.clip(u, 0, n - 1)) < 1e-6, np.clip(u, 0, n - 1), u)
            for u, n in zip(cells, self.mesh_shape)
        ]
        force = [map_coordinates(f, cells, order=1, cval=np.nan) for f in force]
        return np.array(self._rotated(*force, sign=-1)).reshape(3, *shape)

    # ----------------------------------------------
    # Plots

    def plot(
        self,
        key="Fz",
        x="z",
        *,
        method="mesh",
        n=10_000,
        ylim=None,
        ax=None,
        return_figure=False,
    ):
        """
        Plot the force on the particles of the bunch, and the density of the bunch in gray.

        Parameters
        ----------
        key : str
            'Fx', 'Fy' or 'Fz'

        x : str
            Key of the ParticleGroup for the horizontal axis

        method : str
            'mesh', 'particles', or 'both' to compare them

        n : int
            Largest number of particles to plot. They are chosen at random.

        ylim : tuple
            Limits in eV/m. Default: without the few particles that are very close to another one

        ax : matplotlib Axes
            Default: a new figure

        return_figure : bool
        """
        methods = ("particles", "mesh") if method == "both" else (method,)
        for m in methods:
            _check_method(m)
        ax = ax or _new_axes()
        P = self.particles
        forces = {}
        for m in methods:
            index, force = self.sample(n, m)
            forces[m] = force[KEYS.index(key)]
        if ylim is None:
            low, high = np.percentile(list(forces.values()), [0.5, 99.5])
            low, high = min(low, 0), max(high, 0)
            ylim = low - 0.15 * (high - low), high + 0.15 * (high - low)

        values, _, px = _nice(P[x])
        limits, fy, py = _nice(ylim)
        density, edges = np.histogram(values, bins=100, weights=P.weight)
        height = 0.4 * (limits[1] - limits[0]) * density / density.max()
        ax.stairs(
            limits[0] + height, edges, baseline=limits[0], fill=True, color="0.88"
        )
        for m, color in (("particles", "tab:blue"), ("mesh", "tab:orange")):
            if m in forces:
                ax.plot(
                    values[index], forces[m] / fy, ".", ms=2, mew=0, color=color, label=m,
                    rasterized=True,
                )  # fmt: skip
        if len(methods) > 1:
            ax.legend(frameon=False, markerscale=5)
        ax.set_ylim(*limits)
        ax.set_xlabel(f"{x} ({px}{P.units(x).unitSymbol})")
        ax.set_ylabel(f"$F_{key[1]}$ ({py}eV/m)")
        return ax.figure if return_figure else None

    def plot_map(
        self,
        key="Fz",
        plane="zx",
        *,
        x=None,
        y=None,
        z=None,
        method="mesh",
        n=101,
        sigmas=4,
        ax=None,
        return_figure=False,
    ):
        """
        Plot a map of the force in any plane, on test particles with the average momentum of the bunch.

        Examples:
            csr.plot_map("Fx")                                # through the center of the bunch
            csr.plot_map("Fy", "zx", y=20e-6)                 # 20 um above the axis
            csr.plot_map("Fz", "xy", z=-30e-6)                # across the tail
            csr.plot_map("Fx", [(0, 0, 1), (1, 1, 0)])        # tilted by 45 degrees

        Parameters
        ----------
        key : str
            'Fx', 'Fy' or 'Fz'

        plane : str or pair of vectors
            The horizontal and the vertical axis of the map, such as 'zx' or 'xy'. For a tilted plane give the x, y and
            z components of two perpendicular directions. They do not have to be normalized.

        x, y, z : float
            Center of the map in m, which the plane goes through. Default: the average position of the bunch

        method : str
            'mesh' or 'particles'

        n : int
            Number of points along each axis

        sigmas : float
            Half of the width of the map, in rms sizes of the bunch along each axis

        ax, return_figure
            As for plot
        """
        _check_method(method)
        ax = ax or _new_axes()
        P = self.particles
        axes, names = _plane_axes(plane)
        given = dict(x=x, y=y, z=z)
        center = np.array([P.avg(k) if v is None else v for k, v in given.items()])
        width = sigmas * np.sqrt(np.einsum("ai,ij,aj->a", axes, P.cov(*"xyz"), axes))
        du, dv = width[:, None] * np.linspace(-1, 1, n)
        u, v = axes[0] @ center + du, axes[1] @ center + dv
        grid = np.meshgrid(du, dv)
        position = center[:, None, None] + np.tensordot(axes, grid, axes=(0, 0))
        force = self.force_at(*position, method=method)[KEYS.index(key)]
        if np.isnan(force).all():
            raise ValueError("The map is outside of the mesh. Use method='particles'")

        u, _, pu = _nice(u)
        v, _, pv = _nice(v)
        (limit,), factor, prefix = _nice([np.nanpercentile(abs(force), 99.5)])
        image = ax.pcolormesh(
            u,
            v,
            force / factor,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            rasterized=True,
        )
        ax.figure.colorbar(image, ax=ax, label=f"$F_{key[1]}$ ({prefix}eV/m)")
        ax.set_xlabel(f"{names[0]} ({pu}m)")
        ax.set_ylabel(f"{names[1]} ({pv}m)")
        moved = [(k, *_nice([v])) for k, v in given.items() if v is not None]
        ax.set_title(", ".join(f"{k} = {v[0]:.4g} {p}m" for k, v, _, p in moved))
        return ax.figure if return_figure else None

    def __repr__(self):
        P = self.particles
        return (
            f"<SteadyStateCSR3D: {P.n_particle} {P.species} particles, {P.charge:.3g} C, "
            f"b_field = {self.b_field:.4g} T, rho = {self.rho:.4g} m>"
        )


def deposit(cells, weights, shape):
    """
    Weights on a mesh, shared linearly between the 8 mesh points around each particle.

    cells has the shape (3, n), and is the position of the particles in units of the cell size.
    """
    corner = np.minimum(cells.astype(int), np.array(shape)[:, None] - 2)
    fraction = cells - corner
    mesh = np.zeros(np.prod(shape))
    for step in itertools.product((0, 1), repeat=3):
        step = np.array(step)[:, None]
        share = np.prod(np.where(step, fraction, 1 - fraction), axis=0)
        where = np.ravel_multi_index(tuple(corner + step), shape)
        mesh += np.bincount(where, weights * share, mesh.size)
    return mesh.reshape(shape)


def _check_method(method):
    if method not in ("mesh", "particles"):
        raise ValueError(f"Unknown method: {method}")


def _plane_axes(plane):
    """Two unit vectors in the plane, with the shape (2, 3), and their names"""
    try:
        if isinstance(plane, str):
            axes = np.array([np.eye(3)["xyz".index(k)] for k in plane])
            names = tuple(plane)
        else:
            axes = np.array(plane, dtype=float)
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
            names = ["along ({:.3g}, {:.3g}, {:.3g})".format(*(a + 0.0)) for a in axes]
        valid = axes.shape == (2, 3) and abs(axes[0] @ axes[1]) < 1e-6
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(
            "The plane must be two different axes such as 'zx', or two perpendicular vectors"
        )
    return axes, names


def _new_axes():
    import matplotlib.pyplot as plt

    return plt.figure(layout="constrained").subplots()


def _nice(values):
    """Values in a unit with an SI prefix, the size of this unit, and the prefix"""
    from beamphysics.units import nice_array

    return nice_array(np.asarray(values, dtype=float))
