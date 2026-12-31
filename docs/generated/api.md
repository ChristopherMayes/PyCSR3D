---
title: Python reference
---

% Written by docs/generate_api.py from the docstrings. Do not edit.

The functions of `csr3d.core` are numba ufuncs, so they take arrays. Their positions are scaled: x/ρ, y/ρ and z/2ρ. In the docstrings, Ref[1] and Ref[X] are the paper of Cai and Ding [@cai2020].

## Forces of a ParticleGroup

Module `csr3d.steady_state`.

(api-steadystatecsr3d)=
### `SteadyStateCSR3D`

```python
SteadyStateCSR3D(particles, *, b_field=None, rho=None, mesh_shape=(64, 64, 128), backend=None)
```

```text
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
```

(api-steadystatecsr3d-rho)=
#### `SteadyStateCSR3D.rho`

Property

```text
Bending radius in m of a particle with the average momentum
```

(api-steadystatecsr3d-force)=
#### `SteadyStateCSR3D.force`

```python
force(method='mesh')
```

```text
x, y and z components of the force on each particle in eV/m. Shape (3, n_particle).

The time for method='particles' is proportional to the square of the number of particles.
```

(api-steadystatecsr3d-force-at)=
#### `SteadyStateCSR3D.force_at`

```python
force_at(x, y, z, method='mesh')
```

```text
Force in eV/m on test particles with the average momentum of the bunch. Shape (3, ...).

With the mesh this is NaN outside of the mesh.
```

(api-steadystatecsr3d-sample)=
#### `SteadyStateCSR3D.sample`

```python
sample(n=10000, method='particles', seed=0)
```

```text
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
```

(api-steadystatecsr3d-fields-at)=
#### `SteadyStateCSR3D.fields_at`

```python
fields_at(x, y, z)
```

```text
E in V/m and B in T of the bunch, each with the shape (3, ...), from the sum over particles
```

(api-steadystatecsr3d-apply)=
#### `SteadyStateCSR3D.apply`

```python
apply(length, method='mesh')
```

```text
A new ParticleGroup, with the momenta changed by the force over a length along the bend in m.

Only the momenta are changed. The particles are not moved or bent, and the force is assumed to be constant.
Use the mesh for this. In the sum over particles the force between two that are very close is large, but only
until they have moved apart, and the assumption of a constant force makes the kick much too large.
```

(api-steadystatecsr3d-plot)=
#### `SteadyStateCSR3D.plot`

```python
plot(key='Fz', x='z', *, method='mesh', n=10000, ylim=None, ax=None, return_figure=False)
```

```text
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
```

(api-steadystatecsr3d-plot-map)=
#### `SteadyStateCSR3D.plot_map`

```python
plot_map(key='Fz', plane='zx', *, x=None, y=None, z=None, method='mesh', n=101, sigmas=4, ax=None, return_figure=False)
```

```text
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
```

## Green functions on a mesh

Module `csr3d.wake`.

(api-green-mesh)=
### `green_mesh`

```python
green_mesh(density_shape, deltas, rho=None, gamma=None, offset=(0, 0, 0), component='s')
```

```text
Computes Green funcion meshes for a particular component
These meshes are in real space (not scaled space).

Parameters
----------
density_shape : tuple(int, int, int)
    Shape of the charge mesh

deltas : tuple(float, float, float)
    mesh spacing corresonding to dx, dy, dz

rho : float
    bending radius. Negative for a bend in the opposite direction.

gamma : float
    relativistic gamma

offset : tuple(float, float, float)
    Position of the center of the wake mesh relative to the center of the charge mesh, in m. Default: (0, 0, 0)
    For example, an offset of (0, 0, 1e-3) gives the wake on a mesh that is 1 mm ahead of the bunch.
    An offset does not have to be a whole number of mesh cells.

component : str
    Integrated Green functions (recommended). Convolve these with the density:

    'Es_IGF' : longitudinal field Es
    'Fx_IGF' : horizontal force (1+x/rho) (Ex - beta*c*By)
    'Fy_IGF' : vertical force (1+x/rho) (Ey + beta*c*Bx)

    Potentials. Convolve these with the z derivative of the density:

    's'    : potential of Es
    'x'    : potential of the horizontal force
    'y'    : potential of the vertical force
    'phi'  : potential of phi/rho
    'xhat' : 'x' less 'phi'

    All include radiation and space charge.

Returns:
    Double-sized array for the Green function.

    To get a wake in 1/m^2, multiply the convolution by dx*dy*dz and by
        beta^2/rho^2    for the integrated Green functions
        beta^2/abs(rho) for the potentials
```

(api-igf-z)=
### `IGF_z`

```python
IGF_z(potential, x, y, z, dz, gamma, *args)
```

```text
Integrated Green function (IGF): the average of a force over a mesh cell in z.

The force is d(potential)/dz / 2, so its integral over the cell is exactly the difference of the
potential between the two ends. No quadrature is needed. The integration is in z only, not x and y.

All coordinates are scaled, as in csr3d.core. args are passed on to the potential after gamma.
```

## Sum over particles

Module `csr3d.particles`.

(api-particle-wake)=
### `particle_wake`

```python
particle_wake(particles, points, gamma, rho, weights=None, backend=None)
```

```text
Longitudinal field and transverse forces of a bunch in a bend, as a direct sum over its particles.

All particles move along the bend with the design energy, and so does the particle that the force is on. The
result includes radiation and space charge, and is in the steady state. For particles with other momenta use
particle_force.

Parameters
----------
particles : sequence of arrays
    (x, y, z) in m, with z along the bend and positive toward the head of the bunch

points : sequence of arrays
    (x, y, z) of the points to calculate the forces at, in m. They are broadcast together.

gamma : float
    relativistic gamma of the design energy

rho : float
    bending radius in m. Negative for a bend in the opposite direction.

weights : array
    Relative charge of each particle. Default: all equal

backend : str
    As for particle_fields

Returns
-------
Ws, Wx, Wy : arrays in the shape of the points
    Es, Ex - beta*c*By and Ey + beta*c*Bx in 1/m^2, for a bunch of unit charge.
    Multiply by Q/(4 pi epsilon_0) for V/m. These are the forces themselves. Those of green_mesh include
    the curvature factor 1 + x/rho, which is very close to 1.
```

(api-particle-force)=
### `particle_force`

```python
particle_force(particles, test_particles, b_field, weights=None, species='electron', backend=None)
```

```text
Force of particles on test particles, both with any momentum, as a direct sum.

The arguments are those of particle_fields, with test particles instead of points. This is only the force of the
particles, and does not include that of b_field. The test particles can be the particles themselves, because a
particle has no force on another one at exactly the same position.

Parameters
----------
test_particles : ParticleGroup or sequence of arrays
    The same as particles, and of the same species and at the same time. Arrays are broadcast together.
    All particles of a ParticleGroup are used, so that the result has the same order.

Returns
-------
F : array of shape (3, ...)
    The x, y and z components of the force on each test particle in eV/m
```

(api-particle-fields)=
### `particle_fields`

```python
particle_fields(particles, points, b_field, weights=None, species='electron', backend=None)
```

```text
Electric and magnetic field of particles with any momentum, as a direct sum.

The axes are straight and right-handed, with y along the magnetic field that the particles move in. This is only
the field of the particles, and does not include that magnetic field.

To get a force use particle_force, and not these fields. The electric and the magnetic force nearly cancel, so
their sum is not accurate in single precision.

Parameters
----------
particles : ParticleGroup or sequence of arrays
    A ParticleGroup of openPMD-beamphysics, or (x, y, z, px, py, pz). All particles must be at the same time.
    Positions are in m and momenta in eV/c. Each momentum can also be one number for all particles.
    Particles in a ParticleGroup that are not alive are ignored.

points : sequence of arrays
    (x, y, z) of the points to calculate the fields at, in m. They are broadcast together.

b_field : float
    Vertical magnetic field in T. Particles that move along z turn toward negative x if the product of their
    charge and b_field is positive, so b_field is negative for electrons in a bend with positive rho.

weights : array or float
    Charge of each particle in C, without its sign. This can be one number for all particles.
    Not used for a ParticleGroup, which has its own weights.

species : str
    'electron', 'positron', 'proton', 'H-' or 'H2+'. Not used for a ParticleGroup, which has its own species.

backend : str
    'gpu' : single precision, on an Apple or NVIDIA GPU. Requires MLX.
    'cpu' : double precision, on all cores
    Default: the GPU if there is one, otherwise the CPU

Returns
-------
E, B : arrays of shape (3, ...)
    The x, y and z components at each point, in V/m and T
```

## Convolution

Module `csr3d.convolution`.

(api-fftconvolve3)=
### `fftconvolve3`

```python
fftconvolve3(rho, *greens)
```

```text
Efficiently perform a 3D convolution of a charge density rho and multiple Green functions.

Parameters
----------

rho : np.array (3D)
    Charge mesh

*greens : np.arrays (3D)
    Charge meshes for the Green functions, which should be twice the size of rho


Returns
-------

fields : tuple of np.arrays with the same shape as rho.
```

## Potentials and forces of a point charge

Module `csr3d.core`.

(api-psi-s)=
### `psi_s`

```python
psi_s(x, y, z, gamma)
```

```text
Numba, parallel

Eq. 24 from Ref[X] without the prefactor e beta^2 / (2 rho^2)
```

(api-psi-x)=
### `psi_x`

```python
psi_x(x, y, z, gamma)
```

```text
Potential of the horizontal force (1+x) (Ex - beta*By), without the prefactor e beta^2 / (2 rho^2).

Radiation and space charge. See the derivation in docs/derivation.md.
```

(api-psi-y)=
### `psi_y`

```python
psi_y(x, y, z, gamma)
```

```text
Potential of the vertical force (1+x) (Ey + beta*Bx), without the prefactor e beta^2 / (2 rho^2).

Radiation and space charge. See the derivation in docs/derivation.md.
```

(api-psi-phi)=
### `psi_phi`

```python
psi_phi(x, y, z, gamma)
```

```text
Psi_phi from Eq. 24 from Ref[X] without the prefactor e beta^2 / (2 rho^2)
```

(api-psi-xhat)=
### `psi_xhat`

```python
psi_xhat(x, y, z, gamma)
```

```text
psi_x - psi_phi, without the prefactor e beta^2 / (2 rho^2)

This is the horizontal force less the potential term phi/rho, for use with a total energy variable.
```

(api-es-case-b)=
### `Es_case_B`

```python
Es_case_B(x, y, z, gamma)
```

```text
Eq.(9) from Ref[1] with no constant factor e*beta**2/rho**2.

This is the radiation (acceleration) field only. It leaves out the space charge (velocity) field,
which psi_s, Fx_case_B and Fy_case_B include.

Note that 'x' here corresponds to 'chi = x/rho',
and 'z' here corresponds to 'xi = z/2/rho' in the paper.
```

(api-fx-case-b)=
### `Fx_case_B`

```python
Fx_case_B(x, y, z, gamma)
```

```text
Force Fx by combining Ex and By from Ref. [1]

Fx ~ (1+x/rho) (Ex - beta*c*By)

with no constant factor e*beta**2/rho**2

Note that 'x' here corresponds to 'chi = x/rho',
and 'z' here corresponds to 'xi = z/2/rho' in the paper.
```

(api-fy-case-b)=
### `Fy_case_B`

```python
Fy_case_B(x, y, z, gamma)
```

```text
Force Fy by combining Ey and Bx from Ref. [1]

Fy ~ (1+x/rho) (Ey + beta*c*Bx)

with no constant factor e*beta**2/rho**2
Note that 'x' here corresponds to 'chi = x/rho',
and 'z' here corresponds to 'xi = z/2/rho' in the paper.
```

(api-alpha)=
### `alpha`

```python
alpha(x, y, z, gamma)
```

```text
Numba vectorized form of alpha.
See: https://numba.pydata.org/numba-doc/dev/user/vectorize.html


Eq. (6) from Ref[X] using the solution in
Eq. (A4) from Ref[1]
```

## Densities

Module `csr3d.dist`.

(api-lambda-gauss3)=
### `lambda_gauss3`

```python
lambda_gauss3(x, y, z, *, sigma_x, sigma_y, sigma_z)
```

```text
3D Gaussian G(z,x)
```

(api-lambda-gauss3-prime)=
### `lambda_gauss3_prime`

```python
lambda_gauss3_prime(x, y, z, *, sigma_x, sigma_y, sigma_z)
```

```text
The z derivative of a 2D Gaussian G(z,x)
```

## One-dimensional wake

Module `csr3d.csr1d`.

(api-csr1d-steady-state-kick-calc)=
### `csr1d_steady_state_kick_calc`

```python
csr1d_steady_state_kick_calc(z, weights, nz=100, rho=1, species='electron', normalized_units=False)
```

```text
Steady State CSR 1D model kick calc


Parameters
----------
z : np.array
    Bunch z coordinates in [m]

weights : np.array
    weight array (positive only) in [C]
    This should sum to the total charge in the bunch

nz : int
    number of z grid points

rho : float
    bending radius in [m]

species : str
    Particle species. Currently required to be 'electron'

normalized_units : bool
    If True, will return in normalized units [1/m^2]
        This multiplied by Qtot / e_charge * r_e * mec2 gives:
    Otherwise, units of [eV/m] are returned (default).
    Default: False

Returns
-------
dict with:

    denergy_ds : np.array
        energy kick for each particle in [eV/m], or [1/m^2] if normalized_units=True

    wake : np.array
        wake array that kicks were interpolated on

    zvec : np.array
        z coordinates for wake array
```
