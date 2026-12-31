---
title: Python reference
---

% Written by docs/generate_api.py from the docstrings. Do not edit.

The functions of `csr3d.core` are numba ufuncs, so they take arrays. Their positions are scaled: x/ρ, y/ρ and z/2ρ. In the docstrings, Ref[1] and Ref[X] are the paper of Cai and Ding [@cai2020].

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
particle_wake(particles, points, gamma, rho, weights=None, mc2=mec2, backend=None)
```

```text
Longitudinal field and transverse forces of a bunch, as a direct sum over its particles.

The force is that on a particle that moves along the bend with the design energy. It includes radiation and space
charge, and is in the steady state.

Parameters
----------
particles : sequence of arrays
    (x, y, z), or (x, y, z, px, py, pz) for particles with different directions and energies.
    Positions are in m, with z positive toward the head of the bunch. Momenta are in eV/c, along the
    x, y and s axes at the position of the particle, and can have any direction. Each can also be one number
    for all particles. Without momenta, all particles move along the bend with the design energy.

points : sequence of arrays
    (x, y, z) of the points to calculate the forces at, in m. They are broadcast together.

gamma : float
    relativistic gamma of the design energy, which is that of a particle on the bending radius rho

rho : float
    bending radius in m. Negative for a bend in the opposite direction.

weights : array
    Relative charge of each particle. Default: all equal

mc2 : float
    Rest energy of the particles in eV. Default: electrons. This is used only for the momenta.

backend : str
    'gpu' : single precision, on an Apple or NVIDIA GPU. Requires MLX.
    'cpu' : double precision, on all cores
    Default: the GPU if there is one, otherwise the CPU

Returns
-------
Ws, Wx, Wy : arrays in the shape of the points
    Es, Ex - beta*c*By and Ey + beta*c*Bx in 1/m^2, for a bunch of unit charge.
    Multiply by Q/(4 pi epsilon_0) for V/m. These are the forces themselves. Those of green_mesh include
    the curvature factor 1 + x/rho, which is very close to 1.
```

(api-particle-fields)=
### `particle_fields`

```python
particle_fields(particles, points, gamma, rho, weights=None, mc2=mec2, backend=None)
```

```text
Electric and magnetic field of a bunch, as a direct sum over its particles.

The arguments are those of particle_wake.

To get a force use particle_wake, and not these fields. The electric and the magnetic force nearly cancel, so
their sum is not accurate in single precision.

Returns
-------
E, cB : arrays of shape (3, ...)
    The x, y and s components at each point in 1/m^2, for a bunch of unit charge.
    Multiply by Q/(4 pi epsilon_0) for V/m.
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
