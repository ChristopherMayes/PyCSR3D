---
title: Computing a wakefield
---

The wakefield of a bunch is computed in two steps. The function `green_mesh` evaluates a Green function on a grid, and `fftconvolve3` convolves it with the charge density. For example, the following computes the three wakefields of a Gaussian bunch with a charge of 1 nC:

```python
import numpy as np
from csr3d.convolution import fftconvolve3
from csr3d.dist import lambda_gauss3
from csr3d.wake import green_mesh

sigma, rho, gamma, charge = 10e-6, 1.0, 500.0, 1e-9
shape = (65, 65, 129)

# Grid of positions in m, over +-5 sigma. z is positive towards the head.
x, y, z = [np.linspace(-5*sigma, 5*sigma, n) for n in shape]
deltas = [v[1] - v[0] for v in (x, y, z)]
cell = np.prod(deltas)

# Density in 1/m^3, normalized to 1
X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
density = lambda_gauss3(X, Y, Z, sigma_x=sigma, sigma_y=sigma, sigma_z=sigma)
density /= density.sum()*cell

# Integrated Green functions, and the wakes in 1/m^2
components = ('Es_IGF', 'Fx_IGF', 'Fy_IGF')
greens = [green_mesh(shape, deltas, rho=rho, gamma=gamma, component=c) for c in components]
beta2 = 1 - 1/gamma**2
Ws, Wx, Wy = [w*beta2/rho**2*cell for w in fftconvolve3(density, *greens)]

# In V/m: multiply by charge/(4 pi epsilon_0)
print(charge*8.9875517923e9*Ws[32, 32, 64])
```

The last line prints the longitudinal field at the center of the bunch, which is about −23 MV/m. The negative sign means that the particles there lose energy.

The density is given on a grid of `shape` points with the spacing `deltas` in meters. The bending radius `rho` is in meters, and `gamma` is the relativistic factor of the bunch. The Green functions are returned on a grid of twice the size in each dimension, as needed for the convolution, and the wakefields are on the same grid as the density.

A negative `rho` describes a bend in the opposite direction. The wakefield is then mirrored in $x$, and the horizontal force changes sign.

The convolution assumes that the bunch is small compared to the bending radius, because it treats every source particle as if it were on the same circle.

## Components

The Green functions are of two types, which are convolved with different functions and have different prefactors:

| Components | Convolve with | Multiply by, for a wakefield in 1/m² |
|---|---|---|
| `'Es_IGF'`, `'Fx_IGF'`, `'Fy_IGF'` | the density | $\beta^2/\rho^2 \cdot dx\,dy\,dz$ |
| `'s'`, `'x'`, `'y'`, `'xhat'`, `'phi'` | the $z$ derivative of the density | $\beta^2/\lvert\rho\rvert \cdot dx\,dy\,dz$ |

The former are integrated Green functions, and are recommended. The latter are the potentials of the longitudinal field (`'s'`) and of the horizontal and vertical forces (`'x'` and `'y'`). The component `'phi'` is the potential of the term $\phi/\rho$ in the horizontal force, and `'xhat'` is `'x'` without this term.

(sec-igf)=
## Integrated Green functions

The force of a point charge varies rapidly close to the origin, and a grid that is fine enough to resolve it is usually not practical. The integrated Green function (IGF) method alleviates this problem by integrating the force over each grid cell. It has been used for some time in space charge calculations, because the integral can be performed analytically.

The same is true here for the integral along the bunch. It is the difference of the potential between the two ends of the cell, so the integrated Green function is

$$
G(x, y, \xi) = \frac{\psi(x, y, \xi + h/2) - \psi(x, y, \xi - h/2)}{2h}.
$$ (eq-igf)

where $\psi$ is one of the [three potentials](#eq-psi-s) and $h = \Delta z/2\rho$ is the scaled size of the cell. This is exact. It requires no numerical integration, and no derivative of the density. Note that the integration is along $z$ only, and not over the transverse dimensions of the cell.

[](#tab-igf-x) shows the improvement over the numerical integration that was used up to v0.2.0. Most of this is due to a single cell. The numerical integration could not handle the cell at the origin and set it to zero, whereas the closed form gives its correct value. In addition, the closed form is applied to every cell, and the numerical integration was only applied to those closest to $z = 0$. In this example it is also roughly five times faster to compute.

:::{table} Error of the horizontal wakefield at the center of the bunch, for the closed-form IGF and for the numerical IGF of v0.2.0. The bunch is that of the example above, and the grid covers ±5σ in each dimension. The reference is a direct sum of the Liénard-Wiechert fields.
:label: tab-igf-x

| Grid | Closed form | Numerical |
|---|---|---|
| 17 × 17 × 33 | 1.1% | 7.5% |
| 33 × 33 × 65 | 0.3% | 2.2% |
| 65 × 65 × 129 | 0.1% | 0.8% |
:::

The longitudinal wakefield is more demanding. [](#tab-igf-s) shows that the IGF is three to five times more accurate than the potential in this example, even though the potential is convolved with the exact derivative of the density. For a bunch of simulated particles the derivative must be computed numerically, which adds noise.

:::{table} Largest error of the longitudinal wakefield at seven points in the bunch, relative to the wakefield at the center. The bunch, grid and reference are the same as in the previous table.
:label: tab-igf-s

| Grid | `'Es_IGF'` | `'s'` |
|---|---|---|
| 33 × 33 × 65 | 9% | 47% |
| 65 × 65 × 129 | 7% | 22% |
| 129 × 129 × 257 | 3% | 10% |
:::

Unfortunately, the errors of the longitudinal wakefield are still several percent on these grids. They are close to zero at the center of the bunch and have opposite signs on its two sides, which could be due to treating the density as constant within each cell. In this example the error depends only on the spacing in $z$, and is unchanged when the number of transverse points is increased from 33 to 97. It is therefore best to spend the grid points in the $z$ dimension.

The error is mostly in the space charge field, which does not depend on the bending radius. It is therefore a larger fraction of the wakefield in a weaker bend. For a bending radius of 25 m, the error of the IGF is up to about 10% of the peak on the 65 × 65 × 129 grid, and 6% on the 129 × 129 × 257 grid.
