---
title: Integrated Green functions
---

The force of a point charge varies rapidly close to the origin, and a grid that is fine enough to resolve it is usually not practical. The integrated Green function (IGF) method alleviates this problem by integrating the force over each grid cell. It has been used for some time in space charge calculations, because the integral can be performed analytically.

The same is true here for the integral along the bunch. It is the difference of the potential between the two ends of the cell, so the integrated Green function is

$$
G(x, y, \xi) = \frac{\psi(x, y, \xi + h/2) - \psi(x, y, \xi - h/2)}{2h}.
$$ (eq-igf)

where $\psi$ is one of the [three potentials](#eq-psi-s) and $h = \Delta z/2\rho$ is the scaled size of the cell. This is exact. It requires no numerical integration, and no derivative of the density. Note that the integration is along $z$ only, and not over the transverse dimensions of the cell.

[](#tab-igf-x) shows the improvement over the numerical integration that was used up to v0.2.0. Most of this is due to a single cell. The numerical integration could not handle the cell at the origin and set it to zero, whereas the closed form gives its correct value. In addition, the closed form is applied to every cell, and the numerical integration was only applied to those closest to $z = 0$. In this example it is also roughly five times faster to compute.

:::{table} Error of the horizontal wakefield at the center of the bunch, for the closed-form IGF and for the numerical IGF of v0.2.0. The bunch is a spherically symmetric Gaussian with an rms size of 10 μm, the bending radius is 1 m, γ = 500, and the grid covers ±5σ in each dimension. The reference is a numerical integral of the Liénard-Wiechert fields.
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

Unfortunately, the errors of the longitudinal wakefield are still several percent on these grids. They are close to zero at the center of the bunch and have opposite signs on its two sides, which could be due to treating the density as constant within each cell. In this example the error depends only on the spacing in $z$, and is unchanged when the number of transverse points is increased from 33 to 97.

The error is mostly in the space charge field, which does not depend on the bending radius. It is therefore a larger fraction of the wakefield in a weaker bend. For a bending radius of 25 m, the error of the IGF is up to about 10% of the peak on the 65 × 65 × 129 grid, and 6% on the 129 × 129 × 257 grid.
