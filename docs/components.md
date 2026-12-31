---
title: Green function components
---

The argument `component` of [`green_mesh`](#api-green-mesh) selects one of these Green functions:

| Component | Wakefield | Convolve with | Multiply by |
|---|---|---|---|
| `'Es_IGF'` | $E_s$ | the density | $\beta^2/\rho^2 \cdot dx\,dy\,dz$ |
| `'Fx_IGF'` | $F_x$ | the density | $\beta^2/\rho^2 \cdot dx\,dy\,dz$ |
| `'Fy_IGF'` | $F_y$ | the density | $\beta^2/\rho^2 \cdot dx\,dy\,dz$ |
| `'s'` | $E_s$ | the $z$ derivative of the density | $\beta^2/\lvert\rho\rvert \cdot dx\,dy\,dz$ |
| `'x'` | $F_x$ | the $z$ derivative of the density | $\beta^2/\lvert\rho\rvert \cdot dx\,dy\,dz$ |
| `'y'` | $F_y$ | the $z$ derivative of the density | $\beta^2/\lvert\rho\rvert \cdot dx\,dy\,dz$ |
| `'phi'` | $\phi/\rho$ | the $z$ derivative of the density | $\beta^2/\lvert\rho\rvert \cdot dx\,dy\,dz$ |
| `'xhat'` | $F_x - \phi/\rho$ | the $z$ derivative of the density | $\beta^2/\lvert\rho\rvert \cdot dx\,dy\,dz$ |

The first three are [integrated Green functions](igf.md), and are recommended. The others are the [potentials](derivation.md).

## Forces

$E_s$ is the longitudinal electric field, and $\phi$ is the scalar potential. The transverse forces per unit charge are

```{math}
:enumerated: false

F_x = \left(1 + \frac{x}{\rho}\right)(E_x - \beta c B_y), \qquad F_y = \left(1 + \frac{x}{\rho}\right)(E_y + \beta c B_x).
```

This is the Lorentz force on a particle that moves along the bend with the same speed as the source, multiplied by the [curvature factor](#fig-curvature). All of the components include space charge.

## Units

For a density normalized to one, the products in the table are wakefields in 1/m². Multiply them by $Q/4\pi\epsilon_0$ for a wakefield in V/m, where $Q$ is the charge of the bunch.

## Coordinates and signs

- $x$ is positive away from the center of the bend, and $z$ is positive toward the head of the bunch.
- For a negative `rho` the bend is in the opposite direction, and positive $x$ is toward its center. The horizontal force changes sign and is mirrored in $x$. The other wakefields are mirrored in $x$.
- A negative $E_s$ means that the particles lose energy.

## Grid

The Green function is returned on a grid of twice the size in each dimension, as needed by `fftconvolve3`. The convolved wakefield is on the same grid as the density.

To compute the wakefield somewhere else, use the argument `offset`. It is the position of the center of the wakefield grid relative to the center of the density grid, in meters. For example, `offset=(0, 0, 1e-3)` gives the wakefield 1 mm ahead of the bunch. The offset is in the coordinates above for either sign of `rho`, and does not have to be a whole number of cells.

## Limits

The wakefields are for the steady state, and for a bunch that is small compared to the bending radius. The transients at the ends of a bend and the shielding by a vacuum chamber are not included.
