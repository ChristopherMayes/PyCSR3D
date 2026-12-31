---
title: Validation
---

Here we compare PyCSR3D with results that do not use its formulas. The potentials are checked first for a point charge, and then the wakefield is checked for a Gaussian bunch against an analytic formula, a numerical integral of the fields, and sums over particles.

## Potentials

The derivative of each transverse potential along the bunch must be the force of a point charge. In extended precision, the two agree to at least 15 digits at random points. The functions in the package use double precision and an approximate solution for the retarded angle, which limits their accuracy. Their differences agree with the integral of the exact force to within 0.2% at typical positions in a bunch, for γ = 500 and γ = 5000.

The [derivation](derivation.md) has also been repeated using computer algebra. The result is identical to the equations as they are written on that page, and to the functions in `csr3d/core.py`: `psi_s` is Eq. [](#eq-psi-s), `psi_x` is Eq. [](#eq-psi-x) plus the constant $1/\beta$, and `psi_y` is Eq. [](#eq-psi-y). The constant has no effect on the wakefield.

Independently, the potentials have been verified symbolically in Mathematica. Their derivatives along the bunch are identical to the forces from the Liénard-Wiechert fields, for any position and energy. The [Mathematica script](check_potentials.wl) can be downloaded and run in a few seconds.

## Wakefield of a Gaussian bunch

The test bunch is parameter set A of Mayes [@mayes2021]: a spherically symmetric Gaussian with an rms size of 10 μm, in a bend with a radius of 1 m. The reference method is a numerical integral of the Liénard-Wiechert fields, because it uses neither a grid nor a potential, and because every source particle is on its own circle.

[](#tab-stupakov) compares the horizontal force with this reference and with the analytic formula of Stupakov [@stupakov2022, Eqs. 42 and 43]. The analytic formula agrees with the integral to about one part in $10^4$. The IGF agrees to within 0.1% at $z = 0$, and to about 0.2% elsewhere due to the finite size of the grid cells.

:::{table} Horizontal force per unit charge in units of $Q/4\pi\epsilon_0\rho\sigma_z$ at six points in the plane $y = 0$, for the test bunch with γ = 2000. The formula of Stupakov is for γ = ∞, so the space charge force of a straight beam has been added to it. The last column is computed on a grid of 65 × 65 × 129 points that covers ±5σ in each dimension.
:label: tab-stupakov

| x/σ | z/σ | Stupakov | Integral | `'Fx_IGF'` |
|---|---|---|---|---|
| 0 | 0 | 2.9478 | 2.9480 | 2.9457 |
| 1.25 | 0 | 2.6965 | 2.6967 | 2.6954 |
| −1.25 | 0 | 2.6792 | 2.6796 | 2.6783 |
| 0 | 0.9375 | 1.8399 | 1.8402 | 1.8426 |
| 0 | −0.9375 | 2.3103 | 2.3102 | 2.3051 |
| 1.25 | 0.9375 | 1.6779 | 1.6784 | 1.6805 |
:::


The horizontal wakefield along the bunch also agrees with the LW3D simulation of Mayes [@mayes2021, Fig. 6] to within 1% of its peak, for γ = 500. This is an independent check, because LW3D sums the Liénard-Wiechert fields of the individual particles without smoothing. The simulation used 624 million particles, which is the number of electrons in a bunch with a charge of 100 pC.

The longitudinal and vertical wakefields are compared with the integral only. At $z = 0$ they agree to within 0.5%, but the errors of the longitudinal wakefield are larger elsewhere, as described in [](igf.md).

## Sum over particles

The functions `particle_wake`, `particle_force` and `particle_fields` are a separate calculation, because they use neither the potentials nor a grid. For single particles with random positions and momenta, including particles at rest or moving backward, the fields and forces agree with the textbook form of the Liénard-Wiechert fields to 8 digits, for γ from 2 to 10000. In the single precision of a GPU the force of a bunch agrees with the double precision result to within 0.1% in most cases. The largest differences are due to the rounding of the positions of the closest particles, and are far smaller than the noise.

[](#fig-wakefield) includes the horizontal wakefield summed over 624 million particles, at the same positions as the LW3D simulation. The [notebook](../examples/particle_wake.ipynb) compares maps of the longitudinal and horizontal wakefields with those on a grid.

Except for those with hundreds of millions of particles, all of these comparisons are repeated by the test suite of the package.
