---
title: Transverse forces
---

There are different formulas in the literature for the transverse force of a bunch on itself in a bend. PyCSR3D uses the complete Lorentz force multiplied by the curvature factor $1 + x$, as in Mayes [@mayes2021], where $x$ is the horizontal offset divided by the bending radius. Cai and Ding [@cai2020, Eqs. 14 and 15] have this factor on the magnetic field only:

| | This package | Cai and Ding |
|---|---|---|
| Horizontal | $(1+x)(E_x - \beta B_y)$ | $E_x - \beta(1+x)B_y$ |
| Vertical | $(1+x)(E_y + \beta B_x)$ | $E_y + \beta(1+x)B_x$ |

These can be understood as the forces on two different particles, shown in [](#fig-test-particles).

:::{figure} figures/test-particles.svg
:label: fig-test-particles
:alt: Two concentric arcs. On the inner one, the source moves from its start to its end. On the outer one, two test particles start together. The one with the speed of the source ends behind the radius through the source, and the one with its angular velocity ends on it.
:width: 90%

Two observation particles that start next to the source, at a distance $x$ outside of its orbit. The particle with the same speed as the source (blue) has a longer way to go, and falls behind. The particle with the same angular velocity (black) must move faster by the factor $1+x$ in order to keep up. The figure is drawn to scale for $x = 0.3$, which is far larger than in a real bunch.
:::

The first particle has the same speed β as the source, and the force on it is $E_x - \beta B_y$. This is the relevant case for a bunch, because its particles have nearly the same energy and therefore nearly the same speed. The curvature factor enters when the equation of motion is written in terms of the position $s$ along the reference orbit, because a particle at larger radius takes longer to cover the same $ds$. It multiplies the complete force. Stupakov [@stupakov2022, Eq. A18] arrives at the same factor from a Hamiltonian.

The second particle has the same angular velocity as the source. Its speed is $\beta(1+x)$, and the force on it is $E_x - \beta(1+x)B_y$.

The offset $x$ is of order $10^{-5}$ in a typical bunch, so one might expect the two formulas to agree. However, the electric and magnetic forces of a relativistic bunch nearly cancel, and what remains is also small. The two differ by $xE_x$, which is not part of this cancellation. For the Gaussian bunch in [](wakes.md), the formula of Cai and Ding gives a horizontal wakefield that is 14% smaller at the center.

Up to v0.2.0 the package also contained the potentials of Cai and Ding, in order to reproduce the results of their paper. They were the components `'x'`, `'xhat'` and `'y'` of `green_mesh`, which are now the potentials of the complete force. Version 0.2.0 can be used to reproduce the earlier results.
