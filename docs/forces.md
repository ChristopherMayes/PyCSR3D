---
title: Transverse forces
---

The transverse wakefields are the Lorentz force on a particle in the bunch, multiplied by the curvature factor $1 + x$ [@stupakov2022; @pycsr3d]. Here $x$ is the horizontal offset divided by the bending radius. The horizontal and vertical forces are

```{math}
:enumerated: false

F_x = (1+x)(E_x - \beta c B_y), \qquad F_y = (1+x)(E_y + \beta c B_x).
```

The particles in a bunch have nearly the same energy, and therefore nearly the same speed β. The factors in parentheses are the Lorentz force on a particle with this speed that is moving along the bend.

The curvature factor is due to the use of the position $s$ along the reference orbit as the independent variable. [](#fig-curvature) shows that a particle at a larger radius has a longer path, and takes longer by the factor $1 + x$ to reach the same $s$. The force acts for this additional time, so the change in momentum per unit $s$ is larger by the same factor. The factor also follows from the Hamiltonian for the motion in a bend, as shown by Stupakov [@stupakov2022, Eqs. A10 and A18].

:::{figure} figures/curvature.svg
:label: fig-curvature
:alt: Two concentric arcs that start on the same radius. The particle on the inner arc, the reference orbit, has reached the next radius. The particle on the outer arc has moved the same distance, and has not reached that radius yet.
:width: 80%

Two particles with the same speed that start at the same position $s$, on the reference orbit (red) and at a distance $x$ outside of it (blue). The open circles are the particles at the start, and the solid dots are the same particles at a later time. Both have moved the same distance, but the outer particle has not yet reached the same $s$. The figure is drawn to scale for $x = 0.3$, which is far larger than in a real bunch.
:::

The electric and magnetic forces of a relativistic bunch nearly cancel, so the package always computes the two together. This is done by the components `'Fx_IGF'` and `'Fy_IGF'` of `green_mesh`, as described in [](wakes.md). Their potentials are derived in [](derivation.md).
