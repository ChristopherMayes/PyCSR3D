---
title: Exact potentials for the 3D steady-state CSR wakefield
short_title: Exact potentials
authors:
  - name: Christopher Mayes
# In the PDF, MyST drops the LaTeX environment `gathered` without a warning. Use `aligned`.
exports:
  - id: pdf
    format: typst
    template: ./pdf
    output: exports/exact-potentials.pdf
    site: https://christophermayes.github.io/PyCSR3D
    repository: https://github.com/ChristopherMayes/PyCSR3D
downloads:
  - id: pdf
    title: PDF
  - file: derivation.md
    title: MyST Markdown
  - file: check_potentials.wl
    title: Mathematica check
abstract: |
  Coherent synchrotron radiation (CSR) is an important and often detrimental effect in particle accelerators. In the steady state the wakefield of a bunch can be computed efficiently by a convolution, but the force of a point charge varies too rapidly close to the source to be used directly on a practical grid. This problem can be alleviated by using the integral of the force along the bunch, which is called a potential. Here we derive potentials in closed form for the longitudinal field and for both transverse forces. They include space charge and the curvature of the orbit, and are exact in the energy. For a Gaussian test bunch the horizontal wakefield computed from them agrees with a direct simulation of 624 million particles to within 1% of its peak.
---

## Introduction

Coherent synchrotron radiation (CSR) is an important effect in the bunch compressors of free electron lasers and linear colliders. When a short bunch moves on an arc, the radiation emitted by its tail reaches the particles ahead of it, and changes their energy and their direction. The force on a particle due to the bunch as a whole is called the CSR wakefield, and is usually calculated with one-dimensional models [@mayes2021]. These have been successful, but the electric field of an infinitely thin line of charge is infinite, and they do not describe how the force varies across the bunch.

The transverse force has a long history. In 1986 Talman pointed out that the force on a particle in a thin bunch on a circular orbit grows logarithmically as the transverse size goes to zero [@talman1986]. Lee argued in 1990 that its effect is nearly canceled by the change in the potential energy of the beam [@lee1990]. In 1996 Derbenev and Shiltsev found that a smaller centripetal force remains after this cancellation, and that it does not depend on the transverse size of the bunch [@derbenev1996].

In 2017 Cai developed a two-dimensional model for the steady state, in which the bunch has been in the bend for long enough that the force between two particles depends only on their positions and not on the time [@cai2017]. It makes no approximation in the retarded angle or the energy. Cai and Ding extended it to three dimensions in 2020 [@cai2020]. The wakefield is then a convolution, which can be computed efficiently, but the force of a point charge has a strong singularity at the origin. Their solution is to find potential functions and to integrate by parts, so that the density is differentiated instead. Their longitudinal potential is correct. However, their transverse potentials are for forces in which the curvature of the orbit is only partly included, and they do not give the correct wakefield of a bunch. This is described in the [appendix](#sec-cai-ding).

In 2021 Mayes computed the transverse wakefields from the Lorentz force directly [@mayes2021], with the curvature factor on the complete force [@pycsr3d], and compared them with a direct simulation of every electron in the bunch. A potential was not available for this force, so it was integrated numerically over the grid cells closest to the source. This is slow, and limits the accuracy on a coarse grid. In 2022 Stupakov derived an analytic formula for the transverse force of a bunch in the limit of infinite energy, which agrees with these calculations [@stupakov2022].

Here we derive the potentials for the longitudinal field and for the complete transverse forces of a point charge. They include radiation and space charge, and make no approximation in the energy or in the retarded angle. We first define the geometry and the forces, then show that all three potentials follow from two elliptic integrals, and finally use them to compute the wakefield of a Gaussian bunch.

## Geometry

:::{figure} figures/geometry.svg
:label: fig-geometry
:alt: The orbit seen from above. The source is on the orbit, and its retarded position is behind it by the arc beta kappa. The observer is ahead of the source, at the distance x outside the orbit. The angle at the center between the retarded position and the observer is 2 alpha, and between the source and the observer it is 2 xi. A dashed line of length kappa joins the retarded position to the observer.
:width: 90%

Geometry of a source particle and an observation particle, seen from above for $y = 0$. The solid red dot is the source at the current time, and the open circle is its retarded position. The dashed line is the path of the field that arrives at the observation particle now, during which the source has moved along the arc $\beta\kappa$. All lengths are in units of the bending radius. The figure is drawn to scale for $\beta = 0.6$, because at a realistic energy the source nearly catches up with its own field.
:::

[](#fig-geometry) shows the geometry. The axes $x$, $y$ and $s$ are right-handed, with $x$ away from the center of the bend and $s$ along the motion. The coordinates $x$, $y$ and $\xi = (z - z')/2\rho$ are the $\chi$, $\zeta$ and $\xi$ of Cai and Ding, where $z$ and $z'$ are the positions of the observation particle and of the source along the bunch.

We use SI units. The coordinates $x$ and $y$ are in units of the bending radius ρ, as are all other lengths in the formulas unless ρ appears explicitly.

The source particle moves on the unit circle with speed $\beta c$, and $\gamma = 1/\sqrt{1 - \beta^2}$. The observation particle is at radius $q \equiv 1 + x$ and height $y$, and is ahead of the source by the angle $2\xi$. The field that it sees was emitted when the source was at its retarded position, which is behind the observation particle by the angle $2\alpha$. The distance between these two points is

```{math}
:label: eq-kappa

\kappa^2 = x^2 + y^2 + 4 q \sin^2\alpha = a - 2 q \cos 2\alpha, \qquad a = 1 + q^2 + y^2.
```

While the field travels this distance, the source moves along the arc $\beta\kappa$. Therefore

```{math}
:label: eq-retarded

\xi = \alpha - \frac{\beta\kappa}{2}, \qquad D = \kappa - \beta q \sin 2\alpha, \qquad d\xi = \frac{D}{\kappa}\, d\alpha \quad \text{at fixed } x, y,
```

in which $D$ is the factor that appears in the denominator of the Liénard-Wiechert potentials. Because $D$ is positive, ξ increases with α, and therefore each ξ has only one retarded angle.

## Forces

The observation particle moves with speed $\beta c$ along $s$, and the Lorentz force on it per unit charge is $E_x - \beta c B_y$ in the horizontal plane and $E_y + \beta c B_x$ in the vertical plane. The change of its momentum per unit $s$ is this force multiplied by $1 + x$.

The factor $1 + x$ is the curvature factor, and is due to the use of $s$ as the independent variable. [](#fig-curvature) shows that a particle at a larger radius takes longer to reach the same $s$. For a particle with speed $\beta c$ the position $s$ advances at the rate $\beta c/(1+x)$, so the change of its momentum per unit $s$ is larger than the force by this factor. This is shown by Stupakov in his Eqs. A10 and A18 [@stupakov2022]. The factor changes the force only by the order of $x$. What is important is that it multiplies the electric and the magnetic term equally, because the two nearly cancel.

:::{figure} figures/curvature.svg
:label: fig-curvature
:alt: Two concentric arcs that start on the same radius. The particle on the inner arc, the reference orbit, has reached the next radius. The particle on the outer arc has moved the same distance, and has not reached that radius yet.
:width: 80%

Two particles with the same speed that start at the same position $s$, on the reference orbit (red) and at a distance $x$ outside of it (blue). The open circles are the particles at the start, and the solid dots are the same particles at a later time. Both have moved the same distance, but the outer particle has not yet reached the same $s$. The figure is drawn to scale for $x = 0.3$, which is far larger than in a real bunch.
:::

The aim is to integrate these forces along the bunch in closed form. We therefore define the potentials $\psi_s$, $\psi_x$ and $\psi_y$ by

```{math}
:label: eq-psi-definition

\begin{aligned}
E_s &= \frac{e}{4\pi\epsilon_0\rho^2}\,\frac{\beta^2}{2}\frac{\partial\psi_s}{\partial\xi}, \\[4pt]
(1+x)(E_x - \beta c B_y) &= \frac{e}{4\pi\epsilon_0\rho^2}\,\frac{\beta^2}{2}\frac{\partial\psi_x}{\partial\xi}, \\[4pt]
(1+x)(E_y + \beta c B_x) &= \frac{e}{4\pi\epsilon_0\rho^2}\,\frac{\beta^2}{2}\frac{\partial\psi_y}{\partial\xi},
\end{aligned}
```

where $e$ is the charge of the source. The potentials are dimensionless. The curvature factor also applies to the longitudinal field. It is left out of $\psi_s$ here, and can be restored by multiplying $\psi_s$ by $1 + x$.

The left sides follow directly from the Liénard-Wiechert fields. In terms of the retarded angle, and with $h \equiv 1 - \beta^2 q \cos 2\alpha$, they are

```{math}
:label: eq-lw-forces

\begin{aligned}
E_s &= \frac{h\,(\sin 2\alpha - \beta\kappa\cos 2\alpha) - \beta^2 \kappa D \sin 2\alpha}{D^3}, \\[4pt]
(1+x)(E_x - \beta c B_y) &= \frac{q}{D^3}\Big[ h\,\big(q - \cos 2\alpha - \beta\kappa\sin 2\alpha + \beta^2 (1 - q\cos 2\alpha)\big) \\
&\qquad\quad + \beta^2 D\,(\kappa\cos 2\alpha - \beta q \sin 2\alpha) \Big], \\[4pt]
(1+x)(E_y + \beta c B_x) &= \frac{q\,y}{D^3}\Big[ h\,(1 - \beta^2\cos 2\alpha) - \beta^3 D \sin 2\alpha \Big],
\end{aligned}
```

in units of $e/4\pi\epsilon_0\rho^2$. These are the expressions that the derivatives of the potentials must reproduce.

## Derivation

### Fields of the source

In this section the fields $E$ and $cB$ are in units of $e/4\pi\epsilon_0\rho^2$, the scalar and vector potentials $\phi$ and $cA$ are in units of $e/4\pi\epsilon_0\rho$, and the time is in units of $\rho/c$. The Liénard-Wiechert potentials of the source are then $\phi = 1/D$ and $c\mathbf{A} = \boldsymbol{\beta}_\text{ret}\,\phi$, where $\boldsymbol{\beta}_\text{ret}$ is its velocity at the retarded position. The components along the axes of the observation particle are

```{math}
:label: eq-lw-potentials

\phi = \frac{1}{D}, \qquad cA_x = \frac{\beta \sin 2\alpha}{D}, \qquad cA_s = \frac{\beta \cos 2\alpha}{D}, \qquad cA_y = 0.
```

In the steady state these are functions of the angle θ of the observation particle and of the time only through $\theta - \beta t = 2\xi$. The derivatives are therefore related by

```{math}
:label: eq-steady-state

\frac{\partial}{\partial t} = -\beta \frac{\partial}{\partial\theta}, \qquad \frac{\partial}{\partial\theta} = \frac{1}{2}\frac{\partial}{\partial\xi}.
```

This is the step that makes the rest possible, because every derivative with respect to time or angle becomes a derivative along the bunch.

### Forces from the scalar and vector potentials

Using $\mathbf{E} = -\nabla\phi - \partial_t (c\mathbf{A})$ and $c\mathbf{B} = \nabla\times (c\mathbf{A})$ in cylindrical coordinates, the transverse forces are

```{math}
:label: eq-forces-from-potentials

\begin{aligned}
E_x - \beta c B_y &= -\frac{\partial\phi}{\partial x} + \frac{\beta}{q}\frac{\partial (q\,cA_s)}{\partial x} + \beta\left(1 - \frac{1}{q}\right)\frac{\partial (cA_x)}{\partial\theta}, \\[4pt]
E_y + \beta c B_x &= -\frac{\partial}{\partial y}\left(\phi - \beta cA_s\right).
\end{aligned}
```

Multiplying by the curvature factor $q$ gives

```{math}
:label: eq-fx

F_x \equiv q\,(E_x - \beta c B_y) = -\frac{\partial}{\partial x}\Big[q\,(\phi - \beta cA_s)\Big] + \phi + \frac{\beta x}{2}\frac{\partial (cA_x)}{\partial\xi},
```

```{math}
:label: eq-fy-es

\begin{aligned}
F_y \equiv q\,(E_y + \beta c B_x) &= -\frac{\partial}{\partial y}\Big[q\,(\phi - \beta cA_s)\Big], \\[4pt]
E_s &= -\frac{1}{2q}\frac{\partial}{\partial\xi}\Big(\phi - \beta q\,cA_s\Big),
\end{aligned}
```

where the derivatives with respect to $x$ and $y$ are taken at fixed ξ. The longitudinal field and the vertical force are each a derivative of a single function. The horizontal force has two additional terms. The first is the scalar potential $\phi$ itself, and the second vanishes on the orbit.

### Integration along the bunch

The potentials are the integrals of these forces over ξ, multiplied by $2/\beta^2$. The derivatives with respect to $x$ and $y$ can be taken outside of the integrals, so there are only two integrals to do. We define $r^2 = x^2 + y^2$ and $m = -4q/r^2$, and write $F(\alpha|m)$ and $E(\alpha|m)$ for the incomplete elliptic integrals of the first and second kind. Both integrals simplify because the factor $D$ in $d\xi = (D/\kappa)\,d\alpha$ cancels the denominator of $\phi$ and $A_s$:

```{math}
:label: eq-u

U \equiv \int \phi\, d\xi = \int \frac{d\alpha}{\kappa} = \frac{F(\alpha|m)}{r},
```

```{math}
:label: eq-v

\begin{aligned}
V \equiv \int q\,(\phi - \beta cA_s)\, d\xi &= \int \frac{q\,(1 - \beta^2\cos 2\alpha)}{\kappa}\, d\alpha \\[4pt]
&= \left(q - \frac{\beta^2 a}{2}\right)\frac{F(\alpha|m)}{r} + \frac{\beta^2}{2}\, r\, E(\alpha|m).
\end{aligned}
```

The last step uses $\kappa = r\sqrt{1 - m\sin^2\alpha}$ and $\cos 2\alpha = (a - \kappa^2)/2q$.

These two integrals have a simple physical meaning. The retarded positions of a source at different ξ lie on an arc of the unit circle, with the element of length $2\,d\alpha$. $U$ is therefore half the electrostatic potential of a uniformly charged arc, evaluated at the observation particle, and

```{math}
:label: eq-arc

V = \frac{q}{2}\left(\phi_\text{arc} - \beta^2 A_\text{arc}\right), \qquad \phi_\text{arc} = \int \frac{2\,d\alpha}{\kappa}, \qquad A_\text{arc} = \int \frac{2\cos 2\alpha\,d\alpha}{\kappa},
```

where $A_\text{arc}$ is the $s$ component of the vector potential of the same arc with a uniform current, in the corresponding units. The arc filament is a known problem in magnetostatics, and was solved in terms of incomplete elliptic integrals by Urankar in 1980 [@urankar1980].

The longitudinal potential does not need an integral:

$$
\psi_s = -\frac{\phi - \beta q\,cA_s}{\beta^2 q}
$$ (eq-psi-s-from-phi)

The vertical potential is a derivative of $V$:

$$
\psi_y = -\frac{2}{\beta^2}\frac{\partial V}{\partial y}
$$ (eq-psi-y-from-v)

The horizontal potential contains the two additional terms:

$$
\psi_x = \frac{2}{\beta^2}\left(U - \frac{\partial V}{\partial x}\right) + \frac{x \sin 2\alpha}{D}
$$ (eq-psi-x-from-v)

Note that the fields are never separated into a velocity and an acceleration part. The closed forms are therefore for radiation and space charge together.

The integral $V$ also appears in the dynamics. In the Hamiltonian for the motion in a bend, Eq. A8 of Stupakov [@stupakov2022], $\phi$ and $A_s$ enter only in the combination $q\,(\phi - \beta cA_s)$ in these units. This is the integrand of $V$.

## Potentials

Carrying out the derivatives in Eqs. [](#eq-psi-y-from-v) and [](#eq-psi-x-from-v), as described in the [appendix](#sec-derivatives), gives the potentials explicitly. It is useful to define

```{math}
:label: eq-abbreviations

d = r^2 + 4q, \qquad u_\pm = q^2 - 1 \pm y^2, \qquad g = 2q - \beta^2 a,
```

and to write $F \equiv F(\alpha|m)$ and $E \equiv E(\alpha|m)$.

### Longitudinal potential

With $\phi$ and $cA_s$ written out, Eq. [](#eq-psi-s-from-phi) is

$$
\psi_s = -\frac{1 - \beta^2 q \cos 2\alpha}{\beta^2 q D}
$$ (eq-psi-s)

This is the sum of the radiation and space charge potentials of Cai and Ding for the longitudinal field, their Eqs. 23 and B7. It contains no integral.

### Horizontal potential

$$
\begin{aligned}
\psi_x = {} & \frac{1 + \beta^2 q}{\beta^2 r}\,F + \frac{u_- - \beta^2 q\, u_+}{\beta^2 r d}\,E + \frac{g\, u_- \sin 2\alpha}{\beta^2 r^2 d\, \kappa} \\[4pt]
& - \frac{q\,(q - \cos 2\alpha)(1 - \beta^2 \cos 2\alpha)}{\beta \kappa D} + \frac{x \sin 2\alpha}{D}
\end{aligned}
$$ (eq-psi-x)

### Vertical potential

$$
\psi_y = y \left[ \frac{F}{r} + \frac{g}{\beta^2 r d}\,E + \frac{2 q g \sin 2\alpha}{\beta^2 r^2 d\, \kappa} - \frac{q\,(1 - \beta^2 \cos 2\alpha)}{\beta \kappa D} \right]
$$ (eq-psi-y)

These are exact for any energy, and hold for $r > 0$. A function of $x$ and $y$ can be added to each potential, with no effect on the force or on the wakefield.

:::{figure} figures/potentials.svg
:label: fig-potentials
:alt: Three panels with psi_s, psi_x and psi_y against xi on a scale that is logarithmic on both sides of zero. All three change fastest close to the source. Ahead of the source psi_s rises slowly from about minus 400 to 0.
:width: 90%

Potentials of the longitudinal field (top), the horizontal force (middle) and the vertical force (bottom) along the bunch, for $x = y = 10^{-5}$ and $\gamma = 500$. For a bending radius of 1 m this is an offset of 10 μm in each plane. The horizontal scale is logarithmic on both sides of the source. The rapid change near $\xi \approx -1.5 \times 10^{-8}$ is where the observation particle is close to the tangent to the orbit at the retarded position of the source, and is therefore inside the cone of its radiation. The long tail of $\psi_s$ ahead of the source is also due to radiation.
:::

[](#fig-potentials) shows the potentials for a point close to the orbit. Interestingly, the horizontal force at a small distance behind the source is about three times the force at the same distance ahead of it. This is because, at distances larger than $r$, the first term of Eq. [](#eq-psi-x) varies as $-\ln|\xi|$ behind the source and as $\tfrac{1}{3}\ln\xi$ ahead of it, where the retarded angle is $\alpha \approx (6\xi)^{1/3}$. In this example the ratio is within 1% of three for $10^{-6} < |\xi| < 10^{-3}$. The same factor of three appears in the analytic formula of Stupakov, his Eq. 42 [@stupakov2022].

### Effective horizontal force

The term $\phi$ in the horizontal force has the potential $\psi_\phi = 2U/\beta^2$. The force without this term, $F_x - \phi$, is the effective force of Cai and Ding, and the renormalized force of Stupakov in his Eq. A20 [@stupakov2022]. It is the force to use when the total energy is the dynamical variable, and for a bunch it is the centripetal force of Derbenev and Shiltsev [@derbenev1996]. For a round Gaussian bunch we find $-2.0\,\lambda_z/4\pi\epsilon_0\rho$ per unit charge at the center, where $\lambda_z$ is the charge per unit length, in agreement with their result. The potential of the effective force is $\hat\psi_x = \psi_x - \psi_\phi$.

## Wakefield of a bunch

The wakefield of a bunch is the convolution of the force of a point charge with the charge density. Integrating by parts along the bunch gives

$$
W(x, y, z) = \frac{Q \beta^2}{4\pi\epsilon_0 \rho} \iiint \psi\left(\frac{x - x'}{\rho}, \frac{y - y'}{\rho}, \frac{z - z'}{2\rho}\right) \frac{\partial\lambda}{\partial z'}\, dx'\, dy'\, dz',
$$ (eq-wake)

where $Q$ is the charge of the bunch, $\lambda(x', y', z')$ is its density normalized to one, and ψ is one of the three potentials. Here the positions are lengths, and $W$ is the corresponding field or force per unit charge in V/m. The force on a particle is $eW$, and $eQ/4\pi\epsilon_0 = N r_c m c^2$ for a bunch of $N$ particles, which is the form used by Mayes [@mayes2021]. Equation [](#eq-wake) assumes that the bunch is small compared to the bending radius, because it treats every source particle as if it were on the same circle.

In a discrete convolution the force is integrated over each grid cell instead. The integral over a cell along the bunch is exactly the difference of the potential between its two ends, so this integrated Green function requires no numerical integration along the bunch. In other words, this difference is the force of a uniformly charged arc that fills the cell and moves with the bunch. The accuracy of the method on a grid is described in [](igf.md).

Two points require care. The first is that the transverse potentials grow as $1/r$ close to the line $x = y = 0$, due to the space charge force. This term is odd in $x$ and $y$, and is therefore integrable. On a grid we take the value on this line to be the average of the potential at $x = \pm\Delta x/2$, where $\Delta x$ is the grid spacing. The second is that the retarded angle α must be found from ξ. For this we use the solution of Cai and Ding, which expands the condition to fourth order in α [@cai2020]. The potentials themselves are exact in α.

## Comparison with other calculations

The potentials were first checked for a point charge. Their derivatives along the bunch are identical to the forces in Eq. [](#eq-lw-forces) for any position and energy. This was verified symbolically in Mathematica, and independently by repeating the derivation with computer algebra.

:::{figure} figures/wakefield.svg
:label: fig-wakefield
:alt: Two panels over the position along the bunch. In the upper panel the wakefield is a peak near the center of the bunch that falls off more slowly toward the tail, and the five results lie on top of each other. In the lower panel their differences are smaller than 0.2 percent of the peak. The sum over particles and LW3D are at the same positions, and scatter by similar amounts.
:width: 90%

Horizontal wakefield along a Gaussian bunch at $x = y = 0$ (top), and its difference from the analytic formula of Stupakov in percent of the peak (bottom). The bunch is spherically symmetric with an rms size of $\sigma$ = 10 μm, the bending radius is 1 m, and γ = 500. The solid line is the convolution of the charge density with the integrated Green function of $\psi_x$, on a grid of 65 × 65 × 129 points that covers $\pm 5\sigma$ in each dimension. The dashed line is the formula of Stupakov for $\gamma = \infty$, his Eqs. 42 and 43, the circles are a numerical integral of the Liénard-Wiechert fields, the diamonds are the LW3D simulation in Fig. 6 of Mayes [@mayes2021] with 624 million particles, and the crosses are a direct sum of these fields at the same positions, over the same number of randomly distributed particles. Every fifth point of these two is drawn. The difference of the solid line is due to the finite size of the grid cells, and that of the crosses and diamonds is due to the noise of the particles.
:::

[](#fig-wakefield) shows the horizontal wakefield of a Gaussian bunch, computed with the integrated Green function of $\psi_x$. It agrees with the analytic formula of Stupakov, his Eqs. 42 and 43 [@stupakov2022], to within 0.2% of the peak. The formula agrees with a numerical integral of the Liénard-Wiechert fields to within 0.02%, and with the LW3D simulation to within 0.4%. The sum over particles at the 129 positions of the LW3D simulation agrees to within 0.6%. The rms differences of the two from the formula are similar, 0.07% for the sum and 0.09% for LW3D. These comparisons use none of the formulas derived here, and are described in [](validation.md).

:::{figure} figures/wakefield_y.svg
:label: fig-wakefield-y
:alt: Two panels over the position along the bunch. In the upper panel the vertical wakefield is a peak slightly ahead of the center of the bunch, and three results lie on top of each other. The force of a straight beam is a symmetric peak that is slightly higher, and lies behind the others. In the lower panel the integrated Green function differs from the integral of the fields by about one percent of the peak, with opposite signs on the two sides of the bunch. The sum over particles scatters by about one percent inside the bunch, and one of its points is at 15 percent.
:width: 90%

Vertical wakefield along the bunch of [](#fig-wakefield) at $x = 0$ and $y = 1.25\sigma$ (top), and its difference from a numerical integral of the Liénard-Wiechert fields in percent of the peak (bottom). The solid line is the convolution of the charge density with the integrated Green function of $\psi_y$ on the same grid, the circles are the integral, and the crosses are a direct sum of these fields over the same 624 million particles as the sum in [](#fig-wakefield). Every fifth point of the sum is drawn in the upper panel, and all 129 in the lower panel. The dashed line is the space charge force of a straight beam with the same density.
:::

[](#fig-wakefield-y) shows the vertical wakefield of the same bunch at a height of $1.25\sigma$, computed with the integrated Green function of $\psi_y$. Its peak is 4.5% of that of the horizontal wakefield. At this energy it is close to the space charge force of a straight beam, which is proportional to $1/\gamma^2$. The bend lowers the peak by 4% and shifts it toward the head of the bunch by $0.08\sigma$. The integrated Green function agrees with the integral of the Liénard-Wiechert fields to within 1.3% of the peak. The difference has opposite signs on the two sides of the bunch, as it does for the longitudinal wakefield, and is 0.9% with twice as many grid points along the bunch.

The sum over particles shows how grainy this force is. Within $2\sigma$ of the center its median difference from the integral is 0.6% of the peak. At one of the 129 positions the difference is 15%, and at the others it is at most 3.6%. The 15% is due to a single particle, which is 24 nm from the observation point in the rest frame of the bunch. The scatter of the horizontal wakefield is similar in size, but that wakefield is 22 times larger.

## Conclusion

We have derived closed forms for the potentials of the longitudinal field and the two transverse forces of a point charge moving on a circle. They follow from two elliptic integrals and are exact in the energy and in the retarded angle. For a round Gaussian bunch with γ = 500, the horizontal wakefield computed from them agrees with an analytic formula to within 0.2% of its peak, and the vertical wakefield agrees with a numerical integral of the fields to within 1.3% of its peak. The potentials replace a numerical integration that was slower and less accurate.

The potentials are for the steady state only, and for a bunch that is small compared to the bending radius. They do not describe the entrance to and exit from a bend, or the shielding by a vacuum chamber.

## Code availability

The potentials are implemented in PyCSR3D, which is open source and available at <https://github.com/ChristopherMayes/PyCSR3D>. Its test suite repeats the comparisons made here, except for those with hundreds of millions of particles. The [Mathematica script](check_potentials.wl) that verifies the potentials is part of the documentation.

## Acknowledgments

The closed forms for $\psi_x$ and $\psi_y$ and the derivation given here were found by Claude [@anthropic2026], an AI model, working with the author in Claude Code. The models were Claude Fable 5.2 and Claude Opus 5.6. The results do not rely on the model, because they are verified against the exact fields of a point charge and by computer algebra, as described in [](validation.md).

(sec-derivatives)=
## Appendix: Derivatives at fixed ξ

The derivatives in Eqs. [](#eq-psi-y-from-v) and [](#eq-psi-x-from-v) are at fixed ξ, whereas $V$ is given as a function of α. Differentiating $\xi = \alpha - \beta\kappa/2$ gives

```{math}
:label: eq-dalpha

\frac{\partial\alpha}{\partial x} = \frac{\beta\,(q - \cos 2\alpha)}{2D}, \qquad \frac{\partial\alpha}{\partial y} = \frac{\beta\, y}{2D}.
```

The derivative $\partial V/\partial x$ at fixed ξ is then the derivative at fixed α plus $(\partial V/\partial\alpha)(\partial\alpha/\partial x)$, where $\partial V/\partial\alpha = q\,(1 - \beta^2\cos 2\alpha)/\kappa$. The derivatives at fixed α are

```{math}
:label: eq-elliptic-derivatives

\frac{\partial F}{\partial m} = \frac{E}{2m(1-m)} - \frac{F}{2m} - \frac{r \sin 2\alpha}{4(1-m)\,\kappa},
\qquad
\frac{\partial E}{\partial m} = \frac{E - F}{2m},
```

```{math}
:label: eq-dm

\frac{\partial m}{\partial x} = -\frac{4}{r^2} + \frac{8qx}{r^4}, \qquad \frac{\partial m}{\partial y} = \frac{8qy}{r^4},
```

with $1 - m = d/r^2$. The terms with $F$ and $E$ in Eqs. [](#eq-psi-x) and [](#eq-psi-y) come from the derivatives at fixed α. The term with $1/\kappa$ comes from $\partial F/\partial m$, and the term with $1/\kappa D$ comes from the derivative of α.

(sec-cai-ding)=
## Appendix: Transverse forces of Cai and Ding

Cai and Ding obtain the transverse forces from the equations of motion, their Eqs. 14 and 15, with the approximation $\beta_s \approx \beta$ [@cai2020]. This gives their Eqs. 17 and 19, which with space charge are the forces $E_x - \beta q c B_y$ and $E_y + \beta q c B_x$. The curvature factor $q$ then multiplies the magnetic term only. The two-dimensional forces of Cai also have this form [@cai2017; @cai2021]. These forces, and the potentials derived from them in their Eqs. 24 and 25 and in the transverse parts of Eq. B7, are incorrect for the wakefield of a bunch. This was noted in the code of PyCSR3D in 2021 [@pycsr3d], but not in the paper that describes it [@mayes2021].

The equations of motion have the same form as Eq. A18 of Stupakov [@stupakov2022], in which $\beta_s c$ is the rate at which $s$ advances. For a particle with speed $\beta c$ this gives $\beta_s = \beta/q$ and not β. With this value the same equations give the forces $q\,(E_x - \beta c B_y)$ and $q\,(E_y + \beta c B_x)$ that are used here. In other words, the forces of Cai and Ding are those on a particle that rotates with the source, and therefore moves with speed $\beta q c$ instead of $\beta c$. In addition, the last term of the vertical space charge potential in their Eq. B7 has the wrong sign as printed.

The two sets of forces differ by $x E_x$ and $x E_y$. This is not small, because the electric and the magnetic term nearly cancel. For a round Gaussian bunch the effective horizontal force $F_x - \phi$ at the center is $-2.0\,\lambda_z/4\pi\epsilon_0\rho$ per unit charge with the forces used here, as given above. This is the value in Eq. 4 of Stupakov. With the forces of Cai and Ding it is $-3.0\,\lambda_z/4\pi\epsilon_0\rho$, which is the factor $\Lambda = 3$ that they report for a round bunch. Both values were computed for the bunch of [](#fig-wakefield), with γ = 500 and γ = 2000.
