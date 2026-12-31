---
title: Exact potentials for the 3D steady-state CSR wakefield
short_title: Exact potentials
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
---

Coherent synchrotron radiation (CSR) is an important and often detrimental effect in particle accelerators. In the steady state, when a bunch has been in a bend for long enough, the force between two particles does not depend on time. For a bunch that is small compared to the bending radius it depends only on their relative position, and the wakefield can be computed by a convolution.

In 2017 Cai developed a two-dimensional steady-state model without approximations in the retarded angle or the energy [@cai2017], and in 2020 Cai and Ding extended it to three dimensions [@cai2020]. The formulas for the forces are difficult to use numerically because of a strong singularity at the origin. Their solution is to find potential functions and to integrate by parts, so that the density is differentiated instead.

In 2021 Mayes used the Lorentz force with the curvature factor to compute the transverse wakefields [@mayes2021]. At that time a potential was not available for this force, so it was integrated numerically over the grid cells near the origin. This is slow, and limits the accuracy on a coarse grid.

Here we derive the potentials for the longitudinal field and for these transverse forces. They are closed forms in terms of incomplete elliptic integrals. They include radiation and space charge, and make no approximation in the energy or in the retarded angle. The derivation starts from the Liénard-Wiechert potentials and requires only two integrals, both of which are elliptic.

## Geometry

:::{figure} figures/geometry.svg
:label: fig-geometry
:alt: The orbit seen from above. The source is on the orbit, and its retarded position is behind it by the arc beta kappa. The observer is ahead of the source, at the distance x outside the orbit. The angle at the center between the retarded position and the observer is 2 alpha, and between the source and the observer it is 2 xi. A dashed line of length kappa joins the retarded position to the observer.
:width: 90%

Geometry of a source particle and an observation particle, seen from above for $y = 0$. The solid red dot is the source at the current time, and the open circle is its retarded position. The dashed line is the path of the field that arrives at the observation particle now, during which the source has moved along the arc $\beta\kappa$. All lengths are in units of the bending radius. The figure is drawn to scale for $\beta = 0.6$, because at a realistic energy the source nearly catches up with its own field.
:::

[](#fig-geometry) shows the geometry. All lengths are in units of the bending radius ρ, and the charge is left out of the formulas. The coordinates $x$, $y$ and $\xi = (z - z')/2\rho$ are the $\chi$, $\zeta$ and $\xi$ of Cai and Ding.

The source particle moves on the unit circle with speed β. The observation particle is at radius $q \equiv 1 + x$ and height $y$, and is ahead of the source by the angle $2\xi$. The field that it sees was emitted when the source was at its retarded position, which is behind the observation particle by the angle $2\alpha$. The distance between these two points is

```{math}
:enumerated: false

\kappa^2 = x^2 + y^2 + 4 q \sin^2\alpha = a - 2 q \cos 2\alpha, \qquad a = 1 + q^2 + y^2.
```

While the field travels this distance, the source moves along the arc $\beta\kappa$. Therefore

```{math}
:enumerated: false

\xi = \alpha - \frac{\beta\kappa}{2}, \qquad D = \kappa - \beta q \sin 2\alpha, \qquad d\xi = \frac{D}{\kappa}\, d\alpha \quad \text{at fixed } x, y,
```

in which $D$ is the factor that appears in the denominator of the Liénard-Wiechert potentials.

## The potentials

We define the potentials $\psi_s$, $\psi_x$ and $\psi_y$ by

```{math}
:enumerated: false

\begin{aligned}
E_s &= \frac{\beta^2}{2}\frac{\partial\psi_s}{\partial\xi}, \\[4pt]
(1+x)(E_x - \beta B_y) &= \frac{\beta^2}{2}\frac{\partial\psi_x}{\partial\xi}, \\[4pt]
(1+x)(E_y + \beta B_x) &= \frac{\beta^2}{2}\frac{\partial\psi_y}{\partial\xi}.
\end{aligned}
```

It is useful to define

```{math}
:enumerated: false

\begin{aligned}
r^2 &= x^2 + y^2, \qquad m = -\frac{4q}{r^2}, \qquad d = r^2 + 4q, \\
u_\pm &= q^2 - 1 \pm y^2, \qquad g = 2q - \beta^2 a,
\end{aligned}
```

and to write $F \equiv F(\alpha|m)$ and $E \equiv E(\alpha|m)$ for the incomplete elliptic integrals of the first and second kind.

### Longitudinal potential

$$
\psi_s = -\frac{1 - \beta^2 q \cos 2\alpha}{\beta^2 q D}
$$ (eq-psi-s)

This is the potential of Cai and Ding for the longitudinal field, and it contains no integral.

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

These are exact for any energy. A constant can be added to each potential, with no effect on the force or on the wakefield.

:::{figure} figures/potentials.svg
:label: fig-potentials
:alt: Three panels with psi_s, psi_x and psi_y against xi on a scale that is logarithmic on both sides of zero. All three change fastest close to the source. Ahead of the source psi_s rises slowly from about minus 400 to 0.
:width: 90%

Potentials of the longitudinal field (top), the horizontal force (middle) and the vertical force (bottom) along the bunch, for $x = y = 10^{-5}$ and $\gamma = 500$. For a bending radius of 1 m this is an offset of 10 μm in each plane. The horizontal scale is logarithmic on both sides of the source. The rapid change near $|\xi| \approx r/2\gamma$ is mostly due to space charge, and the long tail of $\psi_s$ ahead of the source is due to radiation.
:::

[](#fig-potentials) shows the potentials for a point close to the orbit. Interestingly, the horizontal force at a small distance behind the source is about three times the force at the same distance ahead of it. This is because the first term of Eq. [](#eq-psi-x) grows as the logarithm of the retarded angle α, and α is proportional to ξ behind the source but only to $\xi^{1/3}$ ahead of it.

## Derivation

### Fields of the source

The Liénard-Wiechert potentials of the source are $\phi = 1/D$ and $\mathbf{A} = \boldsymbol{\beta}_\text{ret}\,\phi$, where $\boldsymbol{\beta}_\text{ret}$ is its velocity at the retarded position. The components along the axes of the observation particle are

```{math}
:enumerated: false

\phi = \frac{1}{D}, \qquad A_x = \frac{\beta \sin 2\alpha}{D}, \qquad A_s = \frac{\beta \cos 2\alpha}{D}, \qquad A_y = 0.
```

In the steady state these are functions of the angle θ of the observation particle and of the time only through $\theta - \beta t = 2\xi$. The derivatives are therefore related by

```{math}
:enumerated: false

\frac{\partial}{\partial t} = -\beta \frac{\partial}{\partial\theta}, \qquad \frac{\partial}{\partial\theta} = \frac{1}{2}\frac{\partial}{\partial\xi}.
```

This is the step that makes the rest possible, because every derivative with respect to time or angle becomes a derivative along the bunch.

### Forces

The observation particle moves with velocity β along $s$. Using $\mathbf{E} = -\nabla\phi - \partial_t\mathbf{A}$ and $\mathbf{B} = \nabla\times\mathbf{A}$ in cylindrical coordinates, the transverse forces are

```{math}
:enumerated: false

\begin{aligned}
E_x - \beta B_y &= -\frac{\partial\phi}{\partial x} + \frac{\beta}{q}\frac{\partial (q A_s)}{\partial x} + \beta\left(1 - \frac{1}{q}\right)\frac{\partial A_x}{\partial\theta}, \\[4pt]
E_y + \beta B_x &= -\frac{\partial}{\partial y}\left(\phi - \beta A_s\right).
\end{aligned}
```

Multiplying by the curvature factor $q$ gives

```{math}
:enumerated: false

F_x \equiv q\,(E_x - \beta B_y) = -\frac{\partial}{\partial x}\Big[q\,(\phi - \beta A_s)\Big] + \phi + \frac{\beta x}{2}\frac{\partial A_x}{\partial\xi},
```

```{math}
:enumerated: false

F_y \equiv q\,(E_y + \beta B_x) = -\frac{\partial}{\partial y}\Big[q\,(\phi - \beta A_s)\Big],
\qquad
E_s = -\frac{1}{2q}\frac{\partial}{\partial\xi}\Big(\phi - \beta q A_s\Big).
```

where the derivatives with respect to $x$ and $y$ are taken at fixed ξ. The longitudinal field and the vertical force are each a derivative of a single function. The horizontal force has two additional terms. The first is the potential $\phi$ itself, and the second vanishes on the orbit.

### Integration along the bunch

The potentials are the integrals of these forces over ξ, multiplied by $2/\beta^2$. The derivatives with respect to $x$ and $y$ can be taken outside of the integrals, so there are only two integrals to do. Both simplify because the factor $D$ in $d\xi = (D/\kappa)\,d\alpha$ cancels the denominator of the potentials:

```{math}
:enumerated: false

U \equiv \int \phi\, d\xi = \int \frac{d\alpha}{\kappa} = \frac{F(\alpha|m)}{r},
```

```{math}
:enumerated: false

\begin{aligned}
V \equiv \int q\,(\phi - \beta A_s)\, d\xi &= \int \frac{q\,(1 - \beta^2\cos 2\alpha)}{\kappa}\, d\alpha \\[4pt]
&= \left(q - \frac{\beta^2 a}{2}\right)\frac{F(\alpha|m)}{r} + \frac{\beta^2}{2}\, r\, E(\alpha|m).
\end{aligned}
```

The last step uses $\kappa = r\sqrt{1 - m\sin^2\alpha}$ and $\cos 2\alpha = (a - \kappa^2)/2q$.

The longitudinal potential does not need an integral:

$$
\psi_s = -\frac{\phi - \beta q A_s}{\beta^2 q}
$$ (eq-psi-s-from-phi)

The vertical potential is a derivative of $V$:

$$
\psi_y = -\frac{2}{\beta^2}\frac{\partial V}{\partial y}
$$ (eq-psi-y-from-v)

The horizontal potential contains the two additional terms:

$$
\psi_x = \frac{2}{\beta^2}\left(U - \frac{\partial V}{\partial x}\right) + \frac{x \sin 2\alpha}{D}
$$ (eq-psi-x-from-v)

Equation [](#eq-psi-s-from-phi) is Eq. [](#eq-psi-s). Carrying out the derivatives in Eqs. [](#eq-psi-y-from-v) and [](#eq-psi-x-from-v), as described in the [appendix](#sec-derivatives), gives Eqs. [](#eq-psi-y) and [](#eq-psi-x).

Note that the fields are never separated into a velocity and an acceleration part. The closed forms are therefore for radiation and space charge together.

The term $\phi$ in the horizontal force has the potential $\psi_\phi = 2U/\beta^2$. When the total energy is a dynamical variable this term is left out of the force, and the potential is $\hat\psi_x = \psi_x - \psi_\phi$.

The integral $V$ has a simple meaning. In the Hamiltonian for the motion in a bend, Eq. A8 of Stupakov [@stupakov2022], the self-field enters as $q\,(\phi - \beta A_s)$. This is the integrand of $V$.

## Use as a Green function

In a discrete convolution the force is integrated over each grid cell. The integral over a cell along the bunch is exactly the difference of the potential between its two ends, so the integrated Green function requires no numerical integration. This is described in [](#sec-igf).

:::{figure} figures/wakefield.svg
:label: fig-wakefield
:alt: Two panels over the position along the bunch. In the upper panel the wakefield is a peak near the center of the bunch that falls off more slowly toward the tail, and the four results lie on top of each other. In the lower panel their differences are all smaller than 0.2 percent of the peak.
:width: 90%

Horizontal wakefield along a Gaussian bunch at $x = y = 0$ (top), and its difference from the analytic formula of Stupakov in percent of the peak (bottom). The bunch is spherically symmetric with an rms size of $\sigma$ = 10 μm, the bending radius is 1 m, and γ = 500. The solid line is the convolution of the charge density with the integrated Green function of $\psi_x$, on a grid of 65 × 65 × 129 points that covers $\pm 5\sigma$ in each dimension. The dashed line is Eq. 42 of Stupakov, the circles are a direct sum of the Liénard-Wiechert fields, and the diamonds are every fifth point from the particle code LW3D. The difference of the solid line is due to the finite size of the grid cells.
:::

[](#fig-wakefield) shows the horizontal wakefield of a Gaussian bunch computed in this way. It agrees with the analytic formula of Stupakov [@stupakov2022] to within 0.2% of the peak. The formula agrees with a direct sum of the Liénard-Wiechert fields to within 0.02%, and with the particle code LW3D to within 0.4%. These comparisons use none of the formulas derived here, and are described in [](validation.md).

## Summary

We have derived closed forms for the potentials of the longitudinal field and the two transverse forces of a point charge moving on a circle. They follow from two elliptic integrals and are exact in the energy and in the retarded angle. They have been verified using computer algebra and against the exact fields of a point charge, as described in [](validation.md).

The potentials are for the steady state only. They do not describe the entrance to and exit from a bend, or the shielding by a vacuum chamber.

## Acknowledgments

The closed forms for $\psi_x$ and $\psi_y$ and the derivation given here were found by Claude [@anthropic2026], an AI model, working with the author in Claude Code. The models were Claude Fable 5.2 and Claude Opus 5.6. The results do not rely on the model, because they are verified against the exact fields of a point charge and by computer algebra, as described in [](validation.md).

(sec-derivatives)=
## Appendix: Derivatives at fixed ξ

The derivatives in Eqs. [](#eq-psi-y-from-v) and [](#eq-psi-x-from-v) are at fixed ξ, whereas $V$ is given as a function of α. Differentiating $\xi = \alpha - \beta\kappa/2$ gives

```{math}
:enumerated: false

\frac{\partial\alpha}{\partial x} = \frac{\beta\,(q - \cos 2\alpha)}{2D}, \qquad \frac{\partial\alpha}{\partial y} = \frac{\beta\, y}{2D}.
```

The derivative $\partial V/\partial x$ at fixed ξ is then the derivative at fixed α plus $(\partial V/\partial\alpha)(\partial\alpha/\partial x)$, where $\partial V/\partial\alpha = q\,(1 - \beta^2\cos 2\alpha)/\kappa$. The derivatives at fixed α are

```{math}
:enumerated: false

\frac{\partial F}{\partial m} = \frac{E}{2m(1-m)} - \frac{F}{2m} - \frac{r \sin 2\alpha}{4(1-m)\,\kappa},
\qquad
\frac{\partial E}{\partial m} = \frac{E - F}{2m},
```

```{math}
:enumerated: false

\frac{\partial m}{\partial x} = -\frac{4}{r^2} + \frac{8qx}{r^4}, \qquad \frac{\partial m}{\partial y} = \frac{8qy}{r^4}.
```

with $1 - m = d/r^2$. The terms with $F$ and $E$ in Eqs. [](#eq-psi-x) and [](#eq-psi-y) come from the derivatives at fixed α. The term with $1/\kappa$ comes from $\partial F/\partial m$, and the term with $1/\kappa D$ comes from the derivative of α.

(sec-cai-ding)=
## Appendix: Relation to the potentials of Cai and Ding

The longitudinal potential is the same as that of Cai and Ding [@cai2020]. Their transverse potentials, Eqs. 24 and 25, are for the forces $E_x - \beta q B_y$ and $E_y + \beta q B_x$, in which the curvature factor multiplies the magnetic term only. These forces are incorrect for the wakefield of a bunch, because they apply to an observation particle that has the same angular velocity as the source, and the particles in a bunch have the same speed instead. The transverse potentials of Cai and Ding should therefore not be used to compute a wakefield. The correct forces are described in [](forces.md).

The same derivation gives the potentials of these forces by using

```{math}
:enumerated: false

\begin{aligned}
W &\equiv \int (\phi - \beta q A_s)\, d\xi = V - x\,U, \\[4pt]
\Psi_x &= -\frac{2}{\beta^2}\frac{\partial W}{\partial x}, \\[4pt]
\Psi_y &= -\frac{2}{\beta^2}\frac{\partial W}{\partial y}
\end{aligned}
```

in place of Eqs. [](#eq-psi-y-from-v) and [](#eq-psi-x-from-v).
