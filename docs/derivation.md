# Derivation of the potentials

`psi_s`, `psi_x` and `psi_y` in `csr3d/core.py` follow from the Liénard-Wiechert potentials of a charge moving on a circle. [`tests/test_derivation.py`](../tests/test_derivation.py) repeats the steps below with computer algebra, and checks that the result is identical to the closed forms in the code.

## Notation

Lengths are in units of the bending radius ρ, and the charge e is left out. The coordinates $`x, y, \xi`$ are the scaled $`\chi, \zeta, \xi`$ of Cai and Ding, [PRAB 23, 014402](https://doi.org/10.1103/PhysRevAccelBeams.23.014402).

The source moves on the unit circle with speed β. The observer is at radius $`q = 1 + x`$ and height $`y`$, and is ahead of the present position of the source by the angle $`2\xi`$. The angle between the observer and the retarded position of the source is $`2\alpha`$. Then

```math
\kappa^2 = x^2 + y^2 + 4 q \sin^2\alpha = a - 2 q \cos 2\alpha, \qquad a = 1 + q^2 + y^2,
```

```math
D = \kappa - \beta q \sin 2\alpha, \qquad \xi = \alpha - \frac{\beta\kappa}{2}, \qquad d\xi = \frac{D}{\kappa}\, d\alpha \quad \text{at fixed } x, y.
```

Here κ is the distance to the retarded source.

## 1. Potentials of the source

The Liénard-Wiechert potentials are $`\phi = 1/D`$ and $`\mathbf{A} = \boldsymbol{\beta}_\text{ret}\,\phi`$. Along the x and s directions at the observer,

```math
\phi = \frac{1}{D}, \qquad A_x = \frac{\beta \sin 2\alpha}{D}, \qquad A_s = \frac{\beta \cos 2\alpha}{D}, \qquad A_y = 0.
```

## 2. Steady state

The field pattern rotates rigidly with the source. So $`\phi`$, $`A_x`$ and $`A_s`$ depend on the angle θ of the observer and on time only through $`\theta - \beta t = 2\xi`$:

```math
\frac{\partial}{\partial t} = -\beta \frac{\partial}{\partial\theta}, \qquad \frac{\partial}{\partial\theta} = \frac{1}{2}\frac{\partial}{\partial\xi}.
```

## 3. Forces in terms of the potentials

The test particle has the velocity β along s. With $`\mathbf{E} = -\nabla\phi - \partial_t\mathbf{A}`$ and $`\mathbf{B} = \nabla\times\mathbf{A}`$ in cylindrical coordinates,

```math
E_x - \beta B_y = -\frac{\partial\phi}{\partial x} + \frac{\beta}{q}\frac{\partial (q A_s)}{\partial x} + \beta\left(1 - \frac{1}{q}\right)\frac{\partial A_x}{\partial\theta},
\qquad
E_y + \beta B_x = -\frac{\partial}{\partial y}\left(\phi - \beta A_s\right).
```

Multiplying by the curvature factor $`q`$ and using step 2 gives

```math
F_x \equiv q\,(E_x - \beta B_y) = -\frac{\partial}{\partial x}\Big[q\,(\phi - \beta A_s)\Big] + \phi + \frac{\beta x}{2}\frac{\partial A_x}{\partial\xi},
```

```math
F_y \equiv q\,(E_y + \beta B_x) = -\frac{\partial}{\partial y}\Big[q\,(\phi - \beta A_s)\Big],
\qquad
E_s = -\frac{1}{2q}\frac{\partial}{\partial\xi}\Big(\phi - \beta q A_s\Big).
```

The derivatives with respect to x and y are at fixed ξ.

## 4. Integration over ξ

The potentials are defined by $`F = \tfrac{\beta^2}{2}\,\partial\psi/\partial\xi`$. The derivatives with respect to x and y commute with the integration over ξ, so only two integrals are needed. With $`d\xi = (D/\kappa)\,d\alpha`$ the factor D cancels:

```math
U \equiv \int \phi\, d\xi = \int \frac{d\alpha}{\kappa} = \frac{F(\alpha|m)}{r},
```

```math
V \equiv \int q\,(\phi - \beta A_s)\, d\xi = \int \frac{q\,(1 - \beta^2\cos 2\alpha)}{\kappa}\, d\alpha
= \left(q - \frac{\beta^2 a}{2}\right)\frac{F(\alpha|m)}{r} + \frac{\beta^2}{2}\, r\, E(\alpha|m).
```

Here F and E are the incomplete elliptic integrals of the first and second kind, $`r^2 = x^2 + y^2`$ and $`m = -4q/r^2`$. This uses $`\kappa = r\sqrt{1 - m\sin^2\alpha}`$ and $`\cos 2\alpha = (a - \kappa^2)/2q`$.

The potentials are then

```math
\psi_s = -\frac{1 - \beta^2 q \cos 2\alpha}{\beta^2 q D},
\qquad
\psi_y = -\frac{2}{\beta^2}\frac{\partial V}{\partial y},
\qquad
\psi_x = \frac{2}{\beta^2}\left(U - \frac{\partial V}{\partial x}\right) + \frac{x \sin 2\alpha}{D}.
```

Also $`\psi_\phi = 2U/\beta^2`$, so $`\hat\psi_x = \psi_x - \psi_\phi = -\tfrac{2}{\beta^2}\,\partial V/\partial x + x\sin 2\alpha/D`$.

## 5. The derivatives

At fixed ξ, α depends on x and y. Differentiating $`\xi = \alpha - \beta\kappa/2`$ gives

```math
\frac{\partial\alpha}{\partial x} = \frac{\beta\,(q - \cos 2\alpha)}{2D}, \qquad \frac{\partial\alpha}{\partial y} = \frac{\beta\, y}{2D}.
```

So $`\partial V/\partial x`$ at fixed ξ is $`\partial V/\partial x`$ at fixed α plus $`(\partial V/\partial\alpha)(\partial\alpha/\partial x)`$, with $`\partial V/\partial\alpha = q\,(1 - \beta^2\cos 2\alpha)/\kappa`$. The derivatives at fixed α need

```math
\frac{\partial F}{\partial m} = \frac{E}{2m(1-m)} - \frac{F}{2m} - \frac{r \sin 2\alpha}{4(1-m)\,\kappa},
\qquad
\frac{\partial E}{\partial m} = \frac{E - F}{2m},
```

```math
\frac{\partial m}{\partial x} = -\frac{4}{r^2} + \frac{8qx}{r^4}, \qquad \frac{\partial m}{\partial y} = \frac{8qy}{r^4}.
```

Substituting these gives the closed forms in the code. They have terms with F and E, and algebraic terms with the denominator $`\kappa^2 - \beta^2 q^2 \sin^2 2\alpha = D\,(\kappa + \beta q \sin 2\alpha)`$. For example, the coefficient of F in $`\psi_x`$ is $`(1 + \beta^2 q)/(\beta^2 r)`$.

`psi_y` in the code is identical to the result. `psi_x` in the code is the result plus the constant 1/β. A constant in ξ has no effect on the force, on the wake or on the integrated Green function.

## Remarks

**Radiation and space charge.** The potentials φ and **A** give the total field. The derivation never splits it into the velocity and acceleration fields, so the closed forms hold for the two together.

**Integrated Green function.** The integral of a force over a mesh cell in ξ is the difference of ψ between the two ends, times β²/2. This is what `IGF_z` in `csr3d/wake.py` uses.

**The potentials of Cai and Ding.** Their transverse forces, $`E_x - \beta q B_y`$ and $`E_y + \beta q B_x`$, are the forces on a test particle with the velocity βq. That is a particle that rotates with the source, with the same angular velocity. For such a particle the force is exactly a gradient, $`-\nabla(\phi - \beta q A_s)`$, and the same steps with

```math
W \equiv \int (\phi - \beta q A_s)\, d\xi = V - x\,U, \qquad \Psi_x = -\frac{2}{\beta^2}\frac{\partial W}{\partial x}, \qquad \Psi_y = -\frac{2}{\beta^2}\frac{\partial W}{\partial y}
```

reproduce their potentials: Eq. 24 and 25 together with the space charge terms of Eq. B7. The match is exact for Ψx, up to the constant 1/βq. For Ψy it is exact only if the last term of Ψy in Eq. B7 has the opposite sign.

Particles with the same energy have the same speed, not the same angular velocity. The force for that case is the one in step 3.

**Hamiltonian form.** Stupakov, [PRAB 25, 014401](https://doi.org/10.1103/PhysRevAccelBeams.25.014401), writes the equations of motion with s as the independent variable. The self-field enters his Hamiltonian (Eq. A8) as $`(1 + \kappa x)(\phi - \beta_0 A_s)`$, which is the integrand of V in step 4. His equation for x (Eq. A18) has the factor $`1 + \kappa x`$ on the whole transverse force, as in step 3.
