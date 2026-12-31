---
title: The field of a single particle
short_title: Field viewer
---

The wakefield of a bunch is the sum of the fields of its particles. This page shows the force and the potentials of a single one, which moves on a circle with a constant speed. Scroll or pinch to zoom, and drag to move. The map is calculated in the browser, from the [exact formulas](derivation.md), so it can be enlarged at any point and does not lose detail.

```{anywidget} viewer/viewer.mjs
{"quantity": "Fz", "plane": "zx", "gamma": 3}
```

The small circle at the origin is the particle. It moves toward positive $z$, which is the distance along the orbit, and positive $x$ is away from the center of the bend. All lengths are in units of the bending radius $\rho$, and the scales of the two axes are equal. The force is on a particle with the same speed and the same sign of the charge, per unit charge. The transverse forces include the factor $1 + x/\rho$, as in the [derivation](derivation.md). It is red where it points toward positive $x$, $y$ or $z$, and blue where it points the other way. The thin contours are at the powers of ten, or at the labels of the color bar if the colors are linear. The dashed curve is the light that was emitted straight ahead.

## Things to try

**Find the radiation.** Press *Whole orbit*, which shows the plane from above. The particle continuously emits light along its direction of motion, and this light forms a spiral, the dashed curve. The force is strongest close to it. Zoom out to see that the spiral continues, with a distance of $2\pi\rho/\beta$ between its arms. The width of the strong field decreases quickly with γ. The spiral appears only from above. In the plane $z$–$x$, where $z$ follows the orbit, the orbit is a straight line, and the arms of the spiral are nearly straight as well.

**See it in 3D.** Select *3D* to show the strength as a height as well as a color. Drag to turn the surface, and hold Shift while dragging to move. The height follows the color scale, which is logarithmic by default, and the surface is cut off at the ends of the scale.

**See where the field comes from.** Move the pointer over the map. The dotted line starts where the particle was when it emitted the field at the pointer. For a point ahead of the particle this is far behind it, because the light only slowly gains on the particle. This is why the tail of a bunch affects its head.

**Compare space charge and radiation.** Press *Close to the particle*. The map is now close to that of a charge that moves in a straight line, for which the horizontal force is the same on both sides except for its sign. Zoom out to see where the curvature of the orbit begins to matter.

**Increase γ.** Set γ to 500 and press *Radiation*. The field is now a thin sheet across the motion, because its size is about $\rho/\gamma^2$ across the motion but only $\rho/\gamma^3$ along it. To see inside of the sheet, clear *Equal scales*. The horizontal axis is then stretched by γ, and you can scroll on an axis to zoom only that axis.

**Subtract the potential.** Compare the horizontal force with the *effective* one, $F_x - \phi$, in the plane $z$–$x$. Ahead of the particle the two terms nearly cancel. At $z = 10^{-3}\rho$ and $x = 10^{-5}\rho$, for γ = 500, the effective force is more than a thousand times smaller.

**Look at the potentials.** The derivative of $\psi_x$ along $z$ is the horizontal force, as defined in Eq. [](#eq-psi-definition). The potential varies much more slowly than the force, which is why it is used for the [Green functions](igf.md).
