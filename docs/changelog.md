---
title: Changelog
---

## v0.3.0

- `'Fx_IGF'` and `'Fy_IGF'` are in closed form instead of numerical quadrature, so they are faster and more accurate. `'Es_IGF'` is new.
- `'Fx_IGF'` has the right sign for negative `rho`.
- `'x'`, `'xhat'` and `'y'` are now the potentials of the forces in `'Fx_IGF'` and `'Fy_IGF'`. In v0.2.0 they were the potentials of Cai and Ding, which are for a [different force](#sec-cai-ding) and are incorrect for the wakefield of a bunch. Results that used these three components should be recomputed. For a round Gaussian bunch with an rms size of 10 μm, ρ = 1 m and γ = 500, `'x'` at the center was 0.255 × 10⁶ /m² and is now 0.295 × 10⁶ /m². The IGF components of v0.2.0 used the correct force.
- `Fx_case_B_Chris` and `Fy_case_B_Chris` are now `Fx_case_B` and `Fy_case_B`. The old names still work. In v0.2.0 the name `Fx_case_B` was Eq. 17 of Cai and Ding, which is a different force without space charge, so code that called it gets different values.
- `IGF_z` takes a potential and the cell size in $z$ only, as `IGF_z(potential, x, y, z, dz, gamma, *args)`. In v0.2.0 it was `IGF_z(func, x, y, z, dx, dy, dz, gamma)`.
- The argument `offset` of `green_mesh` now works. In v0.2.0 it had no effect.
- `particle_wake`, `particle_force` and `particle_fields` are new. They sum the Liénard-Wiechert fields of the individual particles, on an Apple or NVIDIA GPU or on the CPU. In the last two the particles can have any momentum, and can be a `ParticleGroup` of openPMD-beamphysics.
- `SteadyStateCSR3D` is new. It calculates, plots and applies the forces of a `ParticleGroup` in a bend, on a mesh or as a sum over the particles.
- The package requires Python 3.11 or later, and only NumPy, SciPy and Numba. Matplotlib, h5py and mpmath are no longer installed with it.
- `csr3d.__version__` is new.
