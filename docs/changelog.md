---
title: Changelog
---

## v0.3.0

- `'Fx_IGF'` and `'Fy_IGF'` are in closed form instead of numerical quadrature, so they are faster and more accurate. `'Es_IGF'` is new.
- `'Fx_IGF'` has the right sign for negative `rho`.
- `'x'`, `'xhat'` and `'y'` are now the potentials of the forces in `'Fx_IGF'` and `'Fy_IGF'`. In v0.2.0 they were the potentials of Cai and Ding, which are for a [different force](#sec-cai-ding).
- `Fx_case_B_Chris` and `Fy_case_B_Chris` are now `Fx_case_B` and `Fy_case_B`. The old names still work.
