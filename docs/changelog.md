---
title: Changelog
---

## v0.3.0

- `'Fx_IGF'` and `'Fy_IGF'` are in closed form instead of numerical quadrature, so they are faster and more accurate. `'Es_IGF'` is new.
- `'Fx_IGF'` has the right sign for negative `rho`.
- `'x'`, `'xhat'` and `'y'` are potentials of the full Lorentz force. Up to v0.2.0 they reproduced the formulas of Cai and Ding for comparison. To reproduce those, use v0.2.0.
- `Fx_case_B_Chris` and `Fy_case_B_Chris` are now `Fx_case_B` and `Fy_case_B`. The old names still work.
