# PyCSR3D
<a href="https://zenodo.org/doi/10.5281/zenodo.5165403"><img src="https://zenodo.org/badge/349848025.svg" alt="DOI"></a>

3D Coherent Synchrotron Radiation computation based on the formalism developed in:

"Three-dimensional effects of coherent synchrotron radiation by electrons in a bunch compressor" 

Yunhai Cai and Yuantao Ding
Phys. Rev. Accel. Beams 23, 014402 – Published 9 January 2020
https://journals.aps.org/prab/abstract/10.1103/PhysRevAccelBeams.23.014402


## Transverse forces

The transverse wakes use the full Lorentz force, with the curvature factor on both fields, as in:

"Computational approaches to Coherent Synchrotron Radiation in two and three dimensions"

C.E. Mayes
https://www.osti.gov/servlets/purl/1869907

Cai and Ding (Eqs. 14 and 15) have the curvature factor on the magnetic field only:

| | This package | Cai and Ding |
|---|---|---|
| Horizontal | (1+χ)(Ex − βBy) | Ex − β(1+χ)By |
| Vertical | (1+χ)(Ey + βBx) | Ey + β(1+χ)Bx |

Up to v0.2.0, the transverse wakes came from the integrated Green function components `'Fx_IGF'` and `'Fy_IGF'`. The components `'x'`, `'xhat'` and `'y'` reproduced the formulas of Cai and Ding for comparison, and were not meant for other use.

**Changed in v0.3.0:** `psi_x` and `psi_y` are now exact closed-form potentials for the full Lorentz force, so `'x'` and `'y'` replace `'Fx_IGF'` and `'Fy_IGF'`. Convolve them with the z derivative of the density. To reproduce the formulas of Cai and Ding, use v0.2.0.

## Tests

```bash
python -m pytest tests
```

The tests compare the kernels with exact Liénard-Wiechert fields, and the wake of a Gaussian bunch with a direct sum of those fields and with the LW3D code.


Also see:
www.github.com/weiyuanlou/PyCSR2D

![Ws Gaussian](./img/Ws_3d.png)

![Wx Gaussian](./img/Wx_3d.png)

![Wy Gaussian](./img/Wy_3d.png)

# Conda environment

```bash
conda env create -f environment.yml
conda activate csr3d
```

# Citing PyCSR3D

If you use `PyCSR3D` for your research, please consider adding the following citation to your publications.

```bibtex
@software{christopher_mayes_2021_5496096,
  author       = {Christopher Mayes},
  title        = {ChristopherMayes/PyCSR3D: PyCSR3D Version 0.2.0},
  month        = sep,
  year         = 2021,
  publisher    = {Zenodo},
  version      = {v0.2.0},
  doi          = {10.5281/zenodo.5496096},
  url          = {https://doi.org/10.5281/zenodo.5496096}
}
```
