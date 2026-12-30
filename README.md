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

Use the components `'Fx_IGF'` and `'Fy_IGF'` of `green_mesh` for the transverse wakes, and convolve them with the density.

The components `'x'`, `'xhat'` and `'y'` are potentials of the same forces, in closed form. Convolve them with the z derivative of the density, as for `'s'`. Up to v0.2.0 these three names gave the potentials of Cai and Ding (Eqs. 24, 25 and B7), which are for the force in the right column. The derivation is in [docs/derivation.md](docs/derivation.md).


Also see:
www.github.com/weiyuanlou/PyCSR2D

![Ws Gaussian](./img/Ws_3d.png)

![Wx Gaussian](./img/Wx_IGF_3d.png)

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
