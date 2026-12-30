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

`psi_x` and `psi_y` are exact closed-form potentials for them, with radiation and space charge together.

Cai and Ding (Eqs. 14 and 15) have the curvature factor on the magnetic field only:

| | This package | Cai and Ding |
|---|---|---|
| Horizontal | (1+χ)(Ex − βBy) | Ex − β(1+χ)By |
| Vertical | (1+χ)(Ey + βBx) | Ey + β(1+χ)Bx |

## Computing a wake

`green_mesh` makes the Green functions, and `fftconvolve3` convolves them with the bunch. There are two kinds:

| Components | Convolve with | Multiply by, for a wake in 1/m² |
|---|---|---|
| `'Es_IGF'`, `'Fx_IGF'`, `'Fy_IGF'` | the density | β²/ρ² · dx dy dz |
| `'s'`, `'x'`, `'y'`, `'xhat'`, `'phi'` | the z derivative of the density | β²/\|ρ\| · dx dy dz |

The integrated Green functions (IGF) are recommended. They need no derivative of the density, and are more accurate on a coarse mesh. The longitudinal wake needs the finest mesh. These are the largest errors in Ws at seven points in a round Gaussian bunch, with σ = 10 µm, ρ = 1 m and γ = 500, compared with exact fields. They are relative to Ws at the centre of the bunch. The mesh covers ±5σ, and `'s'` has the exact derivative of the density.

| Mesh | `'Es_IGF'` | `'s'` |
|---|---|---|
| 33 × 33 × 65 | 9% | 47% |
| 65 × 65 × 129 | 7% | 22% |
| 129 × 129 × 257 | 3% | 10% |

The error comes from the space charge field, so it is a larger fraction of the wake in a weaker bend. At ρ = 25 m, `'Es_IGF'` is off by up to about 10% of the peak on the 65 × 65 × 129 mesh, and 6% on the 129 × 129 × 257 mesh.

**Changed in v0.3.0:**

- `'Fx_IGF'` and `'Fy_IGF'` use the exact potentials instead of numerical quadrature, so they are faster and more accurate. `'Fx_IGF'` now has the right sign for negative `rho`. `'Es_IGF'` is new.
- `'x'`, `'xhat'` and `'y'` are the potentials of the full Lorentz force. Up to v0.2.0 they reproduced the formulas of Cai and Ding for comparison, and were not meant for other use. To reproduce those, use v0.2.0.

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
