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

The components `'x'`, `'xhat'` and `'y'` are potentials of the same forces, in closed form. Convolve them with the z derivative of the density, as for `'s'`. Up to v0.2.0 these three names gave the potentials of Cai and Ding (Eqs. 24, 25 and B7), which are for the force in the right column.


## Computing a wake

`green_mesh` makes the Green functions, and `fftconvolve3` convolves them with the bunch. There are two kinds:

| Components | Convolve with | Multiply by, for a wake in 1/m² |
|---|---|---|
| `'Es_IGF'`, `'Fx_IGF'`, `'Fy_IGF'` | the density | β²/ρ² · dx dy dz |
| `'s'`, `'x'`, `'y'`, `'xhat'`, `'phi'` | the z derivative of the density | β²/\|ρ\| · dx dy dz |

### Integrated Green functions in closed form

The integrated Green functions (IGF) are recommended. They are exact integrals of the force over a mesh cell in z: the difference of the potential between the two ends of the cell. They need no numerical quadrature and no derivative of the density.

These are errors against a direct sum of exact Liénard-Wiechert fields, for a round Gaussian bunch with σ = 10 µm, ρ = 1 m and γ = 500 on a mesh that covers ±5σ.

Horizontal wake at the centre of the bunch, against the quadrature that `'Fx_IGF'` used up to v0.2.0:

| Mesh | Closed form | Quadrature |
|---|---|---|
| 17 × 17 × 33 | 1.1% | 7.5% |
| 33 × 33 × 65 | 0.3% | 2.2% |
| 65 × 65 × 129 | 0.1% | 0.8% |

The closed form is also about five times faster to compute.

Longitudinal wake, largest error at seven points in the bunch, relative to the wake at the centre. `'s'` has the exact derivative of the density here:

| Mesh | `'Es_IGF'` | `'s'` |
|---|---|---|
| 33 × 33 × 65 | 9% | 47% |
| 65 × 65 × 129 | 7% | 22% |
| 129 × 129 × 257 | 3% | 10% |

The longitudinal wake needs the finest mesh. Its error comes from the space charge field, so it is a larger fraction of the wake in a weaker bend. At ρ = 25 m, `'Es_IGF'` is off by up to about 10% of the peak on the 65 × 65 × 129 mesh, and 6% on the 129 × 129 × 257 mesh.

## Tests

```bash
python -m pytest tests
```

The tests compare the kernels with exact Liénard-Wiechert fields. They compare the wake of a Gaussian bunch with a direct sum of those fields, with the LW3D code, and with the analytic force of Stupakov, [PRAB 25, 014401](https://doi.org/10.1103/PhysRevAccelBeams.25.014401).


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
