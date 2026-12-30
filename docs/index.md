---
title: PyCSR3D
short_title: Introduction
---

PyCSR3D is a Python package that computes the three-dimensional wakefield of coherent synchrotron radiation (CSR) for a bunch moving on a circle. The wakefield is the longitudinal field and the two transverse forces in the steady state, and includes space charge. It is computed by convolving the charge density with exact Green functions, and agrees with a direct sum of the Liénard-Wiechert fields to within 0.5% in the middle of a Gaussian test bunch.

:::{figure} ../img/Wx_3d.png
:label: fig-wx
:alt: A surface over x and z. It is a ridge along x, with its peak near the center of the bunch.
:width: 80%

Horizontal CSR wakefield of a Gaussian bunch in the plane $y = 0$, computed with an integrated Green function. The rms bunch size is 10 μm in all three dimensions, the bending radius is 1 m, and γ = 500. The bunch moves in the $z$ direction, and positive $x$ is away from the center of the bend. The force is largest close to the center of the bunch, and extends well beyond it in $x$. The plot is from the [wake notebook](../examples/wake.ipynb).
:::

The formalism is that of Cai and Ding [@cai2020], and the transverse forces are those of Mayes [@mayes2021]. The package aims only to compute the steady-state wakefield on a grid. It does not track particles, and it does not calculate the transients at the ends of a bend or the shielding by a vacuum chamber.

## Installation

```bash
git clone https://github.com/ChristopherMayes/PyCSR3D
cd PyCSR3D
pip install .
```

The file `environment.yml` describes a conda environment that also contains Jupyter and Matplotlib, which the notebooks need.

## Contents

- [](wakes.md) shows how to compute the wakefield of a given charge density, and how accurate it is.
- [](forces.md) explains the curvature factor, and how the forces differ from those of Cai and Ding.
- [](derivation.md) derives the potentials that the Green functions are made of.
- [](validation.md) compares the results with analytic formulas and with other codes.

## Citing PyCSR3D

If you use PyCSR3D for your research, please consider adding the following citation to your publications.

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
