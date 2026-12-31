---
title: PyCSR3D
short_title: Introduction
---

PyCSR3D is a Python package that computes the three-dimensional wakefield of coherent synchrotron radiation (CSR) for a bunch moving on a circle. The wakefield is the longitudinal field and the two transverse forces in the steady state, and includes space charge. It is computed by convolving the charge density with exact Green functions, and agrees with the integral of the Liénard-Wiechert fields to within 0.5% in the middle of a Gaussian test bunch. The wakefield can also be computed without a grid, by summing the fields of the individual particles on a GPU.

:::{figure} ../img/Wx_3d.png
:label: fig-wx
:alt: A surface over x and z. It is a ridge along x, with its peak near the center of the bunch.
:width: 80%

Horizontal CSR wakefield of a Gaussian bunch in the plane $y = 0$, computed with an integrated Green function. The rms bunch size is 10 μm in all three dimensions, the bending radius is 1 m, and γ = 500. The bunch moves in the $z$ direction, and positive $x$ is away from the center of the bend. The force is largest close to the center of the bunch, and extends well beyond it in $x$. The plot is from the [wake notebook](https://github.com/ChristopherMayes/PyCSR3D/blob/main/examples/wake.ipynb).
:::

The formalism is based on that of Cai and Ding [@cai2020], but with the transverse forces of Mayes [@mayes2021], because [theirs are incorrect](#sec-cai-ding) for the wakefield of a bunch. The package aims only to compute the steady-state wakefield. It does not track particles, and it does not calculate the transients at the ends of a bend or the shielding by a vacuum chamber.

## Installation

```bash
pip install git+https://github.com/ChristopherMayes/PyCSR3D
```

This requires Python 3.11 or later. The sum over particles can use an Apple GPU, or an NVIDIA GPU on Linux, through [MLX](https://ml-explore.github.io/mlx). To install this as well:

```bash
pip install "PyCSR3D[gpu] @ git+https://github.com/ChristopherMayes/PyCSR3D"
```

On Linux this needs glibc 2.35 or later, which `ldd --version` shows. There are [instructions for Perlmutter](#sec-perlmutter) at NERSC.

To run the notebooks as well, clone the repository and create the conda environment, which also contains Jupyter and Matplotlib:

```bash
git clone https://github.com/ChristopherMayes/PyCSR3D
cd PyCSR3D
conda env create -f environment.yml
conda activate csr3d
```

## Contents

**How-to guides**
- [](../examples/compute_wakefield.ipynb), from the charge density on a grid.
- [](../examples/particle_wake.ipynb), without a grid.
- [](../examples/steady_state.ipynb), with plots, from the particles of a simulation.

These are notebooks that can be downloaded and run.

**Reference**
- [](components.md): what each Green function is, and how to use it in a convolution.
- [](generated/api.md): the functions and classes of the package.
- [](performance.md): the measured speed of the sum over particles on different computers.
- [](changelog.md)

**Explanation**
- [](igf.md): why these are used, and how accurate they are.
- [](derivation.md): the derivation of the potentials that the Green functions are made of. This page can also be downloaded as a PDF.
- [](validation.md): comparisons with analytic formulas and with other codes.

The [notebooks](https://github.com/ChristopherMayes/PyCSR3D/tree/main/examples) in the repository plot all of the components.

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
