# PyCSR3D
<a href="https://zenodo.org/doi/10.5281/zenodo.5165403"><img src="https://zenodo.org/badge/349848025.svg" alt="DOI"></a>

3D Coherent Synchrotron Radiation computation based on the formalism developed in:

"Three-dimensional effects of coherent synchrotron radiation by electrons in a bunch compressor"

Yunhai Cai and Yuantao Ding
Phys. Rev. Accel. Beams 23, 014402 – Published 9 January 2020
https://journals.aps.org/prab/abstract/10.1103/PhysRevAccelBeams.23.014402

The transverse forces and potentials in that paper (Eqs. 17, 19, 24 and 25, and the transverse parts of Eq. B7) are incorrect for the wakefield of a bunch, and are not used here. See the [derivation](https://christophermayes.github.io/PyCSR3D/derivation#sec-cai-ding).

The transverse wakes use the Lorentz force with the curvature factor, as in:

"Computational approaches to Coherent Synchrotron Radiation in two and three dimensions"

C.E. Mayes
https://www.osti.gov/servlets/purl/1869907

The integrated Green functions are exact, and require no numerical integration.

The forces can also be summed directly over the particles, without a grid. The particles can have any momentum, and can be a `ParticleGroup` of [openPMD-beamphysics](https://github.com/ChristopherMayes/openPMD-beamphysics). This runs on Apple and NVIDIA GPUs.

## Documentation

**https://christophermayes.github.io/PyCSR3D/**

- [How to compute a wakefield](https://christophermayes.github.io/PyCSR3D/compute-wakefield)
- [How to compute the wakefield of particles](https://christophermayes.github.io/PyCSR3D/particle-wake)
- [Derivation of the potentials](https://christophermayes.github.io/PyCSR3D/derivation)

The source of the documentation is in [docs](docs). It is built using [mystmd](https://mystmd.org), by running `myst start` in that directory.

Also see:
www.github.com/weiyuanlou/PyCSR2D

![Ws Gaussian](./img/Ws_3d.png)

![Wx Gaussian](./img/Wx_3d.png)

![Wy Gaussian](./img/Wy_3d.png)

## Installation

```bash
pip install git+https://github.com/ChristopherMayes/PyCSR3D
```

To use a GPU for the sum over particles, install the optional dependencies as well:

```bash
pip install "PyCSR3D[gpu] @ git+https://github.com/ChristopherMayes/PyCSR3D"
```

On Linux this needs glibc 2.35 or later, which `ldd --version` shows.

To develop the package or run the notebooks, clone this repository and use the conda environment:

```bash
conda env create -f environment.yml
conda activate csr3d
```

## Tests

```bash
python -m pytest tests
```

The tests compare the kernels with exact Liénard-Wiechert fields. They compare the wake of a Gaussian bunch with the integral of those fields, with the LW3D code, and with the analytic force of Stupakov, [PRAB 25, 014401](https://doi.org/10.1103/PhysRevAccelBeams.25.014401).

## Citing PyCSR3D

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
