---
title: Performance
---

The table lists the measured speed of the [sum over particles](../examples/particle_wake.ipynb) with `particle_wake` or `particle_force`. The time of a sum is proportional to the number of particles times the number of points, so the speed is given in $10^9$ pairs of a particle and a point per second. For example, a map of 81 × 81 points with $10^8$ particles is $6.6 \times 10^{11}$ pairs, and takes 22 s at a speed of 30.

:::{include} performance_results.md
:::

The GPU sums are in single precision and those on a CPU in double precision. The three cases are:

| Case | GPU | CPU |
|---|---|---|
| Many points | $10^7$ particles, 4000 points | $10^6$ particles, 200 points |
| Momenta | the same with `particle_force`, and a different momentum for each particle | the same |
| Few points | $10^7$ particles, 40 points | $10^6$ particles, 2 points |

With few points a GPU is not used well, because most of the time is spent on copying the particles to it.

## Add a computer

In a clone of the repository run

```bash
pip install -e ".[gpu]"
python benchmarks/particles.py --save
```

This takes less than a minute on most computers, and adds a row for the GPU and one for the CPU to `docs/performance_results.md`, which is the table above. Commit this file to keep the result. Without `--save` the results are only printed.

(sec-perlmutter)=
## Perlmutter

On a login node of Perlmutter at NERSC, install the package in a virtual environment:

```bash
module load python
python -m venv $SCRATCH/pycsr3d-venv
source $SCRATCH/pycsr3d-venv/bin/activate
cd $SCRATCH
git clone https://github.com/ChristopherMayes/PyCSR3D
cd PyCSR3D
pip install --no-cache-dir -e ".[dev,gpu]"
```

Then request one GPU, with your account instead of `mXXXX`, and run the tests and the benchmark:

```bash
salloc -A mXXXX -C gpu -q shared_interactive --gpus 1 -n 1 -c 32 -t 00:30:00
module load python
source $SCRATCH/pycsr3d-venv/bin/activate
cd $SCRATCH/PyCSR3D
python -m pytest -v tests/test_particles.py
python benchmarks/particles.py
```

If the tests named `test_gpu` are skipped, the GPU was not found. The sum uses only one GPU, also if there are more.
