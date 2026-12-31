"""
Measure the speed of the sum over particles, on the GPU if there is one and on the CPU.

    python benchmarks/particles.py          print the results
    python benchmarks/particles.py --save   and add them to docs/performance_results.md, which is the table in the docs

This takes less than a minute on most computers. Nothing else should be running at the same time.
"""

import argparse
import datetime
import platform
import subprocess
import time
from pathlib import Path

import numba
import numpy as np

import csr3d
from csr3d.csr1d import c_light, mec2
from csr3d.particles import gpu_name, particle_force, particle_wake

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "performance_results.md"

SIGMA, GAMMA, RHO = 1e-5, 500.0, 1.0
CASES = {"Many points": (1, False), "Momenta": (1, True), "Few points": (100, False)}


def output(*command):
    return subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def cpu_model():
    if platform.system() == "Darwin":
        return output("sysctl", "-n", "machdep.cpu.brand_string")
    if platform.system() == "Linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":")[1].strip()
    return platform.processor() or platform.machine()


def hardware(backend):
    if backend == "cpu":
        return f"{cpu_model()}, {numba.get_num_threads()} threads"
    import mlx.core as mx

    return f"{mx.device_info()['device_name']} ({gpu_name()})"


def system():
    if platform.system() == "Darwin":
        return f"macOS {platform.mac_ver()[0]}"
    wsl = " (WSL)" if "microsoft" in platform.release().lower() else ""
    return platform.system() + wsl


def commit():
    """Of the package, with a + if it has changes that are not committed"""
    changed = output("git", "status", "--porcelain", "--", "csr3d")
    return output("git", "rev-parse", "--short=7", "HEAD") + ("+" if changed else "")


def speed(backend, fewer, momenta):
    """10^9 pairs of a particle and a point per second, for a complete call. The best of three."""
    n, npoint = (10_000_000, 4000) if backend == "gpu" else (1_000_000, 200)
    npoint //= fewer
    rng = np.random.default_rng(0)
    dtype = np.float32 if backend == "gpu" else np.float64
    source = [SIGMA * v for v in rng.standard_normal((3, n), dtype=dtype)]
    points = 0, 0, np.linspace(-4 * SIGMA, 4 * SIGMA, npoint)
    p0 = float(mec2 * np.sqrt(GAMMA**2 - 1))
    if momenta:
        p = 1e-3 * rng.standard_normal((3, n), dtype=dtype)
        p[2] += 1
        source += [p0 * v for v in p]

    def run(source):
        start = time.perf_counter()
        if momenta:
            test, b_field = (*points, 0, 0, p0), -p0 / c_light / RHO
            particle_force(source, test, b_field, weights=1e-9 / n, backend=backend)
        else:
            particle_wake(source, points, GAMMA, RHO, backend=backend)
        return time.perf_counter() - start

    run([v[:10_000] for v in source])  # compiles
    return n * npoint / min(run(source) for _ in range(3)) / 1e9


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--save", action="store_true", help=f"add to {RESULTS.name}")
    args = parser.parse_args()
    if args.save and ROOT not in Path(csr3d.__file__).resolve().parents:
        # The commit would be the wrong one
        parser.error(f"csr3d is not from this repository. Use: pip install -e {ROOT}")

    rows = []
    for backend in ("gpu", "cpu") if gpu_name() else ("cpu",):
        row = {"Hardware": hardware(backend)}
        for name, case in CASES.items():
            row[name] = f"{speed(backend, *case):.2g}"
        row |= {"System": system(), "Commit": commit()}
        row["Date"] = datetime.date.today().isoformat()
        rows.append(row)
        print("\n".join(f"{k:12s} {v}" for k, v in row.items()), end="\n\n")

    if args.save:
        with RESULTS.open("a") as file:
            for row in rows:
                file.write("| " + " | ".join(row.values()) + " |\n")
        print(f"Added to {RESULTS.relative_to(ROOT)}. Commit this file to keep it.")


if __name__ == "__main__":
    main()
