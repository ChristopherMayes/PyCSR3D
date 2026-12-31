#!/usr/bin/env python3
"""
Draw the comparisons of the transverse wakefields in docs/derivation.md. Needs csr3d and the tests.

  python docs/figures/wakefield.py [wakefield] [wakefield_y] [--out docs/figures] [--suffix .png] [--tests tests]

Each figure sums over 624 million particles. This takes less than a minute on a GPU, and several minutes on a CPU.

    wakefield.svg     Wx along a Gaussian bunch at x = y = 0, from the integrated Green function, the analytic
                      formula of Stupakov, the integral of the fields, and LW3D and a sum over particles at the
                      same positions and with the same number of particles
    wakefield_y.svg   Wy along the same bunch at x = 0 and y = 1.25 sigma, from the integrated Green function, the
                      integral of the fields and a sum over particles, with the force of a straight beam

The reference calculations are those of the tests, so that the figure and the tests cannot differ.
The script is run by hand and the image it writes is committed.
"""

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

from csr3d.particles import particle_wake

INK, GRID, AXIS = "#1f2933", "#d9dee4", "#7b8794"
BLUE, ORANGE, AQUA, PURPLE = "#257de0", "#f47230", "#00b894", "#8b3fc7"
DASHED = dict(color=INK, lw=1.2, ls=(0, (5, 3)), zorder=3)
SOLID = dict(color=BLUE, lw=2.2, zorder=2)
CIRCLES = dict(ls="", marker="o", ms=7.5, mfc="white", mec=ORANGE, mew=1.8, zorder=4)
DIAMONDS = dict(ls="", marker="D", ms=3.6, color=AQUA, zorder=3)
CROSSES = dict(ls="", marker="x", ms=5.5, mew=1.5, color=PURPLE, zorder=5)


# 624 million particles, which is the number of electrons in 100 pC
BATCHES, SIZE = 6, 104_000_000


def particles(sigma, seed):
    """One batch of the particles of a round Gaussian bunch. Both figures use the same batches."""
    rng = np.random.default_rng(seed)
    return [
        np.float32(sigma) * rng.standard_normal(SIZE, dtype=np.float32)
        for _ in range(3)
    ]


def particle_sum(z, sigma, gamma, y=0.0, component=1):
    """Wx or Wy at x = 0, for component 1 or 2"""
    total = 0
    for seed in range(BATCHES):
        total += particle_wake(particles(sigma, seed), (0, y, z), gamma, 1.0)[component]
    return total / BATCHES


def nearest_particle(z, sigma, gamma, y):
    """
    Distance from the point (0, y, z) to the nearest particle, and Wy of this particle alone.

    The distance is in the rest frame of the bunch, where z is longer by gamma. This is the one that sets the force.
    """
    found = []
    for seed in range(BATCHES):
        px, py, pz = particles(sigma, seed)
        near = np.hypot(px, py - np.float32(y)) < 0.1 * sigma
        px, py, pz = (v[near].astype(float) for v in (px, py, pz))
        distance = np.sqrt(px**2 + (py - y) ** 2 + (gamma * (pz - z)) ** 2)
        i = np.argmin(distance)
        found.append((distance[i], (px[i], py[i], pz[i])))
    distance, position = min(found)
    wake = particle_wake(position, (0, y, z), gamma, 1.0)[2]
    return distance, float(np.squeeze(wake)) / (BATCHES * SIZE)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "names", nargs="*", default=["wakefield", "wakefield_y"], help="figures to draw"
    )
    parser.add_argument(
        "--out", default=pathlib.Path(__file__).parent, type=pathlib.Path
    )
    parser.add_argument("--suffix", default=".svg")
    parser.add_argument(
        "--tests",
        default=pathlib.Path(__file__).parents[2] / "tests",
        type=pathlib.Path,
    )
    args = parser.parse_args()
    sys.path.insert(0, str(args.tests))
    plt.rcParams.update(
        {
            "svg.fonttype": "path",
            "svg.hashsalt": "wakefield",
            "mathtext.fontset": "cm",
            "font.size": 11,
            "axes.edgecolor": AXIS,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )

    for name in args.names:
        {"wakefield": horizontal, "wakefield_y": vertical}[name](args)


def finish(fig, top, bottom, args, name):
    """What the two figures have in common"""
    top.text(
        0.0, 1.03, "tail of the bunch", transform=top.transAxes, ha="left", va="bottom"
    )
    top.text(
        1.0, 1.03, "head of the bunch", transform=top.transAxes, ha="right", va="bottom"
    )
    bottom.set_xlabel(r"$z/\sigma$")
    bottom.set_xlim(-5, 5)
    for ax in (top, bottom):
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.align_ylabels((top, bottom))
    fig.tight_layout()
    fig.savefig(
        args.out / f"{name}{args.suffix}",
        metadata={"Date": None} if args.suffix == ".svg" else None,
    )


def horizontal(args):
    from test_direct import direct_force
    from test_stupakov import eq42
    from test_wake import GAMMA, SIGMA, wake

    # Everything is in units of Q/(4 pi epsilon_0 rho sigma), against z/sigma
    W, (_, _, z_igf) = wake("Fx_IGF")
    igf = W[32, 32, :] * SIGMA
    z_formula = np.linspace(-5, 5, 201)
    formula = np.array([eq42(0.0, z * SIGMA) for z in z_formula]) * SIGMA
    z_direct = np.linspace(-3.75, 3.75, 13)
    direct = np.array([direct_force(0.0, 0.0, z * SIGMA)[0] for z in z_direct]) * SIGMA
    z_lw3d, lw3d = np.loadtxt(args.tests / "lw3d_wx.txt", unpack=True)
    summed = particle_sum(z_lw3d, SIGMA, GAMMA) * SIGMA
    z_lw3d, lw3d = z_lw3d / SIGMA, lw3d * SIGMA
    shown = slice(1, None, 5)  # every fifth point is drawn

    def difference(z, values):
        """From the formula, in percent of its peak"""
        return (values - np.interp(z, z_formula, formula)) / formula.max() * 100

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(7.2, 5.6), sharex=True, height_ratios=[2.2, 1]
    )
    top.plot(z_formula, formula, label="formula of Stupakov", **DASHED)
    top.plot(z_igf, igf, label="integrated Green function", **SOLID)
    top.plot(z_direct, direct, label="integral of the fields", **CIRCLES)
    top.plot(z_lw3d[shown], summed[shown], label="sum over particles", **CROSSES)
    top.plot(z_lw3d[shown], lw3d[shown], label="LW3D", **DIAMONDS)
    top.set_ylabel(r"$W_x$  $(Q/4\pi\epsilon_0\rho\sigma)$")
    top.set_ylim(-0.05, 3.3)
    top.legend(
        frameon=False,
        loc="upper right",
        fontsize=10,
        handlelength=2.4,
        borderaxespad=0.2,
    )

    bottom.axhline(0, **DASHED)
    bottom.plot(z_igf, difference(z_igf, igf), **SOLID)
    bottom.plot(z_lw3d[shown], difference(z_lw3d, lw3d)[shown], **DIAMONDS)
    bottom.plot(z_direct, difference(z_direct, direct), **CIRCLES)
    bottom.plot(z_lw3d[shown], difference(z_lw3d, summed)[shown], **CROSSES)
    bottom.set_ylabel("difference\n(% of peak)")
    bottom.set_ylim(-0.3, 0.3)
    finish(fig, top, bottom, args, "wakefield")
    for name, z, values in (
        ("IGF", z_igf, igf),
        ("integral of the fields", z_direct, direct),
        ("sum over particles", z_lw3d, summed),
        ("LW3D", z_lw3d, lw3d),
    ):
        print(
            f"{name}: at most {abs(difference(z, values)).max():.2f}% of the peak from the formula"
        )


def vertical(args):
    from test_direct import direct_force
    from test_stupakov import line_density
    from test_wake import GAMMA, SIGMA, wake

    # The observer is at the mesh points with index 40 in y, which is y = 1.25 sigma
    W, (_, y_igf, z_igf) = wake("Fy_IGF")
    y = y_igf[40] * SIGMA
    igf = W[32, 40, :] * SIGMA
    z_direct = np.linspace(-5, 5, 41)
    direct = np.array([direct_force(0.0, y, z * SIGMA)[1] for z in z_direct]) * SIGMA
    reference = CubicSpline(z_direct, direct)
    z_sum = np.loadtxt(args.tests / "lw3d_wx.txt", unpack=True)[0]
    summed = particle_sum(z_sum, SIGMA, GAMMA, y=y, component=2) * SIGMA
    z_sum = z_sum / SIGMA
    z_straight = np.linspace(-5, 5, 201)
    straight = (
        line_density(z_straight * SIGMA)
        * 2
        * (1 - np.exp(-(y**2) / (2 * SIGMA**2)))
        / (y * GAMMA**2)
        * SIGMA
    )
    shown, circles = slice(1, None, 5), slice(5, 36, 3)

    def difference(z, values):
        """From the integral of the fields, in percent of its peak"""
        return (values - reference(z)) / direct.max() * 100

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(7.2, 5.6), sharex=True, height_ratios=[2.2, 1]
    )
    top.plot(z_straight, straight, label="straight beam", **DASHED)
    top.plot(z_igf, igf, label="integrated Green function", **SOLID)
    top.plot(
        z_direct[circles], direct[circles], label="integral of the fields", **CIRCLES
    )
    top.plot(z_sum[shown], summed[shown], label="sum over particles", **CROSSES)
    top.set_ylabel(r"$W_y$  $(Q/4\pi\epsilon_0\rho\sigma)$")
    top.set_ylim(-0.003, 0.155)
    top.legend(
        frameon=False,
        loc="upper right",
        fontsize=10,
        handlelength=2.4,
        borderaxespad=0.2,
    )

    # Every point of the sum is drawn here. One that is outside of the panel is drawn at its edge with its value.
    limit = 4.0
    scatter = difference(z_sum, summed)
    inside = abs(scatter) < limit
    bottom.axhline(0, color=ORANGE, lw=1.2, zorder=1)
    bottom.plot(z_igf, difference(z_igf, igf), **SOLID)
    bottom.plot(z_sum[inside], scatter[inside], **{**CROSSES, "ms": 3.5, "mew": 1.1})
    for z, d in zip(z_sum[~inside], scatter[~inside]):
        edge = np.sign(d) * limit
        bottom.plot(
            z, 0.84 * edge, ls="", marker="^" if d > 0 else "v", ms=5, color=PURPLE
        )
        bottom.text(z + 0.12, 0.84 * edge, f"{d:.0f}%", va="center", fontsize=9)
    bottom.set_ylabel("difference\n(% of peak)")
    bottom.set_ylim(-limit, limit)
    finish(fig, top, bottom, args, "wakefield_y")
    for name, z, values in (
        ("IGF", z_igf, igf),
        ("sum over particles", z_sum, summed),
        ("straight beam", z_straight, straight),
    ):
        d = np.sort(abs(difference(z, values)))
        print(
            f"Wy, {name}: at most {d[-1]:.2f}% of the peak from the integral of the fields, "
            f"then {d[-2]:.2f}%"
        )
    print(
        f"Wy, sum over particles: median {np.median(abs(scatter[abs(z_sum) < 2])):.2f}% within 2 sigma of the center"
    )
    worst = z_sum[np.argmax(abs(scatter))]
    distance, alone = nearest_particle(worst * SIGMA, SIGMA, GAMMA, y)
    print(
        f"Wy, sum over particles: the largest difference is at z = {worst:.2f} sigma. The nearest particle is at "
        f"{distance * 1e9:.0f} nm in the rest frame, and its force is {alone * SIGMA / direct.max() * 100:.1f}% of the peak"
    )
    fine = np.linspace(-1, 1, 2001)
    print(
        f"Wy: y = {y / SIGMA:.2f} sigma, peak {reference(fine).max():.4f} at z = "
        f"{fine[np.argmax(reference(fine))]:.3f} sigma, straight beam {straight.max():.4f}"
    )


if __name__ == "__main__":
    main()
