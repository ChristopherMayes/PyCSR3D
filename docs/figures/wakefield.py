#!/usr/bin/env python3
"""
Draw the comparison of the horizontal wakefield in docs/derivation.md. Needs csr3d and the tests.

  python docs/figures/wakefield.py [--out docs/figures] [--suffix .png] [--tests tests]

It sums over 624 million particles. This takes less than a minute on a GPU, and several minutes on a CPU.

    wakefield.svg   Wx along a Gaussian bunch at x = y = 0, from the integrated Green function, the analytic formula
                    of Stupakov, the integral of the fields, and LW3D and a sum over particles at the
                    same positions and with the same number of particles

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

from csr3d.particles import particle_wake

INK, GRID, AXIS = "#1f2933", "#d9dee4", "#7b8794"
BLUE, ORANGE, AQUA, PURPLE = "#257de0", "#f47230", "#00b894", "#8b3fc7"
DASHED = dict(color=INK, lw=1.2, ls=(0, (5, 3)), zorder=3)
SOLID = dict(color=BLUE, lw=2.2, zorder=2)
CIRCLES = dict(ls="", marker="o", ms=7.5, mfc="white", mec=ORANGE, mew=1.8, zorder=4)
DIAMONDS = dict(ls="", marker="D", ms=3.6, color=AQUA, zorder=3)
CROSSES = dict(ls="", marker="x", ms=5.5, mew=1.5, color=PURPLE, zorder=5)


def particle_sum(z, sigma, gamma, batches=6, size=104_000_000):
    """Wx at x = y = 0, from the particles of a round Gaussian bunch. The number of electrons in 100 pC."""
    total = 0
    for seed in range(batches):
        rng = np.random.default_rng(seed)
        source = [
            np.float32(sigma) * rng.standard_normal(size, dtype=np.float32)
            for _ in range(3)
        ]
        total += particle_wake(source, (0, 0, z), gamma, 1.0)[1]
    return total / batches


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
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
    from test_direct import direct_force
    from test_stupakov import eq42
    from test_wake import GAMMA, SIGMA, wake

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
    top.text(
        0.0, 1.03, "tail of the bunch", transform=top.transAxes, ha="left", va="bottom"
    )
    top.text(
        1.0, 1.03, "head of the bunch", transform=top.transAxes, ha="right", va="bottom"
    )

    bottom.axhline(0, **DASHED)
    bottom.plot(z_igf, difference(z_igf, igf), **SOLID)
    bottom.plot(z_lw3d[shown], difference(z_lw3d, lw3d)[shown], **DIAMONDS)
    bottom.plot(z_direct, difference(z_direct, direct), **CIRCLES)
    bottom.plot(z_lw3d[shown], difference(z_lw3d, summed)[shown], **CROSSES)
    bottom.set_ylabel("difference\n(% of peak)")
    bottom.set_ylim(-0.3, 0.3)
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
        args.out / f"wakefield{args.suffix}",
        metadata={"Date": None} if args.suffix == ".svg" else None,
    )
    for name, z, values in (
        ("IGF", z_igf, igf),
        ("integral of the fields", z_direct, direct),
        ("sum over particles", z_lw3d, summed),
        ("LW3D", z_lw3d, lw3d),
    ):
        print(
            f"{name}: at most {abs(difference(z, values)).max():.2f}% of the peak from the formula"
        )


if __name__ == "__main__":
    main()
