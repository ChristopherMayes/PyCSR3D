#!/usr/bin/env python3
"""
Draw the plot of the potentials of docs/derivation.md. Needs csr3d.

  python docs/figures/potentials.py [--out docs/figures] [--suffix .png]

    potentials.svg   psi_s, psi_x and psi_y along the bunch, for x = y = 1e-5 and gamma = 500

The script is run by hand and the image it writes is committed.
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from csr3d.core import psi_s, psi_x, psi_y

INK, LINE, GRID = "#1f2933", "#1d4ed8", "#d9dee4"
X = Y = 1e-5
GAMMA = 500.0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out", default=pathlib.Path(__file__).parent, type=pathlib.Path
    )
    parser.add_argument("--suffix", default=".svg")
    args = parser.parse_args()
    plt.rcParams.update(
        {
            "svg.fonttype": "path",
            "svg.hashsalt": "potentials",
            "mathtext.fontset": "cm",
            "font.size": 11,
            "axes.edgecolor": "#7b8794",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )

    positive = np.logspace(-10, -2, 600)
    xi = np.concatenate(
        [-positive[::-1], np.linspace(-1e-10, 1e-10, 9)[1:-1], positive]
    )

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True)
    for ax, psi, name in zip(
        axes, (psi_s, psi_x, psi_y), (r"$\psi_s$", r"$\psi_x$", r"$\psi_y$")
    ):
        ax.axhline(0, color="#7b8794", lw=0.8)
        # psi_x in the code is Eq. 18 plus 1/beta
        constant = 1 / np.sqrt(1 - 1 / GAMMA**2) if psi is psi_x else 0.0
        ax.plot(xi, psi(X, Y, xi, GAMMA) - constant, color=LINE, lw=2)
        ax.set_ylabel(name, rotation=0, fontsize=16, labelpad=16, va="center")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].text(
        0.0,
        1.03,
        "behind the source",
        transform=axes[0].transAxes,
        ha="left",
        va="bottom",
    )
    axes[0].text(
        1.0,
        1.03,
        "ahead of the source",
        transform=axes[0].transAxes,
        ha="right",
        va="bottom",
    )
    axes[-1].set_xscale("asinh", linear_width=3e-9)
    axes[-1].set_xlim(-1e-2, 1e-2)
    axes[-1].set_xticks(
        [-1e-2, -1e-4, -1e-6, -1e-8, 0, 1e-8, 1e-6, 1e-4, 1e-2],
        [
            "$-10^{-2}$",
            "$-10^{-4}$",
            "$-10^{-6}$",
            "$-10^{-8}$",
            "0",
            "$10^{-8}$",
            "$10^{-6}$",
            "$10^{-4}$",
            "$10^{-2}$",
        ],
    )
    axes[-1].minorticks_off()
    axes[-1].set_xlabel(r"$\xi$")
    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(
        args.out / f"potentials{args.suffix}",
        facecolor="white",
        dpi=130,
        metadata={"Date": None} if args.suffix == ".svg" else None,
    )


if __name__ == "__main__":
    main()
