#!/usr/bin/env python3
"""
Draw the figure of the curvature factor in docs/derivation.md.

  python docs/figures/curvature.py [--out docs/figures] [--suffix .png]

    curvature.svg   a particle on the reference orbit and one at a larger radius, with the same speed

The figure is a schematic, drawn to scale for x = 0.3. The script is run by hand and the image it writes is committed.
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, ORBIT, SOURCE, OBSERVER, MUTED = (
    "#1f2933",
    "#52606d",
    "#c2410c",
    "#1d4ed8",
    "#7b8794",
)

Q = 1.3  # radius of the outer particle, 1 + x
# start, and the angle that the source moves through
START, TURN = (
    np.radians(-42),
    np.radians(75),
)


def point(t, radius=1.0):
    """Position at the angle t from the vertical, clockwise"""
    return np.array([radius * np.sin(t), radius * np.cos(t)])


def path(ax, t2, radius, color, **kwargs):
    ax.plot(
        *point(np.linspace(START, t2, 100), radius),
        color=color,
        lw=2.4,
        solid_capstyle="butt",
        **kwargs,
    )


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
            "svg.hashsalt": "curvature",
            "mathtext.fontset": "cm",
            "font.size": 12,
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.84))
    ax.set_aspect("equal")
    ax.axis("off")

    end = START + TURN
    same_speed = START + TURN / Q
    t = np.linspace(np.radians(-56), np.radians(52), 200)
    for radius in (1, Q):
        ax.plot(*point(t, radius), color=MUTED, lw=0.8)

    # The radius that turns with the source
    for angle in (START, end):
        ax.plot(
            *np.array([[0, 0], point(angle, Q)]).T, color=MUTED, lw=0.9, ls=(0, (4, 3))
        )
    ax.plot(0, 0, "o", ms=4, color=MUTED)

    path(ax, end, 1, SOURCE)
    path(ax, same_speed, Q, OBSERVER)

    # Start, hollow. End, filled.
    ax.plot(*point(START), "o", ms=9, mfc="white", mec=SOURCE, mew=1.8, zorder=5)
    ax.plot(*point(START, Q), "o", ms=9, mfc="white", mec=OBSERVER, mew=1.8, zorder=5)
    ax.plot(*point(end), "o", ms=9, color=SOURCE, zorder=5)
    ax.plot(*point(same_speed, Q), "o", ms=9, color=OBSERVER, zorder=5)

    middle = (START + end) / 2
    ax.text(
        *point(middle, 0.89), "reference orbit", color=INK, ha="center", va="center"
    )
    ax.text(
        *point(middle, Q + 0.10),
        "orbit at larger radius",
        color=INK,
        ha="center",
        va="center",
    )
    ax.text(
        *(point(end, Q) + [0.07, 0.03]),
        "same position $s$",
        color=INK,
        ha="left",
        va="center",
    )
    ax.text(
        *(point(START, (1 + Q) / 2) + [-0.07, -0.05]),
        "$x$",
        color=INK,
        ha="center",
        va="center",
        fontsize=13,
    )

    ax.set_xlim(-1.40, 1.60)
    ax.set_ylim(-0.08, 1.52)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(
        args.out / f"curvature{args.suffix}",
        facecolor="white",
        dpi=160,
        metadata={"Date": None} if args.suffix == ".svg" else None,
    )


if __name__ == "__main__":
    main()
