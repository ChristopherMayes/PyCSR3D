#!/usr/bin/env python3
"""
Draw the figure of docs/derivation.md.

  python docs/figures/geometry.py [--suffix .png]

    geometry.svg   the source, its retarded position and the observer in the plane of the orbit

The figure is a schematic, drawn to scale for beta = 0.6, x = 0.25 and 2 alpha = 70 degrees.
The script is run by hand and the image it writes is committed.
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch

INK, ORBIT, SOURCE, OBSERVER, MUTED = (
    "#1f2933",
    "#52606d",
    "#c2410c",
    "#1d4ed8",
    "#7b8794",
)

BETA, X, TWO_ALPHA = 0.6, 0.25, np.radians(70)
Q = 1 + X
# distance from the retarded source to the observer
KAPPA = np.sqrt(X**2 + 4 * Q * np.sin(TWO_ALPHA / 2) ** 2)
TWO_XI = TWO_ALPHA - BETA * KAPPA  # xi = alpha - beta kappa/2

# Angles from the vertical, positive in the direction of motion (clockwise seen from above, y towards the reader)
T_OBS = np.radians(27)
T_RET = T_OBS - TWO_ALPHA
T_SRC = T_OBS - TWO_XI


def point(t, radius=1.0):
    return np.array([radius * np.sin(t), radius * np.cos(t)])


def angle_arc(ax, t1, t2, radius, label, color):
    """Arc about the center between two angles from the vertical, with a label at its middle"""
    ax.add_patch(
        Arc(
            (0, 0),
            2 * radius,
            2 * radius,
            theta1=90 - np.degrees(t2),
            theta2=90 - np.degrees(t1),
            color=color,
            lw=1.2,
        )
    )
    ax.text(
        *point((t1 + t2) / 2, radius + 0.07),
        label,
        color=color,
        ha="center",
        va="center",
        fontsize=13,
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
            "svg.hashsalt": "geometry",
            "mathtext.fontset": "cm",
            "font.size": 12,
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.set_aspect("equal")
    ax.axis("off")

    # The orbit, with the direction of motion
    t = np.linspace(np.radians(-68), np.radians(62), 200)
    ax.plot(*point(t), color=ORBIT, lw=1.6)
    ax.add_patch(
        FancyArrowPatch(
            point(np.radians(56)),
            point(np.radians(62)),
            arrowstyle="-|>",
            mutation_scale=16,
            color=ORBIT,
            lw=1.6,
        )
    )
    ax.text(
        *point(np.radians(-63), 0.93),
        "orbit",
        color=ORBIT,
        ha="center",
        va="center",
        rotation=63,
    )

    center, ret, src, obs = np.zeros(2), point(T_RET), point(T_SRC), point(T_OBS, Q)

    # Radii
    for end in (ret, src, obs):
        ax.plot(*np.array([center, end]).T, color=MUTED, lw=0.9)
    ax.text(
        *(point(T_RET, 0.72) + [-0.05, -0.02]),
        "$1$",
        color=MUTED,
        ha="center",
        va="center",
    )
    ax.text(
        *(point(T_OBS, 1 + X / 2) + [0.05, -0.03]),
        "$x$",
        color=OBSERVER,
        ha="center",
        va="center",
        fontsize=13,
    )
    ax.plot(*np.array([point(T_OBS), obs]).T, color=OBSERVER, lw=1.6)

    # Angles at the center
    angle_arc(ax, T_RET, T_OBS, 0.30, r"$2\alpha$", INK)
    angle_arc(ax, T_SRC, T_OBS, 0.56, r"$2\xi$", INK)

    # Path of the field, and the path of the source in the same time
    ax.plot(*np.array([ret, obs]).T, color=INK, lw=1.2, ls=(0, (5, 3)))
    ax.text(
        *(ret + 0.3 * (obs - ret) + [0.02, -0.075]),
        r"$\kappa$",
        color=INK,
        ha="center",
        va="center",
        fontsize=14,
    )
    t = np.linspace(T_RET, T_SRC, 60)
    ax.plot(*point(t), color=SOURCE, lw=3.2, alpha=0.55, solid_capstyle="butt")
    ax.text(
        *point((T_RET + T_SRC) / 2, 1.085),
        r"$\beta\kappa$",
        color=SOURCE,
        ha="center",
        va="center",
        fontsize=13,
    )

    # Axes at the observer
    for direction, name in (
        (point(T_OBS), r"$\hat{x}$"),
        (np.array([np.cos(T_OBS), -np.sin(T_OBS)]), r"$\hat{s}$"),
    ):
        ax.add_patch(
            FancyArrowPatch(
                obs,
                obs + 0.26 * direction,
                arrowstyle="-|>",
                mutation_scale=12,
                color=OBSERVER,
                lw=1.2,
            )
        )
        ax.text(
            *(obs + 0.32 * direction),
            name,
            color=OBSERVER,
            ha="center",
            va="center",
            fontsize=13,
        )

    # The three points
    ax.plot(*ret, "o", ms=8, mfc="white", mec=SOURCE, mew=1.8, zorder=5)
    ax.plot(*src, "o", ms=8, color=SOURCE, zorder=5)
    ax.plot(*obs, "o", ms=8, color=OBSERVER, zorder=5)
    ax.plot(*center, "o", ms=4, color=MUTED)
    ax.text(
        *(ret + [-0.05, 0.10]),
        "retarded\nposition",
        color=SOURCE,
        ha="right",
        va="center",
        linespacing=1.1,
    )
    ax.text(*(src + [-0.02, 0.10]), "source", color=SOURCE, ha="center", va="bottom")
    ax.text(
        *(obs + 0.13 * point(T_OBS + np.pi / 4)),
        "observer",
        color=OBSERVER,
        ha="left",
        va="center",
    )

    ax.set_xlim(-1.12, 1.38)
    ax.set_ylim(-0.08, 1.52)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(
        args.out / f"geometry{args.suffix}",
        facecolor="white",
        dpi=160,
        metadata={"Date": None} if args.suffix == ".svg" else None,
    )


if __name__ == "__main__":
    main()
