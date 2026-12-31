"""The offset of the wake mesh relative to the charge mesh."""

import numpy as np
import pytest
from test_direct import direct_force
from test_wake import SHAPE, SIGMA, wake

from csr3d.wake import green_mesh

COMPONENTS = ("s", "x", "xhat", "y", "phi", "Es_IGF", "Fx_IGF", "Fy_IGF")
CELL = np.array([10 * SIGMA / (n - 1) for n in SHAPE])


@pytest.mark.parametrize("rho", [1.0, -1.0])
@pytest.mark.parametrize("component", COMPONENTS)
def test_whole_cells_shift_the_green_function(component, rho):
    deltas = np.array([5e-6, 4e-6, 2.5e-6])
    args = (9, 8, 17), deltas, rho, 500.0
    G = green_mesh(*args, component=component)
    shifted = green_mesh(*args, offset=deltas * (3, -2, 5), component=component)
    np.testing.assert_array_equal(shifted[:-3, 2:, :-5], G[3:, :-2, 5:])


@pytest.fixture(scope="module")
def peaks():
    """Largest value of each force along the bunch, without an offset"""
    return {c: abs(wake(c)[0]).max() for c in ("Fx_IGF", "Fy_IGF", "Es_IGF")}


# In mesh cells. Points of the mesh are close to the singularity of the field in the first two.
@pytest.mark.parametrize(
    "cells",
    [
        (0.001, 0, 0.4999),
        (8, -8, -6.5),
        (-8.3, 3.7, 5.4),
        (0, 0, 200),
    ],
)
def test_wake_against_direct_sum(cells, peaks):
    """At the center of the wake mesh. The limits are fractions of the largest value along the bunch."""
    offset = CELL * cells
    center = tuple(n // 2 for n in SHAPE)
    exact = direct_force(*offset)
    for (component, peak), F, limit in zip(peaks.items(), exact, (0.01, 0.03, 0.05)):
        W = wake(component, offset=offset)[0]
        assert abs(W[center] - F) < limit * peak


def test_offset_does_not_change_direction_with_rho():
    """The bend in the opposite direction is a mirror image, so the mirrored offset gives the mirrored force."""
    center = tuple(n // 2 for n in SHAPE)
    x, y, z = CELL * (8.3, 3.7, 5.4)
    W = wake("Fx_IGF", offset=(x, y, z))[0]
    mirrored = wake("Fx_IGF", rho=-1.0, offset=(-x, y, z))[0]
    assert mirrored[center] == pytest.approx(-W[center], rel=1e-12)
