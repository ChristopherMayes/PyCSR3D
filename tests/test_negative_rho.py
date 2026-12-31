"""A bend to the other side (negative rho) mirrors the Green function in x. The horizontal components change sign."""

import numpy as np
import pytest

from csr3d.wake import green_mesh


@pytest.mark.parametrize(
    "component, sign",
    [
        ("s", 1),
        ("x", -1),
        ("xhat", -1),
        ("y", 1),
        ("phi", -1),
        ("Es_IGF", 1),
        ("Fx_IGF", -1),
        ("Fy_IGF", 1),
    ],
)
def test_negative_rho_mirrors_the_green_function(component, sign):
    kwargs = dict(
        density_shape=(9, 9, 17),
        deltas=(5e-6, 5e-6, 2.5e-6),
        gamma=500.0,
        component=component,
    )
    G = green_mesh(rho=1.0, **kwargs)
    Gm = green_mesh(rho=-1.0, **kwargs)
    # The mesh has x = 0 at index 8, and one more point on the positive side, which has no mirror image
    np.testing.assert_allclose(Gm[:-1], sign * G[-2::-1], atol=1e-12 * abs(G).max())
