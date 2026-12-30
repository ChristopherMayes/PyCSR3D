"""Checks of the wake of a round Gaussian bunch, sigma = 10 um, rho = 1 m, gamma = 500."""

import numpy as np
import pytest
from scipy.integrate import quad

from csr3d.convolution import fftconvolve3
from csr3d.core import Fx_case_B, Fy_case_B
from csr3d.dist import lambda_gauss3, lambda_gauss3_prime
from csr3d.wake import green_mesh

SIGMA = 1e-5
GAMMA = 500.
SHAPE = (65, 65, 129)


def wake(component, rho=1., shape=SHAPE):
    """Wake in 1/m^2 and the mesh vectors in units of sigma."""
    vecs = [np.linspace(-5*SIGMA, 5*SIGMA, n) for n in shape]
    deltas = [v[1] - v[0] for v in vecs]
    mesh = np.meshgrid(*vecs, indexing='ij')
    sigmas = dict(sigma_x=SIGMA, sigma_y=SIGMA, sigma_z=SIGMA)
    density = lambda_gauss3(*mesh, **sigmas)
    norm = density.sum() * np.prod(deltas)
    beta2 = 1 - 1/GAMMA**2
    if component.endswith('_IGF'):
        source, factor = density/norm, beta2/rho**2
    else:
        source, factor = lambda_gauss3_prime(*mesh, **sigmas)/norm, beta2/abs(rho)
    green = green_mesh(shape, deltas, rho=rho, gamma=GAMMA, component=component)
    return fftconvolve3(source, green)[0] * factor * np.prod(deltas), [v/SIGMA for v in vecs]


@pytest.mark.parametrize('igf, force', [('Fx_IGF', Fx_case_B), ('Fy_IGF', Fy_case_B)])
def test_igf_is_the_integral_of_the_force(igf, force):
    n, (dx, dy, dz) = (4, 4, 6), (3e-6, 3e-6, 2e-6)
    green = green_mesh(n, (dx, dy, dz), rho=1., gamma=GAMMA, component=igf)
    h = dz/2
    for i, j, k in ((1, 1, 0), (2, 1, 3), (-1, 2, -2), (0, 3, 1), (-3, -1, 4)):
        integral = quad(lambda z: force(i*dx, j*dy, z, GAMMA), (k - 0.5)*h, (k + 0.5)*h, epsrel=1e-5)[0]
        assert green[n[0]-1+i, n[1]-1+j, n[2]-1+k] == pytest.approx(integral/h, rel=2e-2, abs=1e-3*abs(green).max())


def test_igf_on_a_coarse_mesh():
    """The exact wakes at the centre, 294800 and -2567900, are from a direct sum of Lienard-Wiechert fields."""
    shape = (17, 17, 33)
    assert wake('Fx_IGF', shape=shape)[0][8, 8, 16] == pytest.approx(294800, rel=2e-2)
    assert wake('Es_IGF', shape=shape)[0][8, 8, 16] == pytest.approx(-2567900, rel=1e-2)
