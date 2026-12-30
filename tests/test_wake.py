"""Checks of the wake of a round Gaussian bunch, sigma = 10 um, rho = 1 m, gamma = 500."""
from pathlib import Path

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


@pytest.fixture(scope='module')
def Wx():
    return wake('x')


def test_Wx_against_direct_integration(Wx):
    """Direct integration of the exact Lienard-Wiechert fields at x = 0, +1.25 sigma and -1.25 sigma."""
    W, _ = Wx
    assert W[32, 32, 64] == pytest.approx(0.2948e6, rel=3e-3)
    assert W[40, 32, 64] == pytest.approx(0.2826e6, rel=3e-3)
    assert W[24, 32, 64] == pytest.approx(0.2550e6, rel=3e-3)


def test_Wx_against_LW3D(Wx):
    """Wx along z at x = y = 0 from LW3D, a separate particle code."""
    z, lw3d = np.loadtxt(Path(__file__).parent / 'lw3d_wx.txt', unpack=True)
    W, (_, _, zvec) = Wx
    np.testing.assert_allclose(np.interp(z/SIGMA, zvec, W[32, 32, :]), lw3d, rtol=0, atol=0.01*lw3d.max())


def test_net_horizontal_force():
    """At the centre, xhat times rho/lambda is close to -2. The formulas of PRAB 23, 014402 give -3."""
    W, _ = wake('xhat')
    peak_line_density = 1/(np.sqrt(2*np.pi)*SIGMA)
    assert W[32, 32, 64]/peak_line_density == pytest.approx(-2, abs=0.1)


def test_Wy():
    """Vertical force at y = +1.25 sigma. The integrated Green function of the same force gave 13217 on this mesh."""
    W, _ = wake('y')
    assert W[32, 40, 64] == pytest.approx(13250, rel=1e-2)
    np.testing.assert_allclose(W, -W[:, ::-1, :], atol=1e-6*abs(W).max())


@pytest.mark.parametrize('component, sign', [('s', 1), ('x', -1), ('xhat', -1), ('phi', -1), ('y', 1),
                                             ('Es_IGF', 1), ('Fx_IGF', -1), ('Fy_IGF', 1)])
def test_negative_rho_mirrors_the_wake(component, sign):
    shape = (17, 17, 33)
    W, _ = wake(component, rho=1., shape=shape)
    Wm, _ = wake(component, rho=-1., shape=shape)
    np.testing.assert_allclose(Wm, sign*W[::-1, :, :], atol=1e-9*abs(W).max())


@pytest.mark.parametrize('igf, force', [('Fx_IGF', Fx_case_B), ('Fy_IGF', Fy_case_B)])
def test_igf_is_the_integral_of_the_force(igf, force):
    n, (dx, dy, dz) = (4, 4, 6), (3e-6, 3e-6, 2e-6)
    green = green_mesh(n, (dx, dy, dz), rho=1., gamma=GAMMA, component=igf)
    h = dz/2
    for i, j, k in ((1, 1, 0), (2, 1, 3), (-1, 2, -2), (0, 3, 1), (-3, -1, 4)):
        integral = quad(lambda z: force(i*dx, j*dy, z, GAMMA), (k - 0.5)*h, (k + 0.5)*h, epsrel=1e-5)[0]
        assert green[n[0]-1+i, n[1]-1+j, n[2]-1+k] == pytest.approx(integral/h, rel=2e-2, abs=1e-3*abs(green).max())


def test_igf_on_a_coarse_mesh():
    """Exact wakes at the centre from a direct sum of Lienard-Wiechert fields, see test_direct.py"""
    shape = (17, 17, 33)
    assert wake('Fx_IGF', shape=shape)[0][8, 8, 16] == pytest.approx(294800, rel=2e-2)
    assert wake('Es_IGF', shape=shape)[0][8, 8, 16] == pytest.approx(-2567900, rel=1e-2)
