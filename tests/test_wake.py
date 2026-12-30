"""Checks of the wake of a round Gaussian bunch, sigma = 10 um, rho = 1 m, gamma = 500."""
from pathlib import Path

import numpy as np
import pytest

from csr3d.convolution import fftconvolve3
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
    norm = lambda_gauss3(*mesh, **sigmas).sum() * np.prod(deltas)
    density_prime = lambda_gauss3_prime(*mesh, **sigmas)/norm
    green = green_mesh(shape, deltas, rho=rho, gamma=GAMMA, component=component)
    beta2 = 1 - 1/GAMMA**2
    return fftconvolve3(density_prime, green)[0] * beta2/abs(rho) * np.prod(deltas), [v/SIGMA for v in vecs]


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


@pytest.mark.parametrize('component, sign', [('s', 1), ('x', -1), ('xhat', -1), ('phi', -1), ('y', 1)])
def test_negative_rho_mirrors_the_wake(component, sign):
    shape = (17, 17, 33)
    W, _ = wake(component, rho=1., shape=shape)
    Wm, _ = wake(component, rho=-1., shape=shape)
    np.testing.assert_allclose(Wm, sign*W[::-1, :, :], atol=1e-9*abs(W).max())


@pytest.mark.parametrize('component', ['Fx_IGF', 'Fy_IGF'])
def test_removed_components(component):
    with pytest.raises(ValueError, match='was removed'):
        green_mesh((4, 4, 4), (1e-6, 1e-6, 1e-6), rho=1., gamma=GAMMA, component=component)
