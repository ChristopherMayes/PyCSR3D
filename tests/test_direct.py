"""
The transverse bunch wake against a direct sum of exact Lienard-Wiechert fields.

This uses none of the formulas in csr3d. Each source moves at speed beta on its own circle, with radius rho + x' and
height y'. The observer is at radius rho + x and height y, at the centre of the bunch in z.
"""
import numpy as np
import pytest

from test_wake import GAMMA, SIGMA, wake

RHO = 1.


def cross(a, b):
    return np.array([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]])


def direct_force(x, y, nr=60, nphi=48, nt=500):
    """Lorentz force (Ex - beta*By, Ey + beta*Bx) in 1/m^2 from a round Gaussian bunch."""
    beta = np.sqrt(1 - 1/GAMMA**2)

    # Transverse source position, in polar coordinates about the observer
    a, w = np.polynomial.legendre.leggauss(nr)
    rmax = 9*SIGMA
    r, wr = ((a + 1)*rmax/2)[:, None, None], (w*rmax/2)[:, None, None]
    phi = ((np.arange(nphi) + 0.5)*2*np.pi/nphi)[None, :, None]

    # Retarded angle theta = r sinh(t), which resolves both theta ~ r and the long tail
    a, w = np.polynomial.legendre.leggauss(nt)
    lo, hi = -np.arcsinh(6*SIGMA/r), np.arcsinh(0.16/r)
    t = lo + (hi - lo)*(a + 1)/2
    theta = r*np.sinh(t)
    dtheta = r*np.cosh(t)*(hi - lo)/2*w

    xs, ys = x - r*np.cos(phi), y - r*np.sin(phi)
    Rs = RHO + xs
    S, C, zero = np.sin(theta), np.cos(theta), 0*theta

    # Axes: radial, vertical, along s, all at the observer
    R = np.array([(x - xs) + 2*Rs*np.sin(theta/2)**2, y - ys + zero, Rs*S])
    dist = np.sqrt((R**2).sum(axis=0))
    n = R/dist
    v = beta*np.array([S, zero, C])
    acc = beta**2/Rs*np.array([-C, zero, S])
    D = 1 - (n*v).sum(axis=0)
    E = (n - v)/(GAMMA**2*D**3*dist**2) + cross(n, cross(n - v, acc))/(D**3*dist)
    F = E + cross(np.array([zero, zero, beta + zero]), cross(n, E))

    # Present position of the source along s, and the density there
    zs = RHO*(-theta + beta*dist/Rs)
    dzs = np.abs(RHO*(-1 + beta*(RHO + x)*S/dist))
    density = np.exp(-(xs**2 + ys**2 + zs**2)/(2*SIGMA**2))/((2*np.pi)**1.5*SIGMA**3)
    weight = density*dzs*dtheta*r*wr*2*np.pi/nphi
    return (F[0]*weight).sum(), (F[1]*weight).sum()


@pytest.fixture(scope='module')
def wakes():
    return wake('x', rho=RHO)[0], wake('y', rho=RHO)[0]


# Mesh index of the observer in x and y. 32 is the centre, 40 is +1.25 sigma and 24 is -1.25 sigma.
@pytest.mark.parametrize('ix, iy', [(32, 32), (40, 32), (24, 32), (32, 40), (40, 40), (24, 40)])
def test_transverse_wakes(wakes, ix, iy):
    x, y = (ix - 32)*10*SIGMA/64, (iy - 32)*10*SIGMA/64
    Fx, Fy = direct_force(x, y)
    assert wakes[0][ix, iy, 64] == pytest.approx(Fx, rel=3e-3)
    assert wakes[1][ix, iy, 64] == pytest.approx(Fy, rel=5e-3, abs=1)
