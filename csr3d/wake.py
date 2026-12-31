import numpy as np

from csr3d.core import psi_phi0, psi_s, psi_x0, psi_xhat0, psi_y0


def offset_weights(shift):
    """
    Splits an offset into whole cells, for cubic interpolation.

    Returns the first whole-cell offset, and the weights of this one and the following ones.
    """
    nearest = round(shift)
    if abs(shift - nearest) < 1e-6:
        return nearest, [1.0]
    first = int(np.floor(shift)) - 1
    t = shift - first
    weights = [
        -(t - 1) * (t - 2) * (t - 3) / 6,
        t * (t - 2) * (t - 3) / 2,
        -t * (t - 1) * (t - 3) / 2,
        t * (t - 1) * (t - 2) / 6,
    ]
    return first, weights


def green_mesh(
    density_shape, deltas, rho=None, gamma=None, offset=(0, 0, 0), component="s"
):
    """
    Computes Green funcion meshes for a particular component
    These meshes are in real space (not scaled space).

    Parameters
    ----------
    density_shape : tuple(int, int, int)
        Shape of the charge mesh

    deltas : tuple(float, float, float)
        mesh spacing corresonding to dx, dy, dz

    rho : float
        bending radius. Negative for a bend in the opposite direction.

    gamma : float
        relativistic gamma

    offset : tuple(float, float, float)
        Position of the center of the wake mesh relative to the center of the charge mesh, in m. Default: (0, 0, 0)
        For example, an offset of (0, 0, 1e-3) gives the wake on a mesh that is 1 mm ahead of the bunch.
        An offset does not have to be a whole number of mesh cells.

    component : str
        Integrated Green functions (recommended). Convolve these with the density:

        'Es_IGF' : longitudinal field Es
        'Fx_IGF' : horizontal force (1+x/rho) (Ex - beta*c*By)
        'Fy_IGF' : vertical force (1+x/rho) (Ey + beta*c*Bx)

        Potentials. Convolve these with the z derivative of the density:

        's'    : potential of Es
        'x'    : potential of the horizontal force
        'y'    : potential of the vertical force
        'phi'  : potential of phi/rho
        'xhat' : 'x' less 'phi'

        All include radiation and space charge.

    Returns:
        Double-sized array for the Green function.

        To get a wake in 1/m^2, multiply the convolution by dx*dy*dz and by
            beta^2/rho^2    for the integrated Green functions
            beta^2/abs(rho) for the potentials


    """

    # handle negative rho
    rho_sign = np.sign(rho)
    rho = abs(rho)

    nx, ny, nz = tuple(density_shape)
    dx, dy, dz = tuple(deltas)  # Convenience

    # The Green function is singular where x, y or z is almost 0, but not exactly 0. Therefore it is only computed at
    # whole-cell offsets, and interpolated between them at the end.
    offsets = [offset_weights(o / delta) for o, delta in zip(offset, deltas)]

    # Change to internal coordinates
    dx = dx / rho
    dy = dy / rho
    dz = dz / (2 * rho)

    # Make an offset grid
    # Without an offset this is symmetric about 0, which is at [n-1]
    vecs = [
        (np.arange(-n + 1, n + len(weights)) + first) * delta
        for n, delta, (first, weights) in zip(density_shape, [dx, dy, dz], offsets)
    ]
    vecs[0] = rho_sign * vecs[0]  # Flip sign of x
    meshes = np.meshgrid(*vecs, indexing="ij")

    if component == "x":
        green = rho_sign * psi_x0(*meshes, gamma, dx, dy, dz)
    elif component == "xhat":
        green = rho_sign * psi_xhat0(*meshes, gamma, dx, dy, dz)
    elif component == "y":
        green = psi_y0(*meshes, gamma, dx, dy, dz)
    elif component == "phi":
        green = rho_sign * psi_phi0(*meshes, gamma, dx, dy, dz)
    elif component == "s":
        green = psi_s(*meshes, gamma)

    elif component == "Es_IGF":
        green = IGF_z(psi_s, *meshes, dz, gamma)
    elif component == "Fx_IGF":
        green = rho_sign * IGF_z(psi_x0, *meshes, dz, gamma, dx, dy, dz)
    elif component == "Fy_IGF":
        green = IGF_z(psi_y0, *meshes, dz, gamma, dx, dy, dz)

    else:
        raise ValueError(f"Unknown component: {component}")

    for axis, (_, weights) in enumerate(offsets):
        if len(weights) > 1:
            g = np.moveaxis(green, axis, 0)
            size = len(g) - len(weights) + 1
            g = sum(w * g[i : i + size] for i, w in enumerate(weights))
            green = np.moveaxis(g, 0, axis)

    return green


def IGF_z(potential, x, y, z, dz, gamma, *args):
    """
    Integrated Green function (IGF): the average of a force over a mesh cell in z.

    The force is d(potential)/dz / 2, so its integral over the cell is exactly the difference of the
    potential between the two ends. No quadrature is needed. The integration is in z only, not x and y.

    All coordinates are scaled, as in csr3d.core. args are passed on to the potential after gamma.
    """
    return (
        potential(x, y, z + dz / 2, gamma, *args)
        - potential(x, y, z - dz / 2, gamma, *args)
    ) / (2 * dz)
