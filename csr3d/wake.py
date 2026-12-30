import numpy as np

from csr3d.core import psi_x0, psi_xhat0,  psi_y0, psi_s, psi_phi0


def symmetric_vec(n, d):
    """
    Returns a symmetric vector about 0 of length 2*n with spacing d.
    The center = 0 is at [n-1]
    """
    return np.arange(-n+1,n+1,1)*d

def green_mesh(density_shape, deltas, rho=None, gamma=None, offset=(0,0,0), component='s'):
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
    dx, dy, dz = tuple(deltas) # Convenience
    
    # Change to internal coordinates
    dx = dx/rho
    dy = dy/rho
    dz = dz/(2*rho)
    
    # Make an offset grid
    vecs = [symmetric_vec(n, delta) for n, delta, o in zip(density_shape, [dx,dy,dz], offset)] 
    vecs[0] = rho_sign*vecs[0] # Flip sign of x
    meshes = np.meshgrid(*vecs, indexing='ij')

    
    
    if component == 'x':
        green = rho_sign*psi_x0(*meshes, gamma, dx, dy, dz)      
    elif component == 'xhat':
        green = rho_sign*psi_xhat0(*meshes, gamma, dx, dy, dz)           
    elif component == 'y':
        green = psi_y0(*meshes, gamma, dx, dy, dz)    
    elif component == 'phi':
        green = rho_sign*psi_phi0(*meshes, gamma, dx, dy, dz)            
    elif component == 's':
        green = psi_s(*meshes, gamma)
        
    elif component == 'Es_IGF':
        green = IGF_z(psi_s, *meshes, dz, gamma)
    elif component == 'Fx_IGF':
        green = rho_sign*IGF_z(psi_x0, *meshes, dz, gamma, dx, dy, dz)
    elif component == 'Fy_IGF':
        green = IGF_z(psi_y0, *meshes, dz, gamma, dx, dy, dz)

    else:
        raise ValueError(f'Unknown component: {component}')
    
    return green


def IGF_z(potential, x, y, z, dz, gamma, *args):
    """
    Integrated Green function (IGF): the average of a force over a mesh cell in z.
    
    The force is d(potential)/dz / 2, so its integral over the cell is exactly the difference of the
    potential between the two ends. No quadrature is needed. The integration is in z only, not x and y.
    
    All coordinates are scaled, as in csr3d.core. args are passed on to the potential after gamma.
    """
    return (potential(x, y, z + dz/2, gamma, *args) - potential(x, y, z - dz/2, gamma, *args))/(2*dz)
