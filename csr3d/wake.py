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
        's'    : longitudinal
        'x'    : horizontal, for the force (1+x/rho) (Ex - beta*c*By)
        'y'    : vertical, for the force (1+x/rho) (Ey + beta*c*Bx)
        'phi'  : potential term phi/rho
        'xhat' : 'x' less 'phi'
        
        All include radiation and space charge.
    
    Returns:
        Double-sized array for the Green function, to be convolved with the z derivative of the density

    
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
        
    elif component in ('Fx_IGF', 'Fy_IGF'):
        raise ValueError(f"Component '{component}' was removed. Use '{component[1]}', which gives the same force. "
                         "Convolve it with the z derivative of the density, not with the density.")

    else:
        raise ValueError(f'Unknown component: {component}')
    
    return green
