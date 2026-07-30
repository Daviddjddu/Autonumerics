import numpy as np

def solve_pde(pde_spec, plan):
    # Domain and grid
    x0, x1 = pde_spec['domain']['bounds']['x']
    y0, y1 = pde_spec['domain']['bounds']['y']
    Nx = 51  # grid points in x
    Ny = 51  # grid points in y
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initialize solution array
    u = np.zeros((Nx, Ny))

    # Apply Dirichlet boundary conditions
    # u(x,0) = 0
    u[:, 0] = 0
    # u(x,1) = sin(pi*x)
    u[:, -1] = np.sin(np.pi * x)
    # u(0,y) = 0
    u[0, :] = 0
    # u(1,y) = 0
    u[-1, :] = 0

    # Prepare for iterative solution (Gauss-Seidel)
    max_iter = 10000
    tol = 1e-7
    for it in range(max_iter):
        u_old = u.copy()
        # Update interior points
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                u[i, j] = (
                    (u[i+1, j] + u[i-1, j]) * dy**2 +
                    (u[i, j+1] + u[i, j-1]) * dx**2
                ) / (2 * (dx**2 + dy**2))
        # Re-impose boundary conditions (in case of roundoff)
        u[:, 0] = 0
        u[:, -1] = np.sin(np.pi * x)
        u[0, :] = 0
        u[-1, :] = 0
        # Check for convergence
        err = np.max(np.abs(u - u_old))
        if err < tol:
            break

    # Compute residual at each point
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            u_xx = (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx**2
            u_yy = (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy**2
            residual[i, j] = u_xx + u_yy

    coords = {'x': x, 'y': y}
    return {'u': u, 'coords': coords, 'residual': residual}
