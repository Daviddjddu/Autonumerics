import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    D = pde_spec["parameters"]["D"]
    r = pde_spec["parameters"]["r"]
    x0, x1 = pde_spec["domain"]["bounds"]["x"]
    y0, y1 = pde_spec["domain"]["bounds"]["y"]
    t0, t1 = pde_spec["t_span"]
    final_time = pde_spec["final_time"]
    bc_val = pde_spec["boundary_conditions"]["values"]["u"]

    # Discretization parameters
    Nx = 51
    Ny = 51
    Nt = 201

    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    t = np.linspace(t0, t1, Nt)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    dt = (t1 - t0) / (Nt - 1)

    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition
    u = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u_new = np.zeros_like(u)

    # Precompute coefficients for ADI (Peaceman-Rachford)
    rx = D * dt / (2 * dx * dx)
    ry = D * dt / (2 * dy * dy)
    rr = r * dt / 2

    # Tridiagonal matrices for x and y directions
    Ax = np.eye(Nx)
    for i in range(1, Nx-1):
        Ax[i, i-1] = -rx
        Ax[i, i]   = 1 + 2*rx + rr
        Ax[i, i+1] = -rx
    Ax[0, :] = 0
    Ax[0,0] = 1
    Ax[-1,:] = 0
    Ax[-1,-1] = 1

    Bx = np.eye(Nx)
    for i in range(1, Nx-1):
        Bx[i, i-1] = rx
        Bx[i, i]   = 1 - 2*rx - rr
        Bx[i, i+1] = rx
    Bx[0, :] = 0
    Bx[0,0] = 1
    Bx[-1,:] = 0
    Bx[-1,-1] = 1

    Ay = np.eye(Ny)
    for j in range(1, Ny-1):
        Ay[j, j-1] = -ry
        Ay[j, j]   = 1 + 2*ry + rr
        Ay[j, j+1] = -ry
    Ay[0, :] = 0
    Ay[0,0] = 1
    Ay[-1,:] = 0
    Ay[-1,-1] = 1

    By = np.eye(Ny)
    for j in range(1, Ny-1):
        By[j, j-1] = ry
        By[j, j]   = 1 - 2*ry - rr
        By[j, j+1] = ry
    By[0, :] = 0
    By[0,0] = 1
    By[-1,:] = 0
    By[-1,-1] = 1

    # Time stepping: Peaceman-Rachford ADI
    for n in range(Nt-1):
        # First half-step: x implicit, y explicit
        u_star = np.zeros_like(u)
        for j in range(Ny):
            rhs = Bx @ u[:,j]
            # Dirichlet BCs
            rhs[0] = bc_val
            rhs[-1] = bc_val
            u_star[:,j] = np.linalg.solve(Ax, rhs)
        # Second half-step: y implicit, x explicit
        for i in range(Nx):
            rhs = By @ u_star[i,:]
            rhs[0] = bc_val
            rhs[-1] = bc_val
            u_new[i,:] = np.linalg.solve(Ay, rhs)
        # Enforce Dirichlet BCs
        u_new[0,:] = bc_val
        u_new[-1,:] = bc_val
        u_new[:,0] = bc_val
        u_new[:,-1] = bc_val
        u, u_new = u_new, u

    # Compute residual at final time
    # u_t ≈ (u - u_prev) / dt
    # Laplacian
    lap = np.zeros_like(u)
    lap[1:-1,1:-1] = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
    )
    # For residual, use backward difference for u_t
    # Recompute u_prev by stepping backward one dt
    u_prev = np.copy(u)
    for j in range(Ny):
        rhs = Bx @ u[:,j]
        rhs[0] = bc_val
        rhs[-1] = bc_val
        u_star[:,j] = np.linalg.solve(Ax, rhs)
    for i in range(Nx):
        rhs = By @ u_star[i,:]
        rhs[0] = bc_val
        rhs[-1] = bc_val
        u_prev[i,:] = np.linalg.solve(Ay, rhs)
    u_prev[0,:] = bc_val
    u_prev[-1,:] = bc_val
    u_prev[:,0] = bc_val
    u_prev[:,-1] = bc_val

    u_t = (u - u_prev) / dt
    residual = u_t - D * lap - r * u

    coords = {'x': x, 'y': y, 't': t[-1]}
    return {'u': u, 'coords': coords, 'residual': residual}
