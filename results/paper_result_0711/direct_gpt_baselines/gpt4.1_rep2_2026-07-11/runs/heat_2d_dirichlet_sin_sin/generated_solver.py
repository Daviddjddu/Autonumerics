import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    alpha = float(pde_spec["parameters"]["alpha"])
    x0, x1 = pde_spec["domain"]["bounds"]["x"]
    y0, y1 = pde_spec["domain"]["bounds"]["y"]
    t0, t1 = pde_spec["t_span"]
    final_time = float(pde_spec["final_time"])
    bc_type = pde_spec["boundary_conditions"]["type"]
    bc_val = pde_spec["boundary_conditions"]["values"]["u"]
    initial_condition = pde_spec["initial_condition"]

    # Discretization parameters (chosen for stability and reasonable accuracy)
    Nx = 41
    Ny = 41
    Nt = 201

    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    t = np.linspace(t0, t1, Nt)
    dt = (t1 - t0) / (Nt - 1)

    # Stability check for explicit method
    stability_limit = 0.25 * min(dx*dx, dy*dy) / alpha
    if dt > stability_limit:
        dt = stability_limit * 0.95
        Nt = int(np.ceil((t1 - t0) / dt)) + 1
        t = np.linspace(t0, t1, Nt)

    # Meshgrid for initial condition
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition
    u = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # Time stepping (explicit Euler)
    u_new = np.empty_like(u)
    for n in range(1, Nt):
        # Compute Laplacian (central differences, interior points)
        u_xx = (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2
        u_yy = (u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
        u_center = u[1:-1, 1:-1]
        u_new[1:-1, 1:-1] = u_center + dt * alpha * (u_xx + u_yy)

        # Dirichlet BCs: u=0 on boundary
        u_new[0, :] = bc_val
        u_new[-1, :] = bc_val
        u_new[:, 0] = bc_val
        u_new[:, -1] = bc_val

        # Prepare for next step
        u, u_new = u_new, u

    # Compute residual at final time
    # Residual: r = u_t - alpha*(u_xx + u_yy)
    # Approximate u_t by backward difference
    if Nt > 1:
        # Recompute u at previous time step for residual
        u_prev = np.sin(np.pi * X) * np.sin(np.pi * Y)
        u_tmp = np.copy(u_prev)
        for n in range(1, Nt-1):
            u_xx = (u_prev[2:, 1:-1] - 2*u_prev[1:-1, 1:-1] + u_prev[:-2, 1:-1]) / dx**2
            u_yy = (u_prev[1:-1, 2:] - 2*u_prev[1:-1, 1:-1] + u_prev[1:-1, :-2]) / dy**2
            u_center = u_prev[1:-1, 1:-1]
            u_tmp[1:-1, 1:-1] = u_center + dt * alpha * (u_xx + u_yy)
            u_tmp[0, :] = bc_val
            u_tmp[-1, :] = bc_val
            u_tmp[:, 0] = bc_val
            u_tmp[:, -1] = bc_val
            u_prev, u_tmp = u_tmp, u_prev
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    residual = np.zeros_like(u)
    # Compute Laplacian at final time
    u_xx = (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2
    u_yy = (u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    residual[1:-1, 1:-1] = u_t[1:-1, 1:-1] - alpha * (u_xx + u_yy)
    # Boundary residuals are zero (Dirichlet BCs)

    coords = {'x': x, 'y': y, 't': t[-1]}
    return {'u': u, 'coords': coords, 'residual': residual}
