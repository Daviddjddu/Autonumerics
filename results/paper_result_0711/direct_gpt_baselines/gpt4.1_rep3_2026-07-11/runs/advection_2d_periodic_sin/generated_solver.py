import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    c_x = pde_spec["parameters"]["c_x"]
    c_y = pde_spec["parameters"]["c_y"]
    x_min, x_max = pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]
    y_min, y_max = pde_spec["domain"]["y_min"], pde_spec["domain"]["y_max"]
    t0, tf = pde_spec["t_span"][0], pde_spec["t_span"][1]
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Discretization parameters (choose stable values)
    Nx = 64
    Ny = 64
    dx = Lx / Nx
    dy = Ly / Ny

    # CFL condition for upwind/forward Euler: dt <= min(dx/|c_x|, dy/|c_y|)
    cfl = 0.4
    dt_x = dx / abs(c_x) if c_x != 0 else np.inf
    dt_y = dy / abs(c_y) if c_y != 0 else np.inf
    dt = cfl * min(dt_x, dt_y)
    Nt = int(np.ceil((tf - t0) / dt))
    dt = (tf - t0) / Nt  # adjust so that t_Nt = tf exactly

    # Grids
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition
    u = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    # Time stepping (1st order upwind, periodic BCs)
    for n in range(Nt):
        # Periodic shift indices
        u_xp = np.roll(u, -1, axis=0)
        u_xm = np.roll(u, 1, axis=0)
        u_yp = np.roll(u, -1, axis=1)
        u_ym = np.roll(u, 1, axis=1)

        # Upwind in x
        if c_x >= 0:
            du_dx = (u - u_xm) / dx
        else:
            du_dx = (u_xp - u) / dx

        # Upwind in y
        if c_y >= 0:
            du_dy = (u - u_ym) / dy
        else:
            du_dy = (u_yp - u) / dy

        u = u - dt * (c_x * du_dx + c_y * du_dy)

    # Compute residual at final time (pointwise)
    # Residual: r = u_t + c_x u_x + c_y u_y
    # Approximate u_t by backward difference
    # Recompute u_prev (one step back)
    u_prev = u.copy()
    for n in range(1):
        u_xp = np.roll(u_prev, -1, axis=0)
        u_xm = np.roll(u_prev, 1, axis=0)
        u_yp = np.roll(u_prev, -1, axis=1)
        u_ym = np.roll(u_prev, 1, axis=1)
        if c_x >= 0:
            du_dx = (u_prev - u_xm) / dx
        else:
            du_dx = (u_xp - u_prev) / dx
        if c_y >= 0:
            du_dy = (u_prev - u_ym) / dy
        else:
            du_dy = (u_yp - u_prev) / dy
        u_prev = u_prev + dt * (c_x * du_dx + c_y * du_dy)
    u_t = (u - u_prev) / dt

    # Central difference for residual spatial derivatives
    u_xp = np.roll(u, -1, axis=0)
    u_xm = np.roll(u, 1, axis=0)
    u_yp = np.roll(u, -1, axis=1)
    u_ym = np.roll(u, 1, axis=1)
    du_dx_c = (u_xp - u_xm) / (2 * dx)
    du_dy_c = (u_yp - u_ym) / (2 * dy)
    residual = u_t + c_x * du_dx_c + c_y * du_dy_c

    coords = {'x': x, 'y': y, 't': tf}
    return {'u': u, 'coords': coords, 'residual': residual}
