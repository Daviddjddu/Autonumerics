import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    c_x = pde_spec["parameters"]["c_x"]
    c_y = pde_spec["parameters"]["c_y"]
    x_min, x_max = pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]
    y_min, y_max = pde_spec["domain"]["y_min"], pde_spec["domain"]["y_max"]
    t0, tf = pde_spec["t_span"]
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Discretization parameters (choose stable values)
    Nx = 64
    Ny = 64
    dx = Lx / Nx
    dy = Ly / Ny

    # CFL condition for upwind/forward Euler
    cfl = 0.4
    dt_x = cfl * dx / abs(c_x) if c_x != 0 else np.inf
    dt_y = cfl * dy / abs(c_y) if c_y != 0 else np.inf
    dt = min(dt_x, dt_y, 0.01)
    Nt = int(np.ceil((tf - t0) / dt))
    dt = (tf - t0) / Nt  # Adjust so that t=final_time is hit exactly

    # Grids
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition
    u = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    # Time stepping
    for n in range(Nt):
        # Periodic upwind finite difference
        u_x = np.zeros_like(u)
        u_y = np.zeros_like(u)
        if c_x >= 0:
            u_x = (u - np.roll(u, 1, axis=0)) / dx
        else:
            u_x = (np.roll(u, -1, axis=0) - u) / dx
        if c_y >= 0:
            u_y = (u - np.roll(u, 1, axis=1)) / dy
        else:
            u_y = (np.roll(u, -1, axis=1) - u) / dy
        u = u - dt * (c_x * u_x + c_y * u_y)

    # Compute residual at final time
    # Residual: r = u_t + c_x u_x + c_y u_y
    # Approximate u_t by backward difference
    # Step back one dt to get u_prev
    u_prev = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    u_tmp = u_prev.copy()
    for n in range(Nt-1):
        if c_x >= 0:
            u_x = (u_tmp - np.roll(u_tmp, 1, axis=0)) / dx
        else:
            u_x = (np.roll(u_tmp, -1, axis=0) - u_tmp) / dx
        if c_y >= 0:
            u_y = (u_tmp - np.roll(u_tmp, 1, axis=1)) / dy
        else:
            u_y = (np.roll(u_tmp, -1, axis=1) - u_tmp) / dy
        u_tmp = u_tmp - dt * (c_x * u_x + c_y * u_y)
    u_prev = u_tmp

    u_t = (u - u_prev) / dt
    if c_x >= 0:
        u_x = (u - np.roll(u, 1, axis=0)) / dx
    else:
        u_x = (np.roll(u, -1, axis=0) - u) / dx
    if c_y >= 0:
        u_y = (u - np.roll(u, 1, axis=1)) / dy
    else:
        u_y = (np.roll(u, -1, axis=1) - u) / dy
    residual = u_t + c_x * u_x + c_y * u_y

    coords = {'x': x, 'y': y, 't': tf}
    return {'u': u, 'coords': coords, 'residual': residual}
