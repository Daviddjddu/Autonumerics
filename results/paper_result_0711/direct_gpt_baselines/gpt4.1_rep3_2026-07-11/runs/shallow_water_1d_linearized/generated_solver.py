import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    H = float(pde_spec["parameters"]["H"])
    g = float(pde_spec["parameters"]["g"])
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    t0, t1 = pde_spec["t_span"]
    L = x_max - x_min

    # Discretization parameters
    Nx = 128  # spatial points (sufficient for smooth solution)
    dx = (x_max - x_min) / Nx
    c = np.sqrt(H * g)
    CFL = 0.5  # Courant number for stability
    dt = CFL * dx / c
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt to hit t1 exactly

    # Grids
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    t = np.linspace(t0, t1, Nt + 1)

    # Initial conditions
    eta = np.sin(x)
    u = np.zeros_like(x)

    # Storage for solution
    eta_all = np.zeros((Nt + 1, Nx))
    u_all = np.zeros((Nt + 1, Nx))
    eta_all[0] = eta
    u_all[0] = u

    # Helper for periodic derivative
    def ddx(f):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # Time stepping: Leapfrog (second-order, explicit, stable for linear waves with CFL<1)
    # First step: Forward Euler for eta^1, u^1
    eta_x = ddx(eta)
    u_x = ddx(u)
    eta1 = eta - dt * H * u_x
    u1 = u - dt * g * eta_x
    eta_all[1] = eta1
    u_all[1] = u1

    # Main loop: Leapfrog
    for n in range(1, Nt):
        eta_x = ddx(eta_all[n])
        u_x = ddx(u_all[n])
        eta_next = eta_all[n-1] - 2 * dt * H * u_x
        u_next = u_all[n-1] - 2 * dt * g * eta_x
        eta_all[n+1] = eta_next
        u_all[n+1] = u_next

    # Solution at final time
    u_out = np.empty((Nt + 1, Nx, 2))
    u_out[..., 0] = eta_all
    u_out[..., 1] = u_all

    # Residual computation at each time step
    # residual[...,0] = eta_t + H u_x
    # residual[...,1] = u_t + g eta_x
    residual = np.zeros_like(u_out)
    # Time derivatives (central difference in time, forward/backward at endpoints)
    d_eta_dt = np.zeros_like(eta_all)
    d_u_dt = np.zeros_like(u_all)
    d_eta_dt[1:-1] = (eta_all[2:] - eta_all[:-2]) / (2 * dt)
    d_u_dt[1:-1] = (u_all[2:] - u_all[:-2]) / (2 * dt)
    d_eta_dt[0] = (eta_all[1] - eta_all[0]) / dt
    d_eta_dt[-1] = (eta_all[-1] - eta_all[-2]) / dt
    d_u_dt[0] = (u_all[1] - u_all[0]) / dt
    d_u_dt[-1] = (u_all[-1] - u_all[-2]) / dt

    for n in range(Nt + 1):
        eta_x = ddx(eta_all[n])
        u_x = ddx(u_all[n])
        residual[n, :, 0] = d_eta_dt[n] + H * u_x
        residual[n, :, 1] = d_u_dt[n] + g * eta_x

    coords = {'x': x, 't': t}

    return {'u': u_out, 'coords': coords, 'residual': residual}
