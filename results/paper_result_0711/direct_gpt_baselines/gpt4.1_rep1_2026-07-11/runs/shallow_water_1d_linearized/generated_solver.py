import numpy as np

def solve_pde(pde_spec, plan):
    # Extract domain and parameters
    x_min = pde_spec["domain"]["bounds"]["x"][0]
    x_max = pde_spec["domain"]["bounds"]["x"][1]
    t0, t1 = pde_spec["t_span"]
    H = float(pde_spec["parameters"]["H"])
    g = float(pde_spec["parameters"]["g"])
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
    eta_sol = np.zeros((Nt + 1, Nx))
    u_sol = np.zeros((Nt + 1, Nx))
    eta_sol[0] = eta
    u_sol[0] = u

    # Helper for periodic derivative
    def ddx(f):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # Time stepping: Leapfrog (second-order, explicit, stable for linear waves with CFL<1)
    # First step: Forward Euler for u and eta
    eta_x = ddx(eta)
    u_x = ddx(u)
    eta_new = eta - dt * H * u_x
    u_new = u - dt * g * eta_x
    eta_sol[1] = eta_new
    u_sol[1] = u_new

    for n in range(1, Nt):
        eta_x = ddx(eta_sol[n])
        u_x = ddx(u_sol[n])
        # Leapfrog update
        eta_next = eta_sol[n-1] - 2 * dt * H * u_x
        u_next = u_sol[n-1] - 2 * dt * g * eta_x
        eta_sol[n+1] = eta_next
        u_sol[n+1] = u_next

    # Final solution at t1
    eta_final = eta_sol[-1]
    u_final = u_sol[-1]

    # Compute residuals at final time
    # Residuals: r1 = eta_t + H u_x, r2 = u_t + g eta_x
    # Approximate time derivatives with backward difference
    eta_t = (eta_sol[-1] - eta_sol[-2]) / dt
    u_t = (u_sol[-1] - u_sol[-2]) / dt
    eta_x = ddx(eta_final)
    u_x = ddx(u_final)
    residual_eta = eta_t + H * u_x
    residual_u = u_t + g * eta_x
    # Stack residuals: shape (2, Nx)
    residual = np.stack([residual_eta, residual_u], axis=0)

    # Output
    u_out = np.stack([eta_final, u_final], axis=0)  # shape (2, Nx)
    coords = {'x': x, 't': t[-1]}
    return {'u': u_out, 'coords': coords, 'residual': residual}
