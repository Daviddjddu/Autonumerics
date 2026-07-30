import numpy as np

def solve_pde(pde_spec, plan):
    # Extract domain and problem parameters
    x_min = pde_spec["domain"]["bounds"]["x"][0]
    x_max = pde_spec["domain"]["bounds"]["x"][1]
    t0 = pde_spec["t_span"][0]
    tf = pde_spec["t_span"][1]
    L = x_max - x_min

    # Discretization parameters (choose stable values)
    Nx = 256  # spatial points (fine enough for shock formation)
    dx = (x_max - x_min) / Nx
    dt = 0.2 * dx  # CFL-like, but implicit allows larger dt
    Nt = int(np.ceil((tf - t0) / dt))
    dt = (tf - t0) / Nt  # adjust dt to hit tf exactly

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    t = np.linspace(t0, tf, Nt + 1)

    # Initial condition
    u = np.sin(x)
    u_hist = np.zeros((Nt + 1, Nx))
    u_hist[0] = u.copy()

    # Helper: periodic first derivative (central difference)
    def dudx(u):
        return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

    # Helper: periodic first derivative (backward difference)
    def dudx_bwd(u):
        return (u - np.roll(u, 1)) / dx

    # Newton-Raphson for implicit step: u^{n+1} - u^n + dt * u^{n+1} * u_x^{n+1} = 0
    def implicit_step(u0, dt, tol=1e-10, maxiter=20):
        u_new = u0.copy()
        for it in range(maxiter):
            # Residual: F(u_new) = u_new - u0 + dt * u_new * dudx(u_new)
            dudx_new = dudx(u_new)
            F = u_new - u0 + dt * u_new * dudx_new

            # Jacobian-vector product: Jv = v + dt * (v * dudx_new + u_new * dudx(v))
            # We'll use a simple fixed-point iteration for robustness (Picard)
            normF = np.linalg.norm(F, np.inf)
            if normF < tol:
                break
            # Picard: u_new^{k+1} = u0 - dt * u_new^k * dudx(u_new^k)
            u_new = u0 - dt * u_new * dudx_new
        return u_new

    # Time stepping
    for n in range(Nt):
        u = implicit_step(u, dt)
        u_hist[n + 1] = u

    # Compute residual at each point in space and time
    # Residual: r = u_t + u * u_x
    residual = np.zeros_like(u_hist)
    for n in range(1, Nt + 1):
        u_t = (u_hist[n] - u_hist[n - 1]) / dt
        u_x = dudx(u_hist[n])
        residual[n] = u_t + u_hist[n] * u_x
    # For n=0, set residual to zero (no time derivative)
    residual[0] = 0.0

    coords = {'x': x, 't': t}

    return {
        'u': u_hist,
        'coords': coords,
        'residual': residual
    }
