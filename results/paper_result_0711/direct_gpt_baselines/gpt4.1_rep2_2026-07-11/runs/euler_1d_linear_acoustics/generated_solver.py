import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    x_min = pde_spec["domain"]["bounds"]["x"][0]
    x_max = pde_spec["domain"]["bounds"]["x"][1]
    t0 = pde_spec["t_span"][0]
    tf = pde_spec["t_span"][1]
    rho0 = float(pde_spec["parameters"]["rho0"])
    c = float(pde_spec["parameters"]["c"])
    L = x_max - x_min

    # Discretization parameters
    Nx = 128  # spatial points
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid

    dt = 0.4 * dx / c  # CFL condition for stability
    Nt = int(np.ceil((tf - t0) / dt))
    dt = (tf - t0) / Nt  # adjust dt to hit tf exactly
    t = np.linspace(t0, tf, Nt + 1)

    # Initial conditions
    p = np.sin(x)
    u = np.zeros_like(x)

    # Storage for solution at all times
    u_all = np.zeros((Nt + 1, 2, Nx))  # [time, field, x], field: 0=p, 1=u
    u_all[0, 0, :] = p
    u_all[0, 1, :] = u

    # Helper for periodic derivative
    def ddx(f):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # Time stepping: 2nd order leapfrog (staggered in time)
    # First step: use RK2 to start
    p_n = p.copy()
    u_n = u.copy()

    # RK2 for first step
    p_x = ddx(p_n)
    u_x = ddx(u_n)
    p1 = p_n - dt * c**2 * rho0 * u_x
    u1 = u_n - dt * (1 / rho0) * p_x

    # Store first step
    u_all[1, 0, :] = p1
    u_all[1, 1, :] = u1

    # Leapfrog for subsequent steps
    for n in range(1, Nt):
        p_nm1 = u_all[n - 1, 0, :]
        u_nm1 = u_all[n - 1, 1, :]
        p_n = u_all[n, 0, :]
        u_n = u_all[n, 1, :]

        # Leapfrog update
        p_x = ddx(p_n)
        u_x = ddx(u_n)
        p_np1 = p_nm1 - 2 * dt * c**2 * rho0 * u_x
        u_np1 = u_nm1 - 2 * dt * (1 / rho0) * p_x

        u_all[n + 1, 0, :] = p_np1
        u_all[n + 1, 1, :] = u_np1

    # Final solution
    u_final = u_all[-1]  # shape (2, Nx)

    # Compute residual at final time
    # residual_p = p_t + c^2 * rho0 * u_x
    # residual_u = u_t + (1/rho0) * p_x
    # Approximate time derivative with backward difference
    p_t = (u_all[-1, 0, :] - u_all[-2, 0, :]) / dt
    u_t = (u_all[-1, 1, :] - u_all[-2, 1, :]) / dt
    u_x = ddx(u_final[1])
    p_x = ddx(u_final[0])
    residual_p = p_t + c**2 * rho0 * u_x
    residual_u = u_t + (1 / rho0) * p_x
    residual = np.stack([residual_p, residual_u], axis=0)  # shape (2, Nx)

    coords = {'x': x, 't': t}

    return {
        'u': u_final,         # shape (2, Nx), u[0]=p, u[1]=u
        'coords': coords,
        'residual': residual # shape (2, Nx)
    }
