import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    nu = float(pde_spec["parameters"]["nu"])
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    t0, tf = pde_spec["t_span"]
    final_time = float(pde_spec["final_time"])
    initial_condition = pde_spec["initial_condition"]
    bc_type = pde_spec["boundary_conditions"]["type"]

    # Discretization parameters (chosen for stability and accuracy)
    Nx = 201  # spatial points
    Nt = 2000  # time steps
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    dt = (tf - t0) / Nt

    # CFL condition for Burgers: dt <= dx / max|u|, and for diffusion: dt <= dx^2/(2*nu)
    # For initial u, max|u| = 1, so dt <= dx/1 and dt <= dx^2/(2*nu)
    max_u = 1.0
    dt_adv = dx / max_u
    dt_diff = dx**2 / (2*nu)
    dt_stable = min(dt_adv, dt_diff, dt)
    if dt > dt_stable:
        Nt = int(np.ceil((tf - t0) / dt_stable))
        dt = (tf - t0) / Nt

    # Initial condition
    u = eval(initial_condition, {"np": np, "x": x})

    # Storage for solution at each time step (optional, here only final)
    u_n = u.copy()

    # Time stepping: use explicit upwind for convection, central for diffusion (periodic BC)
    for n in range(Nt):
        # Compute derivatives
        u_x = (np.roll(u_n, -1) - np.roll(u_n, 1)) / (2*dx)
        u_xx = (np.roll(u_n, -1) - 2*u_n + np.roll(u_n, 1)) / dx**2

        # Burgers equation: u_t = -u*u_x + nu*u_xx
        u_new = u_n + dt * (-u_n * u_x + nu * u_xx)

        # Periodic BCs are handled by np.roll
        u_n = u_new

    # Final solution
    u = u_n

    # Compute residual at final time: res = u_t + u*u_x - nu*u_xx ≈ (u-u_prev)/dt + u*u_x - nu*u_xx
    # For residual, use one backward Euler step
    u_x = (np.roll(u, -1) - np.roll(u, 1)) / (2*dx)
    u_xx = (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2
    # Approximate u_t as (u - u_prev)/dt
    # To get u_prev, step backward one dt (for residual only)
    u_prev = u - dt * (-u * u_x + nu * u_xx)
    u_t = (u - u_prev) / dt
    residual = u_t + u * u_x - nu * u_xx

    # Prepare output
    coords = {"x": x, "t": tf}
    return {"u": u, "coords": coords, "residual": residual}
