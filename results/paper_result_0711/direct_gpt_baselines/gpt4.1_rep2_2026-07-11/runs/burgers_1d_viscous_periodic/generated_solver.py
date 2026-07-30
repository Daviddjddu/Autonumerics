import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    nu = float(pde_spec["parameters"]["nu"])
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    t0, t1 = pde_spec["t_span"]
    final_time = float(pde_spec["final_time"])
    periodic = pde_spec["boundary_conditions"]["type"] == "periodic"
    initial_condition = pde_spec["initial_condition"]

    # Discretization parameters (chosen for stability and accuracy)
    Nx = 201  # spatial points
    Nt = 2000  # time steps
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    dt = (t1 - t0) / Nt

    # CFL condition for Burgers: dt <= dx / max|u|, and for diffusion: dt <= dx^2/(2*nu)
    # For initial u, max|u| = 1, so dt <= dx/1 and dt <= dx^2/(2*nu)
    max_u = 1.0
    dt_adv = dx / max_u
    dt_diff = dx**2 / (2*nu)
    dt = min(dt, 0.8*dt_adv, 0.5*dt_diff)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt to hit final time exactly
    t = np.linspace(t0, t1, Nt+1)

    # Initial condition
    u = eval(initial_condition, {"np": np, "x": x})

    # Storage for solution at each time step (only final needed, but for residual, keep last two)
    u_prev = u.copy()
    u_new = np.zeros_like(u)

    # Helper for periodic BCs
    def periodic_roll(arr, shift):
        return np.roll(arr, shift)

    # Time stepping: use explicit upwind for convection, central for diffusion (Godunov splitting)
    for n in range(Nt):
        # Compute spatial derivatives
        u_x = (periodic_roll(u, -1) - periodic_roll(u, 1)) / (2*dx)
        u_xx = (periodic_roll(u, -1) - 2*u + periodic_roll(u, 1)) / dx**2

        # Explicit time step (Euler)
        u_new = u - dt * u * u_x + dt * nu * u_xx

        u = u_new

    # Compute residual at final time
    # Residual: R = u_t + u*u_x - nu*u_xx
    # Approximate u_t by backward difference
    u_x = (periodic_roll(u, -1) - periodic_roll(u, 1)) / (2*dx)
    u_xx = (periodic_roll(u, -1) - 2*u + periodic_roll(u, 1)) / dx**2
    u_t = (u - u_prev) / dt
    residual = u_t + u * u_x - nu * u_xx

    result = {
        "u": u.copy(),
        "coords": {"x": x, "t": t[-1]},
        "residual": residual
    }
    return result
