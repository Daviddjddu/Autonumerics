import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    c = float(pde_spec["parameters"]["c"])
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    t0, tf = pde_spec["t_span"]
    # Discretization parameters (choose stable values)
    Nx = 101  # number of spatial points
    Nt = 1000  # number of time steps (will adjust dt for stability)
    x = np.linspace(x_min, x_max, Nx)
    dx = x[1] - x[0]
    # CFL condition for stability: c*dt/dx <= 1
    dt = (dx / c) * 0.9  # safety factor
    Nt = int(np.ceil((tf - t0) / dt))
    dt = (tf - t0) / Nt  # adjust dt to hit tf exactly
    t = np.linspace(t0, tf, Nt + 1)
    # Initial condition
    u0 = np.sin(np.pi * x)
    v0 = np.zeros_like(x)
    # Allocate solution array
    u = np.zeros((Nt + 1, Nx))
    u[0, :] = u0
    # First time step using Taylor expansion (since u_t(x,0)=0)
    u[1, 1:-1] = (
        u0[1:-1]
        + dt * v0[1:-1]
        + 0.5 * (c * dt / dx) ** 2 * (u0[2:] - 2 * u0[1:-1] + u0[:-2])
    )
    # Enforce Dirichlet BCs
    u[1, 0] = 0.0
    u[1, -1] = 0.0
    # Time stepping (leapfrog/central difference)
    for n in range(1, Nt):
        u[n + 1, 1:-1] = (
            2 * u[n, 1:-1]
            - u[n - 1, 1:-1]
            + (c * dt / dx) ** 2 * (u[n, 2:] - 2 * u[n, 1:-1] + u[n, :-2])
        )
        u[n + 1, 0] = 0.0
        u[n + 1, -1] = 0.0
    # Compute residual at each point (should be small if solution is accurate)
    residual = np.zeros_like(u)
    # For interior points and time steps (exclude first and last time step)
    for n in range(1, Nt):
        u_tt = (u[n + 1, 1:-1] - 2 * u[n, 1:-1] + u[n - 1, 1:-1]) / dt ** 2
        u_xx = (u[n, 2:] - 2 * u[n, 1:-1] + u[n, :-2]) / dx ** 2
        residual[n, 1:-1] = u_tt - c ** 2 * u_xx
    coords = {"x": x, "t": t}
    return {"u": u, "coords": coords, "residual": residual}
