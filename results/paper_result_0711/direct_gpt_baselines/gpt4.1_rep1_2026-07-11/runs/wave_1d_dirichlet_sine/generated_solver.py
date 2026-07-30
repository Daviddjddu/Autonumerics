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
    # Initial conditions
    u0 = np.sin(np.pi * x)
    v0 = np.zeros_like(x)
    # Storage for solution
    u = np.zeros((Nt + 1, Nx))
    u[0, :] = u0
    # First time step using Taylor expansion (since u_t(x,0)=0)
    u[1, 1:-1] = (
        u0[1:-1]
        + dt * v0[1:-1]
        + 0.5 * (c * dt / dx) ** 2 * (u0[2:] - 2 * u0[1:-1] + u0[:-2])
    )
    # Dirichlet BCs
    u[1, 0] = 0.0
    u[1, -1] = 0.0
    # Time stepping (leapfrog/central difference)
    r2 = (c * dt / dx) ** 2
    for n in range(1, Nt):
        u[n + 1, 1:-1] = (
            2 * u[n, 1:-1]
            - u[n - 1, 1:-1]
            + r2 * (u[n, 2:] - 2 * u[n, 1:-1] + u[n, :-2])
        )
        u[n + 1, 0] = 0.0
        u[n + 1, -1] = 0.0
    # Compute residual at each point and time
    residual = np.zeros_like(u)
    # Second time derivative (central difference)
    dtt_u = np.zeros_like(u)
    dtt_u[1:-1, :] = (u[2:, :] - 2 * u[1:-1, :] + u[:-2, :]) / dt ** 2
    # Second spatial derivative (central difference)
    dxx_u = np.zeros_like(u)
    dxx_u[:, 1:-1] = (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / dx ** 2
    # Residual: u_tt - c^2 u_xx
    residual = dtt_u - c ** 2 * dxx_u
    # Prepare output
    coords = {"x": x, "t": t}
    return {"u": u, "coords": coords, "residual": residual}
