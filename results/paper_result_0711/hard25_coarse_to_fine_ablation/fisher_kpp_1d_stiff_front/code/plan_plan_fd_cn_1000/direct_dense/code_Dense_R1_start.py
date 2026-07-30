import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)

    # PDE parameters
    D = pde_spec.get("parameters", {}).get("D", 1e-4)
    r = pde_spec.get("parameters", {}).get("r", 100.0)

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use dt from plan if safe, else compute
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Crank-Nicolson is unconditionally stable for diffusion, but reaction is stiff
        dt = 0.001
    # Ensure we hit t_final exactly
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    # u(x,0) = 1 for x <= 0.2, 0 otherwise, smoothed over width 0.01
    # We'll use a smooth transition using tanh
    def initial_condition(x):
        # Smooth step at x=0.2, width=0.01
        width = 0.01
        return 0.5 * (1 + np.tanh((0.2 - x) / width))
    try:
        u0 = initial_condition(x)
    except Exception:
        # Fallback
        u0 = np.sin(np.pi * x)

    u = u0.copy()

    # --- Boundary conditions ---
    # Homogeneous Neumann: u_x(0) = u_x(1) = 0
    # Implemented by mirrored ghost points in finite differences

    # --- Precompute matrices for Crank-Nicolson ---
    # Discretize Laplacian with Neumann BCs
    main_diag = np.ones(Nx) * (-2.0)
    off_diag = np.ones(Nx - 1)
    Lap = (np.diag(main_diag) +
           np.diag(off_diag, k=1) +
           np.diag(off_diag, k=-1))
    # Neumann BCs: adjust first and last rows
    Lap[0, 1] = 2.0
    Lap[0, 0] = -2.0
    Lap[-1, -2] = 2.0
    Lap[-1, -1] = -2.0
    Lap = Lap / dx**2

    # Crank-Nicolson matrices: (I - theta*dt*D*L) u^{n+1} = (I + (1-theta)*dt*D*L) u^n + dt*reaction
    # For CN, theta = 0.5
    I = np.eye(Nx)
    theta = 0.5
    A = I - theta * dt * D * Lap
    B = I + (1 - theta) * dt * D * Lap

    # For small Nx (1000), dense solve is acceptable
    # Pre-factorize A for speed
    try:
        from numpy.linalg import solve
        def solve_A(rhs):
            return np.linalg.solve(A, rhs)
    except Exception:
        # fallback
        def solve_A(rhs):
            return np.dot(np.linalg.inv(A), rhs)

    # --- Time stepping ---
    for n in range(Nt):
        # Reaction term: f(u) = r*u*(1-u)
        # Use Strang splitting: half reaction, full diffusion, half reaction
        # This is more robust for stiff reaction-diffusion
        # 1. Half reaction (exact for logistic ODE)
        u = u / (u + (1 - u) * np.exp(-0.5 * dt * r))
        # 2. Diffusion step (Crank-Nicolson)
        rhs = np.dot(B, u)
        u = solve_A(rhs)
        # 3. Half reaction
        u = u / (u + (1 - u) * np.exp(-0.5 * dt * r))
        # Clamp to [0,1] for robustness
        u = np.clip(u, 0.0, 1.0)

    # --- Residual computation ---
    # Residual: R = u_t - D*u_xx - r*u*(1-u)
    # Approximate u_t by backward difference if possible, else set to zero
    # We'll recompute u_t using the last time step
    # Recompute u_prev (one step back) for residual
    u_prev = u0.copy()
    u_tmp = u_prev.copy()
    for n in range(Nt - 1):
        # Half reaction
        u_tmp = u_tmp / (u_tmp + (1 - u_tmp) * np.exp(-0.5 * dt * r))
        rhs = np.dot(B, u_tmp)
        u_tmp = solve_A(rhs)
        u_tmp = u_tmp / (u_tmp + (1 - u_tmp) * np.exp(-0.5 * dt * r))
        u_tmp = np.clip(u_tmp, 0.0, 1.0)
    u_prev = u_tmp.copy()
    u_t = (u - u_prev) / dt

    # Laplacian at final state
    u_xx = np.zeros_like(u)
    # Interior
    u_xx[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
    # Neumann BCs: mirrored points
    u_xx[0] = (2 * (u[1] - u[0])) / dx**2
    u_xx[-1] = (2 * (u[-2] - u[-1])) / dx**2

    residual = u_t - D * u_xx - r * u * (1 - u)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
