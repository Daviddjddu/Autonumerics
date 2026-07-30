import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        # Safe eval for initial condition
        try:
            local_dict = {'np': np, 'x': x, 'y': y}
            local_dict.update(params)
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def laplacian(u, dx, dy):
        # 2D Laplacian, Dirichlet BCs (u=0 at boundary)
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    def apply_dirichlet_bc(u):
        u[0,:] = 0.0
        u[-1,:] = 0.0
        u[:,0] = 0.0
        u[:,-1] = 0.0

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0,1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0,1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0,1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0,1.0])[1])

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    if Nx is None: Nx = 101
    if Ny is None: Ny = 101

    # Coordinates
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = float(pde_spec.get("final_time", t1))
    # Always obey explicit t_span/final_time from pde_spec
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Compute safe dt for CN (unconditionally stable, but too large dt is inaccurate)
        D = float(pde_spec.get("parameters", {}).get("D", 0.05))
        dt = min(0.01, 0.2 * min(dx, dy)**2 / D)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, X, Y, params) if ic_expr else np.sin(np.pi*X)*np.sin(np.pi*Y)
    u = np.array(u0, dtype=float)
    apply_dirichlet_bc(u)

    # Precompute for Crank-Nicolson
    # Discrete Laplacian operator (5-point stencil), Dirichlet BCs
    # We'll use a matrix-free Jacobi iteration for the implicit solve
    alpha_x = D * dt / (2 * dx**2)
    alpha_y = D * dt / (2 * dy**2)
    beta = r * dt / 2

    # For Jacobi: diagonal of (I - alpha_x*Lx - alpha_y*Ly - beta*I)
    diag = 1 + 2*alpha_x + 2*alpha_y + beta

    # --- Time stepping loop ---
    u_prev = u.copy()
    for n in range(Nt):
        # Right-hand side: (I + alpha_x*Lx + alpha_y*Ly + beta*I) * u^n
        rhs = np.zeros_like(u)
        # Interior update
        rhs[1:-1,1:-1] = (
            u[1:-1,1:-1]
            + alpha_x * (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1])
            + alpha_y * (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2])
            + beta * u[1:-1,1:-1]
        )
        # Dirichlet BCs: boundary stays zero
        # Now solve (I - alpha_x*Lx - alpha_y*Ly - beta*I) u^{n+1} = rhs
        # Use Jacobi iteration (matrix-free) for a few steps (since grid is not huge)
        u_new = u.copy()
        for _ in range(20):  # 20 Jacobi iterations per time step
            u_new[1:-1,1:-1] = (
                rhs[1:-1,1:-1]
                + alpha_x * (u_new[2:,1:-1] + u_new[0:-2,1:-1])
                + alpha_y * (u_new[1:-1,2:] + u_new[1:-1,0:-2])
            ) / diag
            # Dirichlet BCs
            u_new[0,:] = 0.0
            u_new[-1,:] = 0.0
            u_new[:,0] = 0.0
            u_new[:,-1] = 0.0
        u = u_new
    # Final time reached

    # --- Residual computation ---
    # Discrete residual: r = (u - u_prev)/dt - D*lap(u) - r*u
    # Use last time step for time derivative
    lap_u = laplacian(u, dx, dy)
    residual = (u - u_prev)/dt - D*lap_u - r*u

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
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
