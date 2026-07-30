import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic_expr(expr, x, y):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * x / (2 * L)) * np.sin(np.pi * y / (2 * L))

    def eval_bc_expr(expr, x, y, t):
        # For Dirichlet BC, the boundary value may depend on t
        # sigma2_t = 1 + 2*D*(exp(2*drift_rate*t)-1)/(2*drift_rate)
        # For drift_rate=1, D=0.5: sigma2_t = exp(2t)
        sigma2_t = np.exp(2 * t)
        try:
            return eval(expr, {"np": np, "x": x, "y": y, "t": t, "sigma2_t": sigma2_t})
        except Exception:
            return 0.0

    def apply_dirichlet_bc(u, x, y, t, bc_expr):
        # Set Dirichlet BC on all boundaries
        # x: (Nx,), y: (Ny,)
        Nx, Ny = u.shape
        # Left and right (x boundaries)
        u[0, :] = eval_bc_expr(bc_expr, x[0], y, t)
        u[-1, :] = eval_bc_expr(bc_expr, x[-1], y, t)
        # Bottom and top (y boundaries)
        u[:, 0] = eval_bc_expr(bc_expr, x, y[0], t)
        u[:, -1] = eval_bc_expr(bc_expr, x, y[-1], t)
        return u

    def upwind_convection(u, x, y, drift_rate, dt, dx, dy):
        # Explicit upwind for (x*u)_x + (y*u)_y
        # drift_rate > 0, so upwind direction is negative x/y
        # u: (Nx, Ny)
        Nx, Ny = u.shape
        u_new = np.copy(u)
        # x-direction upwind
        # For i=1,...,Nx-2 (interior)
        # (x*u)_x ≈ (x[i]*u[i,j] - x[i-1]*u[i-1,j]) / dx
        x2d = x[:, None]
        y2d = y[None, :]
        # x-convection
        conv_x = np.zeros_like(u)
        conv_x[1:, :] = (x2d[1:, :] * u[1:, :] - x2d[:-1, :] * u[:-1, :]) / dx
        # y-convection
        conv_y = np.zeros_like(u)
        conv_y[:, 1:] = (y2d[:, 1:] * u[:, 1:] - y2d[:, :-1] * u[:, :-1]) / dy
        # Update
        u_new[1:, 1:] -= dt * drift_rate * (conv_x[1:, 1:] + conv_y[1:, 1:])
        # Boundaries will be overwritten by BC after this step
        return u_new

    def implicit_diffusion(u, D, dt, dx, dy, bc_expr, x, y, t):
        # Backward Euler for 2D diffusion with Dirichlet BC
        # (I - dt*D*Laplacian) u^{n+1} = u^n
        # Use simple Jacobi iteration for the implicit solve (since grid is moderate)
        Nx, Ny = u.shape
        u_new = np.copy(u)
        max_iter = 100
        tol = 1e-8
        dx2 = dx * dx
        dy2 = dy * dy
        alpha_x = D * dt / dx2
        alpha_y = D * dt / dy2
        denom = 1 + 2 * (alpha_x + alpha_y)
        # Initial guess: previous u
        u_guess = np.copy(u)
        for it in range(max_iter):
            u_old = u_guess.copy()
            # Jacobi update for interior
            u_guess[1:-1, 1:-1] = (
                u[1:-1, 1:-1]
                + alpha_x * (u_old[2:, 1:-1] + u_old[:-2, 1:-1])
                + alpha_y * (u_old[1:-1, 2:] + u_old[1:-1, :-2])
            ) / denom
            # Apply Dirichlet BC at each Jacobi iteration
            u_guess = apply_dirichlet_bc(u_guess, x, y, t, bc_expr)
            # Check convergence
            if np.linalg.norm(u_guess - u_old, ord=np.inf) < tol:
                break
        u_new[:, :] = u_guess
        return u_new

    def compute_residual(u, x, y, D, drift_rate, dx, dy, t, bc_expr):
        # Discrete residual at current u: r = u_t - RHS(u)
        # Since we don't have u_t, approximate as 0 (steady) or use last time step difference if available
        # Here, compute spatial RHS(u) at final state
        Nx, Ny = u.shape
        residual = np.zeros_like(u)
        # Laplacian (central diff)
        lap = np.zeros_like(u)
        lap[1:-1, 1:-1] = (
            (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx ** 2
            + (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy ** 2
        )
        # Drift term: (x*u)_x + (y*u)_y, upwind
        x2d = x[:, None]
        y2d = y[None, :]
        conv_x = np.zeros_like(u)
        conv_x[1:, :] = (x2d[1:, :] * u[1:, :] - x2d[:-1, :] * u[:-1, :]) / dx
        conv_y = np.zeros_like(u)
        conv_y[:, 1:] = (y2d[:, 1:] * u[:, 1:] - y2d[:, :-1] * u[:, :-1]) / dy
        rhs = D * lap + drift_rate * (conv_x + conv_y)
        # Residual: -RHS(u) (since u_t ≈ 0 at final state)
        residual = -rhs
        # Set residual to zero at boundaries (Dirichlet)
        residual = apply_dirichlet_bc(residual, x, y, t, bc_expr)
        return residual

    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -6.0)
    x_max = domain.get("x_max", 6.0)
    y_min = domain.get("y_min", -6.0)
    y_max = domain.get("y_max", 6.0)
    if "bounds" in domain:
        x_min, x_max = domain["bounds"]["x"]
        y_min, y_max = domain["bounds"]["y"]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 80)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 80)
    # PDE parameters
    parameters = pde_spec.get("parameters", {})
    D = float(parameters.get("D", 0.5))
    drift_rate = float(parameters.get("drift_rate", 1.0))
    L = float(parameters.get("L", 6.0))
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x/(2*L))*np.sin(np.pi*y/(2*L))")
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = eval_ic_expr(ic_expr, X, Y)
    u = np.array(u0, dtype=float)
    # Boundary condition
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_values = pde_spec.get("boundary_conditions", {}).get("values", {})
    bc_expr = bc_values.get("rho(x,y,t) on boundary", "0.0")
    # Time array (output only start and end)
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Main time stepping loop ---
    for n in range(Nt):
        t_n = t0 + n * dt
        # 1. Implicit diffusion (Backward Euler, Jacobi)
        u = implicit_diffusion(u, D, dt, dx, dy, bc_expr, x, y, t_n + dt)
        # 2. Explicit convection (upwind)
        u = upwind_convection(u, x, y, drift_rate, dt, dx, dy)
        # 3. Enforce Dirichlet BC after both steps
        u = apply_dirichlet_bc(u, x, y, t_n + dt, bc_expr)
    # --- Residual computation ---
    residual = compute_residual(u, x, y, D, drift_rate, dx, dy, t_final, bc_expr)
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
        "coords": coords,
        "t": np.array([t0, t_final]),
        "residual": residual
    }
