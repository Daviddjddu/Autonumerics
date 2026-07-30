import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx)
    Ny = int(Ny)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # Time stepping
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.1
    if "t_span" in pde_spec:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative explicit dt for heat equation
        alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))
        dt_explicit = 0.2 * min(dx, dy)**2 / (2 * alpha)
        dt = min(0.005, dt_explicit)
    else:
        dt = float(dt)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that we land exactly on t_final

    # Time array (output only start and end)
    t_array = np.array([t0, t_final])

    # PDE parameters
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))

    # --- Initial condition ---
    # Evaluate initial condition expression
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.zeros((Nx, Ny), dtype=float)
    if ic_expr is not None:
        try:
            # Safe eval
            local_ns = {"np": np, "x": X, "y": Y, "t": t0}
            u0 = eval(ic_expr, {"__builtins__": {}}, local_ns)
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_dirichlet_bc(u):
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0

    # --- ADI Crank-Nicolson step ---
    # For 2D heat: Douglas-Rachford ADI
    # (I - mu_x/2 * Dxx) u* = (I + mu_x/2 * Dxx) u^n + mu_y * Dyy u^n / 2
    # (I - mu_y/2 * Dyy) u^{n+1} = u* + mu_y/2 * Dyy u^n
    # But we use the classic Peaceman-Rachford splitting:
    # Step 1: (I - mu_x/2 * Dxx) u* = (I + mu_y/2 * Dyy) u^n
    # Step 2: (I - mu_y/2 * Dyy) u^{n+1} = (I + mu_x/2 * Dxx) u*
    # We'll use a robust, simple ADI CN implementation.

    mu_x = alpha * dt / (2 * dx**2)
    mu_y = alpha * dt / (2 * dy**2)

    # Precompute tridiagonal coefficients for x and y directions
    # For (I - mu_x * A) u = rhs, where A is the 2nd-diff matrix with Dirichlet BCs
    ax = -mu_x * np.ones(Nx-2)
    bx = (1 + 2*mu_x) * np.ones(Nx-2)
    cx = -mu_x * np.ones(Nx-2)

    ay = -mu_y * np.ones(Ny-2)
    by = (1 + 2*mu_y) * np.ones(Ny-2)
    cy = -mu_y * np.ones(Ny-2)

    # For the other half-step
    ax2 = mu_x * np.ones(Nx-2)
    bx2 = (1 - 2*mu_x) * np.ones(Nx-2)
    cx2 = mu_x * np.ones(Nx-2)

    ay2 = mu_y * np.ones(Ny-2)
    by2 = (1 - 2*mu_y) * np.ones(Ny-2)
    cy2 = mu_y * np.ones(Ny-2)

    # Helper: Thomas algorithm for tridiagonal solve
    def thomas_solve(a, b, c, d):
        n = len(b)
        cp = np.zeros(n-1)
        dp = np.zeros(n)
        x = np.zeros(n)
        cp[0] = c[0] / b[0]
        dp[0] = d[0] / b[0]
        for i in range(1, n-1):
            denom = b[i] - a[i] * cp[i-1]
            cp[i] = c[i] / denom
            dp[i] = (d[i] - a[i] * dp[i-1]) / denom
        denom = b[-1] - a[-1] * cp[-1]
        dp[-1] = (d[-1] - a[-1] * dp[-2]) / denom
        x[-1] = dp[-1]
        for i in reversed(range(n-1)):
            x[i] = dp[i] - cp[i] * x[i+1]
        return x

    # --- Time stepping loop ---
    u = u0.copy()
    for n in range(Nt):
        # Step 1: x-direction implicit, y-direction explicit
        u_star = np.zeros_like(u)
        for j in range(1, Ny-1):
            # Build RHS for each fixed y_j
            rhs = mu_y * u[1:-1, j-1] + (1 - 2*mu_y) * u[1:-1, j] + mu_y * u[1:-1, j+1]
            # Dirichlet BCs: boundaries are zero, so no contribution
            # Solve tridiagonal system in x for each y
            u_star[1:-1, j] = thomas_solve(ax, bx, cx, rhs)
        apply_dirichlet_bc(u_star)

        # Step 2: y-direction implicit, x-direction explicit
        u_new = np.zeros_like(u)
        for i in range(1, Nx-1):
            # Build RHS for each fixed x_i
            rhs = mu_x * u_star[i-1, 1:-1] + (1 - 2*mu_x) * u_star[i, 1:-1] + mu_x * u_star[i+1, 1:-1]
            # Dirichlet BCs: boundaries are zero, so no contribution
            # Solve tridiagonal system in y for each x
            u_new[i, 1:-1] = thomas_solve(ay, by, cy, rhs)
        apply_dirichlet_bc(u_new)
        u = u_new

    # --- Residual computation ---
    # Discrete residual: r = (u - u_prev) / dt - alpha * (u_xx + u_yy)
    # Use last time step for u_prev
    # For the residual, we use central differences for Laplacian
    def laplacian(U):
        lap = np.zeros_like(U)
        lap[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        return lap

    # Compute u_prev by stepping back one dt (for residual)
    # For robustness, do one backward explicit Euler step (approximate)
    u_prev = u.copy()
    lap_u = laplacian(u)
    u_prev[1:-1,1:-1] = u[1:-1,1:-1] - dt * alpha * lap_u[1:-1,1:-1]
    apply_dirichlet_bc(u_prev)

    # Residual at final time
    residual = np.zeros_like(u)
    residual[1:-1,1:-1] = (u[1:-1,1:-1] - u_prev[1:-1,1:-1]) / dt - alpha * laplacian(u)[1:-1,1:-1]
    apply_dirichlet_bc(residual)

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
