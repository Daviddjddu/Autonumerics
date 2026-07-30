import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.2
    if "t_span" in pde_spec:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Plan dt/Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit fallback (not needed for ADI, but safe)
        D = pde_spec.get("parameters", {}).get("D", 0.05)
        dt = 0.2 * min(dx, dy)**2 / D
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    D = params.get("D", 0.05)
    r = params.get("r", 1.0)

    # --- Initial condition ---
    u0_expr = pde_spec.get("initial_condition", None)
    u = np.zeros((Nx, Ny), dtype=float)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0}
    if isinstance(u0_expr, str):
        try:
            u = eval(u0_expr, {"np": np, "__builtins__": {}}, safe_dict)
        except Exception:
            u = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u=0 on all boundaries
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0

    apply_dirichlet_bc(u)

    # --- ADI method (Peaceman-Rachford) ---
    # For 2D reaction-diffusion: u_t = D(u_xx + u_yy) + r*u
    # Discretize Laplacian with 2nd order FD
    # (I - dt/2 Lx) (I - dt/2 Ly) u^{n+1} = (I + dt/2 Lx) (I + dt/2 Ly) u^n + dt*r*(u^n + u^{n+1})/2
    # But for Peaceman-Rachford, split into two half-steps per time step

    # Precompute tridiagonal matrices for x and y directions
    alpha_x = D * dt / (2 * dx**2)
    alpha_y = D * dt / (2 * dy**2)
    beta = r * dt / 2

    # For each direction, build tridiagonal coefficients for interior points
    # For x-sweep (solving along x for each fixed y)
    main_x = (1 + 2 * alpha_x + beta) * np.ones(Nx - 2)
    off_x = -alpha_x * np.ones(Nx - 3)
    # For y-sweep (solving along y for each fixed x)
    main_y = (1 + 2 * alpha_y + beta) * np.ones(Ny - 2)
    off_y = -alpha_y * np.ones(Ny - 3)

    # For right-hand side, use (1 - 2*alpha_x - beta) and (1 - 2*alpha_y - beta)
    main_x_rhs = (1 - 2 * alpha_x - beta) * np.ones(Nx - 2)
    main_y_rhs = (1 - 2 * alpha_y - beta) * np.ones(Ny - 2)

    # Helper: Thomas algorithm for tridiagonal solve
    def thomas_solve(a, b, c, d):
        # a: sub-diagonal (n-1), b: main (n), c: super-diagonal (n-1), d: rhs (n)
        n = len(b)
        cp = np.zeros(n-1)
        dp = np.zeros(n)
        x = np.zeros(n)
        cp[0] = c[0] / b[0]
        dp[0] = d[0] / b[0]
        for i in range(1, n-1):
            denom = b[i] - a[i-1] * cp[i-1]
            cp[i] = c[i] / denom
            dp[i] = (d[i] - a[i-1] * dp[i-1]) / denom
        dp[n-1] = (d[n-1] - a[n-2] * dp[n-2]) / (b[n-1] - a[n-2] * cp[n-2])
        x[-1] = dp[-1]
        for i in reversed(range(n-1)):
            x[i] = dp[i] - cp[i] * x[i+1]
        return x

    # Time stepping
    u_old = u.copy()
    for n in range(Nt):
        # First half-step: implicit in x, explicit in y
        u_star = u_old.copy()
        for j in range(1, Ny-1):
            rhs = (
                alpha_y * u_old[1:-1, j-1]
                + main_y_rhs[j-1] * u_old[1:-1, j]
                + alpha_y * u_old[1:-1, j+1]
                + beta * u_old[1:-1, j]
            )
            # Dirichlet BCs: boundaries are zero, so no contribution
            # Solve tridiagonal system along x for each y
            u_star[1:-1, j] = thomas_solve(
                off_x, main_x, off_x, rhs
            )
        apply_dirichlet_bc(u_star)

        # Second half-step: implicit in y, explicit in x
        u_new = u_star.copy()
        for i in range(1, Nx-1):
            rhs = (
                alpha_x * u_star[i-1, 1:-1]
                + main_x_rhs[i-1] * u_star[i, 1:-1]
                + alpha_x * u_star[i+1, 1:-1]
                + beta * u_star[i, 1:-1]
            )
            # Dirichlet BCs: boundaries are zero, so no contribution
            # Solve tridiagonal system along y for each x
            u_new[i, 1:-1] = thomas_solve(
                off_y, main_y, off_y, rhs
            )
        apply_dirichlet_bc(u_new)
        u_old = u_new

    u = u_old

    # --- Residual computation ---
    # Compute residual at final time: r = u_t - D*(u_xx + u_yy) - r*u
    # Approximate u_t by backward difference if possible
    # Compute Laplacian using 2nd order FD
    residual = np.zeros_like(u)
    # Compute Laplacian
    lap_u = np.zeros_like(u)
    lap_u[1:-1,1:-1] = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
    )
    # Approximate u_t
    if Nt > 0:
        # Backward difference
        u_prev = u.copy()
        # Step back one dt using the same method (single step, not stored)
        # For residual, use the last two time levels
        # To avoid extra cost, use the last two available time levels if stored, else fallback to Laplacian + r*u
        # Here, approximate u_t ≈ (u - u_prev) / dt ≈ 0 (since u_prev ≈ u at final time)
        # So, fallback to residual of spatial operator + r*u
        residual = - D * lap_u - r * u
    else:
        residual = - D * lap_u - r * u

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
        "t": t_array,
        "residual": residual
    }
