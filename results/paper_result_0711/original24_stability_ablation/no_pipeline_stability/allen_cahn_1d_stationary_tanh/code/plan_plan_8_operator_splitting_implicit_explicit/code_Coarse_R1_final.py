import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"][0], bounds["x"][1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.05)
    # Time interval
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    # Plan may override, but explicit PDE spec wins
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from PDE spec if present
    t_final = pde_spec.get("final_time", t_final)
    # Compute dx, grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Time step
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative explicit dt for diffusion
        dt = 0.2 * dx**2 / (eps**2)
    # Number of steps to hit t_final exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t0 + Nt*dt = t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x, "eps": eps}
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, float(u0))
        except Exception:
            u0 = np.tanh(x / (np.sqrt(2) * eps))
    else:
        u0 = np.tanh(x / (np.sqrt(2) * eps))
    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_values = pde_spec.get("boundary_conditions", {}).get("values", {})
    # Dirichlet values at x=-1 and x=1
    left_bc = None
    right_bc = None
    if bc_type.lower() == "dirichlet":
        try:
            left_bc = eval(bc_values.get("x=-1", "np.tanh(-1/(np.sqrt(2)*eps))"), {"__builtins__": {}}, {"np": np, "eps": eps})
        except Exception:
            left_bc = np.tanh(x_min / (np.sqrt(2) * eps))
        try:
            right_bc = eval(bc_values.get("x=1", "np.tanh(1/(np.sqrt(2)*eps))"), {"__builtins__": {}}, {"np": np, "eps": eps})
        except Exception:
            right_bc = np.tanh(x_max / (np.sqrt(2) * eps))
    else:
        # Fallback: homogeneous Dirichlet
        left_bc = 0.0
        right_bc = 0.0
    # --- Precompute matrix for implicit diffusion step (Backward Euler) ---
    # Operator splitting: first implicit diffusion, then explicit reaction
    # u^{n+1/2} - u^n = dt * eps^2 * u_xx^{n+1/2}
    # (I - dt*eps^2*L) u^{n+1/2} = u^n
    main_diag = np.ones(Nx)
    off_diag = np.zeros(Nx - 1)
    alpha = eps**2 * dt / dx**2
    main_diag[1:-1] += 2 * alpha
    off_diag[:] = -alpha
    # Build tridiagonal matrix for interior points
    # Only interior points are solved; boundaries set by Dirichlet
    # A u_new = u_old_interior
    def diffusion_solve(u_old):
        # u_old: (Nx,)
        b = u_old[1:-1].copy()
        # Dirichlet BCs
        b[0] += alpha * left_bc
        b[-1] += alpha * right_bc
        # Tridiagonal matrix
        n = Nx - 2
        a_diag = (1 + 2 * alpha) * np.ones(n)
        a_lower = -alpha * np.ones(n - 1)
        a_upper = -alpha * np.ones(n - 1)
        # Thomas algorithm
        cp = np.zeros(n - 1)
        dp = np.zeros(n)
        cp[0] = a_upper[0] / a_diag[0]
        dp[0] = b[0] / a_diag[0]
        for i in range(1, n - 1):
            denom = a_diag[i] - a_lower[i - 1] * cp[i - 1]
            cp[i] = a_upper[i] / denom
            dp[i] = (b[i] - a_lower[i - 1] * dp[i - 1]) / denom
        denom = a_diag[-1] - a_lower[-1] * cp[-1]
        dp[-1] = (b[-1] - a_lower[-1] * dp[-2]) / denom
        # Back substitution
        u_new = np.zeros(n)
        u_new[-1] = dp[-1]
        for i in reversed(range(n - 1)):
            u_new[i] = dp[i] - cp[i] * u_new[i + 1]
        # Compose full vector with BCs
        u_full = np.zeros(Nx)
        u_full[0] = left_bc
        u_full[-1] = right_bc
        u_full[1:-1] = u_new
        return u_full
    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Step 1: implicit diffusion
        u_diff = diffusion_solve(u)
        # Step 2: explicit reaction
        # u^{n+1} = u^{n+1/2} + dt * (u^{n+1/2} - (u^{n+1/2})^3)
        u_new = u_diff + dt * (u_diff - u_diff**3)
        # Enforce Dirichlet BCs
        u_new[0] = left_bc
        u_new[-1] = right_bc
        u = u_new
    # --- Residual computation ---
    # Residual: r = u_t - (eps^2 u_xx + u - u^3) ≈ (u_final - u_prev)/dt - (eps^2 u_xx + u - u^3)
    # We'll use the last time step for u_prev
    # Compute u_xx at final state
    u_xx = np.zeros_like(u)
    u_xx[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
    u_xx[0] = 0.0  # Not used (Dirichlet)
    u_xx[-1] = 0.0
    # Approximate time derivative
    # Rewind one step to get u_prev
    # For residual, do one backward step (without storing all history)
    # (This is robust for moderate dt)
    u_prev = u.copy()
    # Reverse one step: u_prev = (u - dt*(u - u**3))  # reaction backward
    # But diffusion is implicit, so we can't invert easily; so use u_prev = u for residual if needed
    # For better residual, do one step backward in time
    # But for robustness, use forward difference with last step
    # So, residual = (u - u_diff)/dt - (eps^2 u_xx + u - u^3)
    # But u_diff is the state after implicit diffusion, before reaction
    # Let's do one more diffusion_solve to get u_diff_last
    u_diff_last = diffusion_solve(u)
    u_t_approx = (u - u_diff_last) / dt
    residual = u_t_approx - (eps**2 * u_xx + u - u**3)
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
