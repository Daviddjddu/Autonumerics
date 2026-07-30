import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -6.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 6.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -6.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 6.0)
    L = pde_spec.get("parameters", {}).get("L", 6.0)
    # Grid
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 20))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 20))
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # PDE parameters
    D = float(pde_spec.get("parameters", {}).get("D", 0.5))
    drift_rate = float(pde_spec.get("parameters", {}).get("drift_rate", 1.0))
    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    # Use plan grid spacing if provided and consistent
    dx_plan = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_spacing_x", dx)
    dy_plan = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("grid_spacing_y", dy)
    if abs(dx_plan - dx) < 1e-8:
        dx = dx_plan
    if abs(dy_plan - dy) < 1e-8:
        dy = dy_plan
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Time stepping: choose dt for stability ---
    # Explicit FD for 2D diffusion: dt <= 0.24 * min(dx,dy)^2 / D (very conservative)
    dt_diff = 0.24 * min(dx, dy)**2 / max(D, 1e-12)
    # Drift term is first order, but diffusion dominates stability
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_diff)
    else:
        dt = dt_diff
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0})
        except Exception:
            u0 = np.exp(-(X**2 + Y**2)/2) / (2*np.pi)
    else:
        u0 = np.exp(-(X**2 + Y**2)/2) / (2*np.pi)
    u = np.array(u0, dtype=float)
    # --- Boundary condition ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_val_expr = None
    bc_values = pde_spec.get("boundary_conditions", {}).get("values", {})
    for k in bc_values:
        if "rho" in k or "u" in k:
            bc_val_expr = bc_values[k]
            break
    # Helper for BC at time t
    def get_bc_grid(t):
        # The analytic BC expression may depend on sigma2_t
        # For OU process, sigma2_t = 1 - exp(-2*drift_rate*t)
        exp_arg = -2*drift_rate*t
        # Avoid underflow in exp
        if exp_arg < -30:
            exp_val = 0.0
        else:
            exp_val = np.exp(exp_arg)
        sigma2_t = 1 - exp_val
        if sigma2_t < 1e-12:
            sigma2_t = 1e-12
        try:
            bc_grid = eval(bc_val_expr, {"np": np, "x": X, "y": Y, "t": t, "sigma2_t": sigma2_t})
        except Exception:
            bc_grid = np.zeros_like(X)
        return bc_grid
    # --- Finite difference operators ---
    def laplacian(U):
        lap = np.zeros_like(U)
        # x-direction
        lap[1:-1, :] += (U[2:, :] - 2*U[1:-1, :] + U[:-2, :]) / dx**2
        # y-direction
        lap[:, 1:-1] += (U[:, 2:] - 2*U[:, 1:-1] + U[:, :-2]) / dy**2
        return lap
    def drift_div(U):
        # Compute ∇·([x,y] U) = ∂_x(x U) + ∂_y(y U)
        div = np.zeros_like(U)
        # ∂_x(x U)
        xU = X * U
        div[1:-1, :] += (xU[2:, :] - xU[:-2, :]) / (2*dx)
        # ∂_y(y U)
        yU = Y * U
        div[:, 1:-1] += (yU[:, 2:] - yU[:, :-2]) / (2*dy)
        return div
    # --- Time stepping: Forward Euler (robust fallback for stability) ---
    # If dt is still too large, reduce further for safety
    dt_cfl = 0.24 * min(dx, dy)**2 / max(D, 1e-12)
    # Add extra safety for drift (first order): dt <= 0.5 * min(dx,dy) / max(|drift_rate * x|, |drift_rate * y|)
    drift_max = drift_rate * max(abs(x_min), abs(x_max), abs(y_min), abs(y_max), 1.0)
    if drift_max > 1e-12:
        dt_drift = 0.5 * min(dx, dy) / drift_max
        dt_cfl = min(dt_cfl, dt_drift)
    # Reduce dt further for robustness
    dt_cfl = dt_cfl * 0.5
    if dt > dt_cfl:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
        t_array = np.linspace(t0, t_final, Nt+1)
    # Main time stepping loop (Forward Euler, robust)
    u = u.astype(float)
    for n in range(Nt):
        t_n = t_array[n]
        # Dirichlet BCs: enforce BC before computing derivatives
        if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
            bc_grid = get_bc_grid(t_n)
            u[0, :] = bc_grid[0, :]
            u[-1, :] = bc_grid[-1, :]
            u[:, 0] = bc_grid[:, 0]
            u[:, -1] = bc_grid[:, -1]
        # Compute RHS
        lap = laplacian(u)
        drift = drift_div(u)
        rhs = D * lap + drift_rate * drift
        u_new = u + dt * rhs
        # Enforce Dirichlet BCs at t_{n+1}
        if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
            bc_grid = get_bc_grid(t_array[n+1])
            u_new[0, :] = bc_grid[0, :]
            u_new[-1, :] = bc_grid[-1, :]
            u_new[:, 0] = bc_grid[:, 0]
            u_new[:, -1] = bc_grid[:, -1]
        # Prevent negative densities (density must be >= 0)
        u_new = np.maximum(u_new, 0.0)
        u = u_new
    # --- Residual computation ---
    # Use the discrete PDE at final state
    # Approximate time derivative with last step
    if Nt > 0:
        dt_last = t_array[-1] - t_array[-2]
        # Recompute u_prev by stepping from u0 to t_{N-1}
        u_prev = np.array(u0, dtype=float)
        for n in range(Nt-1):
            t_n = t_array[n]
            if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
                bc_grid = get_bc_grid(t_n)
                u_prev[0, :] = bc_grid[0, :]
                u_prev[-1, :] = bc_grid[-1, :]
                u_prev[:, 0] = bc_grid[:, 0]
                u_prev[:, -1] = bc_grid[:, -1]
            lap = laplacian(u_prev)
            drift = drift_div(u_prev)
            rhs = D * lap + drift_rate * drift
            u_prev_new = u_prev + dt * rhs
            if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
                bc_grid = get_bc_grid(t_array[n+1])
                u_prev_new[0, :] = bc_grid[0, :]
                u_prev_new[-1, :] = bc_grid[-1, :]
                u_prev_new[:, 0] = bc_grid[:, 0]
                u_prev_new[:, -1] = bc_grid[:, -1]
            u_prev_new = np.maximum(u_prev_new, 0.0)
            u_prev = u_prev_new
        time_deriv = (u - u_prev) / dt_last
    else:
        time_deriv = np.zeros_like(u)
    # Compute spatial RHS at final state
    if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
        bc_grid = get_bc_grid(t_array[-1])
        u_bc = u.copy()
        u_bc[0, :] = bc_grid[0, :]
        u_bc[-1, :] = bc_grid[-1, :]
        u_bc[:, 0] = bc_grid[:, 0]
        u_bc[:, -1] = bc_grid[:, -1]
    else:
        u_bc = u
    lap = laplacian(u_bc)
    drift = drift_div(u_bc)
    spatial_rhs = D * lap + drift_rate * drift
    residual = time_deriv - spatial_rhs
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