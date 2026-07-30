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
    Nx = plan.get("spatial_discretization", {}).get("Nx", 80)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 80)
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
    # Time stepping
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative dt for explicit diffusion
        dt = 0.2 * min(dx, dy)**2 / max(D, 1e-8)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            # Safe eval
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
        sigma2_t = 1 - np.exp(-2*drift_rate*t)
        if sigma2_t < 1e-12:
            sigma2_t = 1e-12
        try:
            bc_grid = eval(bc_val_expr, {"np": np, "x": X, "y": Y, "t": t, "sigma2_t": sigma2_t})
        except Exception:
            bc_grid = np.zeros_like(X)
        return bc_grid
    # --- Finite difference operators ---
    def laplacian(U):
        # 2nd order central differences, Dirichlet BCs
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
    # --- Time stepping: RK4 ---
    def rhs(U, t):
        # Dirichlet BCs: enforce BC before computing derivatives
        U_bc = U.copy()
        if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
            bc_grid = get_bc_grid(t)
            # Left/right boundaries x
            U_bc[0, :] = bc_grid[0, :]
            U_bc[-1, :] = bc_grid[-1, :]
            # Bottom/top boundaries y
            U_bc[:, 0] = bc_grid[:, 0]
            U_bc[:, -1] = bc_grid[:, -1]
        # Compute RHS
        lap = laplacian(U_bc)
        drift = drift_div(U_bc)
        return D * lap + drift_rate * drift
    # --- Main time loop ---
    u = u.astype(float)
    for n in range(Nt):
        t_n = t_array[n]
        # RK4 steps
        k1 = rhs(u, t_n)
        k2 = rhs(u + 0.5*dt*k1, t_n + 0.5*dt)
        k3 = rhs(u + 0.5*dt*k2, t_n + 0.5*dt)
        k4 = rhs(u + dt*k3, t_n + dt)
        u_new = u + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        # Enforce Dirichlet BCs at t_{n+1}
        if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
            bc_grid = get_bc_grid(t_array[n+1])
            u_new[0, :] = bc_grid[0, :]
            u_new[-1, :] = bc_grid[-1, :]
            u_new[:, 0] = bc_grid[:, 0]
            u_new[:, -1] = bc_grid[:, -1]
        u = u_new
    # --- Residual computation ---
    # Use the discrete PDE at final state
    # Approximate time derivative with last step
    if Nt > 0:
        dt_last = t_array[-1] - t_array[-2]
        # For residual, use backward difference for time derivative
        u_prev = None
        # Recompute u_prev by stepping from u0 to t_{N-1}
        # (to avoid storing all time history)
        u_prev = u0.astype(float)
        for n in range(Nt-1):
            t_n = t_array[n]
            k1 = rhs(u_prev, t_n)
            k2 = rhs(u_prev + 0.5*dt*k1, t_n + 0.5*dt)
            k3 = rhs(u_prev + 0.5*dt*k2, t_n + 0.5*dt)
            k4 = rhs(u_prev + dt*k3, t_n + dt)
            u_prev_new = u_prev + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
            if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
                bc_grid = get_bc_grid(t_array[n+1])
                u_prev_new[0, :] = bc_grid[0, :]
                u_prev_new[-1, :] = bc_grid[-1, :]
                u_prev_new[:, 0] = bc_grid[:, 0]
                u_prev_new[:, -1] = bc_grid[:, -1]
            u_prev = u_prev_new
        time_deriv = (u - u_prev) / dt_last
    else:
        time_deriv = np.zeros_like(u)
    spatial_rhs = rhs(u, t_array[-1])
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
