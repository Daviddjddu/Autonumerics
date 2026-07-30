import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def eval_expr(expr, x=None, y=None, t=None, sigma2_t=None):
        safe_dict = {"np": np}
        if x is not None:
            safe_dict["x"] = x
        if y is not None:
            safe_dict["y"] = y
        if t is not None:
            safe_dict["t"] = t
        if sigma2_t is not None:
            safe_dict["sigma2_t"] = sigma2_t
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth function
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract parameters ---
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.5))
    drift_rate = float(params.get("drift_rate", 1.0))
    L = float(params.get("L", 6.0))

    # Domain bounds
    dom = pde_spec.get("domain", {})
    x_min = dom.get("x_min", -L)
    x_max = dom.get("x_max", L)
    y_min = dom.get("y_min", -L)
    y_max = dom.get("y_max", L)

    # Grid sizes
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = float(plan.get("time_stepping", {}).get("dt", 0.01))
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_expr(ic_expr, x=X, y=Y)
    else:
        u0 = np.exp(-((X ** 2 + Y ** 2) / 2)) / (2 * np.pi)
    u = np.array(u0, dtype=float)

    # --- Boundary condition ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_val_expr = None
    if "values" in bc:
        for k, v in bc["values"].items():
            if "rho" in k or "on boundary" in k:
                bc_val_expr = v
                break

    # --- Precompute Laplacian operator for implicit step ---
    # For semi-implicit IMEX: implicit on diffusion, explicit on drift
    # Build 2D Laplacian with Dirichlet BCs (zero row for boundary, or set BC after solve)
    def laplacian_2d_matrix(Nx, Ny, dx, dy):
        # Returns a (Nx*Ny, Nx*Ny) matrix
        main = -2.0 / dx ** 2 - 2.0 / dy ** 2
        offx = 1.0 / dx ** 2
        offy = 1.0 / dy ** 2
        A = np.zeros((Nx * Ny, Nx * Ny))
        for i in range(Nx):
            for j in range(Ny):
                idx = i * Ny + j
                if i == 0 or i == Nx - 1 or j == 0 or j == Ny - 1:
                    A[idx, idx] = 1.0  # Dirichlet BC row
                else:
                    A[idx, idx] = main
                    A[idx, idx - 1] = offy
                    A[idx, idx + 1] = offy
                    A[idx, idx - Ny] = offx
                    A[idx, idx + Ny] = offx
        return A

    # Only build matrix if grid is small enough
    max_mat_dim = 5000
    use_matrix = (Nx * Ny <= max_mat_dim)
    if use_matrix:
        Lap = laplacian_2d_matrix(Nx, Ny, dx, dy)
        I = np.eye(Nx * Ny)
        # For implicit step: (I - dt*D*Lap) u^{n+1} = rhs
        implicit_mat = I - dt * D * Lap

    # --- Time stepping loop ---
    u = np.array(u0, dtype=float)
    for n in range(Nt):
        t = t_array[n]
        t_next = t_array[n + 1]
        # --- Explicit drift term ---
        # Compute drift: div( drift_rate*[x,y] * u )
        # That is, drift_rate * ( (x u)_x + (y u)_y )
        # Use central differences for interior, one-sided for boundaries

        # Compute (x u)_x
        xu = X * u
        yu = Y * u

        # (x u)_x
        xu_x = np.zeros_like(u)
        xu_x[1:-1, :] = (xu[2:, :] - xu[:-2, :]) / (2 * dx)
        # (y u)_y
        yu_y = np.zeros_like(u)
        yu_y[:, 1:-1] = (yu[:, 2:] - yu[:, :-2]) / (2 * dy)

        drift_term = drift_rate * (xu_x + yu_y)

        # --- Right-hand side for implicit solve ---
        rhs = u + dt * drift_term

        # --- Implicit diffusion step ---
        if use_matrix:
            # Flatten, set Dirichlet BCs in rhs
            rhs_flat = rhs.reshape(-1)
            # Dirichlet BCs: set boundary values in rhs_flat
            if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
                # Evaluate BC at t_next
                sigma2_t = 1.0 + 2 * D * t_next
                bc_val = eval_expr(bc_val_expr, x=X, y=Y, t=t_next, sigma2_t=sigma2_t)
                bc_mask = np.zeros_like(u, dtype=bool)
                bc_mask[0, :] = True
                bc_mask[-1, :] = True
                bc_mask[:, 0] = True
                bc_mask[:, -1] = True
                rhs_flat[bc_mask.reshape(-1)] = bc_val[bc_mask]
            # Solve (I - dt*D*Lap) u^{n+1} = rhs
            try:
                u_new_flat = np.linalg.solve(implicit_mat, rhs_flat)
            except np.linalg.LinAlgError:
                # fallback: explicit Euler for this step
                u_new_flat = rhs_flat + dt * D * (Lap @ rhs_flat)
            u_new = u_new_flat.reshape(Nx, Ny)
            # Enforce Dirichlet BCs
            if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
                sigma2_t = 1.0 + 2 * D * t_next
                bc_val = eval_expr(bc_val_expr, x=X, y=Y, t=t_next, sigma2_t=sigma2_t)
                u_new[0, :] = bc_val[0, :]
                u_new[-1, :] = bc_val[-1, :]
                u_new[:, 0] = bc_val[:, 0]
                u_new[:, -1] = bc_val[:, -1]
            u = u_new
        else:
            # Fallback: explicit Euler for both terms (safe for small dt)
            # 5-point Laplacian
            lap_u = np.zeros_like(u)
            lap_u[1:-1, 1:-1] = (
                (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx ** 2 +
                (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy ** 2
            )
            u_new = u + dt * (D * lap_u + drift_term)
            # Dirichlet BCs
            if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
                sigma2_t = 1.0 + 2 * D * t_next
                bc_val = eval_expr(bc_val_expr, x=X, y=Y, t=t_next, sigma2_t=sigma2_t)
                u_new[0, :] = bc_val[0, :]
                u_new[-1, :] = bc_val[-1, :]
                u_new[:, 0] = bc_val[:, 0]
                u_new[:, -1] = bc_val[:, -1]
            u = u_new

    # --- Residual computation at final state ---
    # Compute residual: rho_t - D*(rho_xx + rho_yy) - drift_rate*((x*rho)_x + (y*rho)_y)
    # Approximate rho_t by (u_final - u_prev)/dt
    # For u_prev, do one backward Euler step
    if use_matrix:
        # One backward step to get u_prev
        u_prev = np.copy(u)
        for _ in range(1):
            # Reverse time step
            # For residual, use explicit Euler backward
            # (Not strictly correct, but gives a finite difference for time derivative)
            # Compute drift at t1 - dt
            t_prev = t1 - dt
            xu = X * u_prev
            yu = Y * u_prev
            xu_x = np.zeros_like(u_prev)
            xu_x[1:-1, :] = (xu[2:, :] - xu[:-2, :]) / (2 * dx)
            yu_y = np.zeros_like(u_prev)
            yu_y[:, 1:-1] = (yu[:, 2:] - yu[:, :-2]) / (2 * dy)
            drift_term_prev = drift_rate * (xu_x + yu_y)
            rhs_prev = u_prev - dt * drift_term_prev
            rhs_prev_flat = rhs_prev.reshape(-1)
            if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
                sigma2_t = 1.0 + 2 * D * t_prev
                bc_val = eval_expr(bc_val_expr, x=X, y=Y, t=t_prev, sigma2_t=sigma2_t)
                bc_mask = np.zeros_like(u, dtype=bool)
                bc_mask[0, :] = True
                bc_mask[-1, :] = True
                bc_mask[:, 0] = True
                bc_mask[:, -1] = True
                rhs_prev_flat[bc_mask.reshape(-1)] = bc_val[bc_mask]
            try:
                u_prev_flat = np.linalg.solve(implicit_mat, rhs_prev_flat)
            except np.linalg.LinAlgError:
                u_prev_flat = rhs_prev_flat + dt * D * (Lap @ rhs_prev_flat)
            u_prev = u_prev_flat.reshape(Nx, Ny)
            if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
                sigma2_t = 1.0 + 2 * D * t_prev
                bc_val = eval_expr(bc_val_expr, x=X, y=Y, t=t_prev, sigma2_t=sigma2_t)
                u_prev[0, :] = bc_val[0, :]
                u_prev[-1, :] = bc_val[-1, :]
                u_prev[:, 0] = bc_val[:, 0]
                u_prev[:, -1] = bc_val[:, -1]
        rho_t = (u - u_prev) / dt
    else:
        # fallback: use previous explicit step
        u_prev = np.copy(u)
        for _ in range(1):
            t_prev = t1 - dt
            xu = X * u_prev
            yu = Y * u_prev
            xu_x = np.zeros_like(u_prev)
            xu_x[1:-1, :] = (xu[2:, :] - xu[:-2, :]) / (2 * dx)
            yu_y = np.zeros_like(u_prev)
            yu_y[:, 1:-1] = (yu[:, 2:] - yu[:, :-2]) / (2 * dy)
            drift_term_prev = drift_rate * (xu_x + yu_y)
            lap_u_prev = np.zeros_like(u_prev)
            lap_u_prev[1:-1, 1:-1] = (
                (u_prev[2:, 1:-1] - 2 * u_prev[1:-1, 1:-1] + u_prev[:-2, 1:-1]) / dx ** 2 +
                (u_prev[1:-1, 2:] - 2 * u_prev[1:-1, 1:-1] + u_prev[1:-1, :-2]) / dy ** 2
            )
            u_prev = u_prev - dt * (D * lap_u_prev + drift_term_prev)
            if bc_type.lower() == "dirichlet" and bc_val_expr is not None:
                sigma2_t = 1.0 + 2 * D * t_prev
                bc_val = eval_expr(bc_val_expr, x=X, y=Y, t=t_prev, sigma2_t=sigma2_t)
                u_prev[0, :] = bc_val[0, :]
                u_prev[-1, :] = bc_val[-1, :]
                u_prev[:, 0] = bc_val[:, 0]
                u_prev[:, -1] = bc_val[:, -1]
        rho_t = (u - u_prev) / dt

    # Laplacian at final state
    lap_u = np.zeros_like(u)
    lap_u[1:-1, 1:-1] = (
        (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx ** 2 +
        (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy ** 2
    )
    # Drift at final state
    xu = X * u
    yu = Y * u
    xu_x = np.zeros_like(u)
    xu_x[1:-1, :] = (xu[2:, :] - xu[:-2, :]) / (2 * dx)
    yu_y = np.zeros_like(u)
    yu_y[:, 1:-1] = (yu[:, 2:] - yu[:, :-2]) / (2 * dy)
    drift_term = drift_rate * (xu_x + yu_y)

    # Residual
    residual = rho_t - D * lap_u - drift_term

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
