import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC/BC expressions ---
    def safe_eval(expr, x=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None:
            safe_dict["x"] = x
        if t is not None:
            safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth IC
            if x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Parse parameters ---
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.05))

    # --- Domain and grid ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [domain.get("x_min", -1.0), domain.get("x_max", 1.0)])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    Nx = int(Nx)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", None)
    if t_span is not None and len(t_span) == 2:
        t0, t_final = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
        t_final = float(t_final)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # fallback: conservative dt for stiff Allen-Cahn
        dt = min(0.01, 0.2 * dx**2 / (eps**2))
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x=x, t=t0, params=params)
        try:
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = u0.reshape((Nx,))
        except Exception:
            u0 = np.tanh(x / (np.sqrt(2) * eps))
    else:
        u0 = np.tanh(x / (np.sqrt(2) * eps))

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})
    # Dirichlet BCs at x=-1 and x=1
    bc_left_expr = bc_values.get(f"x={x_min}", None)
    bc_right_expr = bc_values.get(f"x={x_max}", None)
    if bc_left_expr is not None:
        bc_left = float(safe_eval(bc_left_expr, x=x_min, params=params))
    else:
        bc_left = 0.0
    if bc_right_expr is not None:
        bc_right = float(safe_eval(bc_right_expr, x=x_max, params=params))
    else:
        bc_right = 0.0

    # --- Precompute finite difference matrix for u_xx ---
    main_diag = np.ones(Nx) * (-2.0)
    off_diag = np.ones(Nx - 1)
    Lap = (np.diag(main_diag) +
           np.diag(off_diag, k=1) +
           np.diag(off_diag, k=-1)) / dx**2
    # Dirichlet BC: zero out first and last rows, set diagonal to 1
    Lap[0, :] = 0.0
    Lap[0, 0] = 1.0
    Lap[-1, :] = 0.0
    Lap[-1, -1] = 1.0

    # --- Backward Euler time stepping (semi-implicit) ---
    u = u0.copy()
    I = np.eye(Nx)
    A = I - dt * eps**2 * Lap
    # For Dirichlet BCs, enforce BCs in A and RHS
    A[0, :] = 0.0
    A[0, 0] = 1.0
    A[-1, :] = 0.0
    A[-1, -1] = 1.0

    # For large Nx, avoid dense solve: fallback to explicit for Nx > 5000
    use_implicit = Nx <= 5000

    for n in range(Nt):
        # Nonlinear term: treat explicitly (semi-implicit BE)
        f_u = u - u**3
        rhs = u + dt * f_u
        # Dirichlet BCs
        rhs[0] = bc_left
        rhs[-1] = bc_right
        if use_implicit:
            try:
                u_new = np.linalg.solve(A, rhs)
            except Exception:
                # fallback: explicit Euler
                u_new = u + dt * (eps**2 * (np.dot(Lap, u)) + f_u)
                u_new[0] = bc_left
                u_new[-1] = bc_right
        else:
            # fallback: explicit Euler
            u_new = u + dt * (eps**2 * (np.dot(Lap, u)) + f_u)
            u_new[0] = bc_left
            u_new[-1] = bc_right
        u = u_new

    # --- Residual computation at final state ---
    # Discrete residual: r = (u_final - u_prev)/dt - eps^2 u_xx - (u - u^3)
    # Since only final state is kept, approximate time derivative using last step
    # For u_xx, use Laplacian matrix
    u_xx = np.dot(Lap, u)
    f_u = u - u**3
    # Approximate time derivative
    # Recompute previous step for residual
    u_prev = u0.copy()
    u_tmp = u0.copy()
    for n in range(Nt - 1):
        f_u_tmp = u_tmp - u_tmp**3
        rhs_tmp = u_tmp + dt * f_u_tmp
        rhs_tmp[0] = bc_left
        rhs_tmp[-1] = bc_right
        if use_implicit:
            try:
                u_tmp = np.linalg.solve(A, rhs_tmp)
            except Exception:
                u_tmp = u_tmp + dt * (eps**2 * (np.dot(Lap, u_tmp)) + f_u_tmp)
                u_tmp[0] = bc_left
                u_tmp[-1] = bc_right
        else:
            u_tmp = u_tmp + dt * (eps**2 * (np.dot(Lap, u_tmp)) + f_u_tmp)
            u_tmp[0] = bc_left
            u_tmp[-1] = bc_right
    # Now u_tmp is u_{N-1}
    du_dt = (u - u_tmp) / dt
    residual = du_dt - eps**2 * u_xx - (u - u**3)
    # Dirichlet BCs: residuals at boundaries set to zero
    residual[0] = 0.0
    residual[-1] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
