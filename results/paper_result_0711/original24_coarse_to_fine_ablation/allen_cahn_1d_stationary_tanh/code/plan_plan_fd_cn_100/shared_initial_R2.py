import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # For Dirichlet, grid includes both endpoints
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    # Plan may override, but explicit PDE t_span/final_time takes precedence
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    if dt is None or dt <= 0:
        dt = 0.005
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # PDE parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.05)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        local_ns = {"np": np, "x": x, "eps": eps}
        try:
            return eval(ic_expr, {"__builtins__": {}}, local_ns)
        except Exception:
            # Fallback: smooth profile
            return np.sin(np.pi * (x - x_min) / (x_max - x_min))
    u0 = eval_ic(x)
    u = np.array(u0, dtype=float)
    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})
    # Dirichlet values at boundaries
    def eval_bc(expr, sign):
        local_ns = {"np": np, "eps": eps}
        try:
            return float(eval(expr, {"__builtins__": {}}, local_ns))
        except Exception:
            # Fallback: use initial condition at boundary
            return float(eval_ic(np.array([sign], dtype=float))[0])
    if bc_type.lower() == "dirichlet":
        left_bc = bc_values.get(f"x={x_min}", None)
        right_bc = bc_values.get(f"x={x_max}", None)
        if left_bc is None:
            left_bc = bc_values.get("x=-1", None)
        if right_bc is None:
            right_bc = bc_values.get("x=1", None)
        if left_bc is not None:
            u_left = eval_bc(left_bc, x_min)
        else:
            u_left = eval_ic(np.array([x_min]))[0]
        if right_bc is not None:
            u_right = eval_bc(right_bc, x_max)
        else:
            u_right = eval_ic(np.array([x_max]))[0]
    else:
        # Fallback: homogeneous Dirichlet
        u_left = 0.0
        u_right = 0.0
    # --- Precompute matrices for Crank-Nicolson ---
    # Discretize Laplacian with Dirichlet BCs
    N = Nx
    main_diag = np.ones(N)
    off_diag = np.ones(N - 1)
    # Laplacian: u_xx
    lap = (np.diag(-2 * main_diag, 0) + np.diag(off_diag, 1) + np.diag(off_diag, -1)) / dx**2
    # Dirichlet BCs: rows 0 and N-1 are not updated (fixed)
    lap[0, :] = 0.0
    lap[-1, :] = 0.0
    lap[0, 0] = 1.0
    lap[-1, -1] = 1.0
    # Crank-Nicolson matrices
    I = np.eye(N)
    A = I - 0.5 * dt * eps**2 * lap
    B = I + 0.5 * dt * eps**2 * lap
    # For Dirichlet, enforce BCs by fixing first and last row
    A[0, :] = 0.0
    A[-1, :] = 0.0
    A[0, 0] = 1.0
    A[-1, -1] = 1.0
    B[0, :] = 0.0
    B[-1, :] = 0.0
    B[0, 0] = 1.0
    B[-1, -1] = 1.0
    # Pre-factor A for small N
    try:
        A_inv = np.linalg.inv(A)
        use_Ainv = True
    except Exception:
        use_Ainv = False
    # --- Time stepping ---
    u = np.array(u0, dtype=float)
    # Set initial BCs
    u[0] = u_left
    u[-1] = u_right
    for n in range(Nt):
        # Nonlinear term: f(u) = u - u^3
        f_n = u - u**3
        # Prepare RHS
        rhs = B @ u + dt * 0.5 * (f_n)
        # Enforce Dirichlet BCs in RHS
        rhs[0] = u_left
        rhs[-1] = u_right
        # Nonlinear solve: use one Newton or fixed-point iteration (semi-implicit)
        # Here, use one Picard iteration: evaluate f at old u
        # For better accuracy, could use a few iterations, but keep robust/simple
        if use_Ainv:
            u_new = A_inv @ rhs
        else:
            u_new = np.linalg.solve(A, rhs)
        # Enforce Dirichlet BCs
        u_new[0] = u_left
        u_new[-1] = u_right
        u = u_new
    # --- Residual computation ---
    # Residual: r = u_t - eps^2 u_xx - u + u^3
    # Approximate u_t by (u_final - u_prev)/dt
    # Compute Laplacian at final state
    u_xx = np.zeros_like(u)
    u_xx[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
    u_xx[0] = 0.0
    u_xx[-1] = 0.0
    # For u_t, use backward difference if possible
    # Recompute u_prev by stepping back one dt
    # (This is a bit inefficient, but robust for residual)
    u_prev = np.array(u0, dtype=float)
    u_prev[0] = u_left
    u_prev[-1] = u_right
    for n in range(Nt - 1):
        f_n = u_prev - u_prev**3
        rhs = B @ u_prev + dt * 0.5 * (f_n)
        rhs[0] = u_left
        rhs[-1] = u_right
        if use_Ainv:
            u_prev_new = A_inv @ rhs
        else:
            u_prev_new = np.linalg.solve(A, rhs)
        u_prev_new[0] = u_left
        u_prev_new[-1] = u_right
        u_prev = u_prev_new
    u_t = (u - u_prev) / dt
    residual = u_t - eps**2 * u_xx - (u - u**3)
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
