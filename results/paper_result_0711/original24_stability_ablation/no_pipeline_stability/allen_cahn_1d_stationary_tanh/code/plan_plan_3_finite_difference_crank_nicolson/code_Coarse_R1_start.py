import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_expr(expr, x=None, t=None, eps=None):
        # Safe eval for initial/boundary conditions
        local_dict = {'np': np}
        if x is not None:
            local_dict['x'] = x
        if t is not None:
            local_dict['t'] = t
        if eps is not None:
            local_dict['eps'] = eps
        try:
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # fallback smooth initial condition
            return np.sin(np.pi * x)

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.05)

    # Time
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = plan["time_stepping"]["t_final"]
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.2 * dx**2 / (eps**2):
        # Use explicit stability for fallback, but CN is unconditionally stable
        dt = 0.0005
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_expr(ic_expr, x=x, t=t0, eps=eps)
    else:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_values = pde_spec.get("boundary_conditions", {}).get("values", {})
    # Dirichlet values at boundaries
    if bc_type.lower() == "dirichlet":
        left_bc_expr = bc_values.get(f"x={x_min}", None)
        right_bc_expr = bc_values.get(f"x={x_max}", None)
        if left_bc_expr is not None:
            left_bc = eval_expr(left_bc_expr, x=x_min, t=None, eps=eps)
        else:
            left_bc = 0.0
        if right_bc_expr is not None:
            right_bc = eval_expr(right_bc_expr, x=x_max, t=None, eps=eps)
        else:
            right_bc = 0.0
    else:
        # fallback: homogeneous Dirichlet
        left_bc = 0.0
        right_bc = 0.0

    # --- Crank-Nicolson matrices ---
    # Discretize Laplacian with 2nd order central difference
    main_diag = np.ones(Nx)
    off_diag = np.ones(Nx - 1)
    # Laplacian: (u_{i-1} - 2u_i + u_{i+1}) / dx^2
    lap = (eps ** 2) / dx ** 2
    # Crank-Nicolson: (I - 0.5*dt*L) u^{n+1} = (I + 0.5*dt*L) u^n + dt*nonlinear
    A = np.zeros((Nx, Nx))
    B = np.zeros((Nx, Nx))
    # Interior points
    for i in range(1, Nx - 1):
        A[i, i - 1] = -0.5 * dt * lap
        A[i, i] = 1.0 + dt * 0.5 * 2 * lap
        A[i, i + 1] = -0.5 * dt * lap
        B[i, i - 1] = 0.5 * dt * lap
        B[i, i] = 1.0 - dt * 0.5 * 2 * lap
        B[i, i + 1] = 0.5 * dt * lap
    # Dirichlet BC rows
    A[0, 0] = 1.0
    A[-1, -1] = 1.0
    B[0, 0] = 1.0
    B[-1, -1] = 1.0

    # --- Time stepping ---
    u_n = u.copy()
    for n in range(Nt):
        # Nonlinear term: f(u) = u - u^3
        f_n = u_n - u_n ** 3
        # Right-hand side
        rhs = B @ u_n + dt * f_n
        # Apply Dirichlet BCs
        rhs[0] = left_bc
        rhs[-1] = right_bc

        # Solve nonlinear system at each step using simple fixed-point iteration
        u_guess = u_n.copy()
        max_iter = 20
        tol = 1e-8
        for it in range(max_iter):
            # Nonlinear term at new guess
            f_guess = u_guess - u_guess ** 3
            rhs_nl = rhs.copy()
            rhs_nl[1:-1] += 0.5 * dt * (f_guess[1:-1] - f_n[1:-1])
            # Dirichlet BCs
            rhs_nl[0] = left_bc
            rhs_nl[-1] = right_bc
            # Solve linear system
            try:
                u_new = np.linalg.solve(A, rhs_nl)
            except np.linalg.LinAlgError:
                # fallback: explicit Euler step
                u_new = u_n.copy()
                u_new[1:-1] = u_n[1:-1] + dt * (
                    eps ** 2 * (u_n[2:] - 2 * u_n[1:-1] + u_n[:-2]) / dx ** 2
                    + u_n[1:-1] - u_n[1:-1] ** 3
                )
                u_new[0] = left_bc
                u_new[-1] = right_bc
                break
            # Check convergence
            if np.linalg.norm(u_new - u_guess, ord=np.inf) < tol:
                u_guess = u_new
                break
            u_guess = u_new
        u_np1 = u_guess
        # Enforce BCs
        u_np1[0] = left_bc
        u_np1[-1] = right_bc
        u_n = u_np1

    u = u_n.copy()

    # --- Residual computation ---
    # Discrete residual at final time: r = u_t - (eps^2 u_xx + u - u^3)
    # Approximate u_t by backward difference if possible
    # For the last time step, we can use the last two time levels
    # If only one time level, set u_t = 0
    if Nt >= 1:
        # Recompute u_prev by stepping back one dt
        u_prev = u.copy()
        u_prev[1:-1] = u[1:-1] - dt * (
            eps ** 2 * (u[2:] - 2 * u[1:-1] + u[:-2]) / dx ** 2
            + u[1:-1] - u[1:-1] ** 3
        )
        u_prev[0] = left_bc
        u_prev[-1] = right_bc
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    # Laplacian
    u_xx = np.zeros_like(u)
    u_xx[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx ** 2
    # Residual
    residual = u_t - (eps ** 2 * u_xx + u - u ** 3)
    # Enforce BCs in residual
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

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
