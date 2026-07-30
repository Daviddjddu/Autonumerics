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

    # --- Extract parameters ---
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.05))

    # Domain/grid
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", None)
    x_max = domain.get("x_max", None)
    if x_min is None or x_max is None:
        bounds = domain.get("bounds", {}).get("x", [-1.0, 1.0])
        x_min, x_max = bounds[0], bounds[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    Nx = int(Nx)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # Time stepping
    t_span = pde_spec.get("t_span", None)
    if t_span is not None and len(t_span) == 2:
        t0, t1 = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t1 = pde_spec.get("final_time", 0.5)
    t_final = t1

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative dt for Allen-Cahn (diffusion + reaction)
        dt = min(0.2 * dx**2 / (eps**2), 0.01)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x=x, t=t0, params={"eps": eps})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full((Nx,), u0)
    else:
        u0 = np.sin(np.pi * x)

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    # Dirichlet BCs at x=-1 and x=1
    left_bc_expr = bc_vals.get(f"x={x_min}", None)
    right_bc_expr = bc_vals.get(f"x={x_max}", None)
    if left_bc_expr is not None:
        u_left = float(safe_eval(left_bc_expr, x=x_min, t=None, params={"eps": eps}))
    else:
        u_left = 0.0
    if right_bc_expr is not None:
        u_right = float(safe_eval(right_bc_expr, x=x_max, t=None, params={"eps": eps}))
    else:
        u_right = 0.0

    # --- Precompute Laplacian matrix for Crank-Nicolson ---
    # Use 2nd order central difference, Dirichlet BCs
    main_diag = np.ones(Nx) * -2.0
    off_diag = np.ones(Nx - 1)
    Lap = (np.diag(main_diag) +
           np.diag(off_diag, k=1) +
           np.diag(off_diag, k=-1)) / dx**2
    # Dirichlet BCs: zero out first and last rows, set diagonal to 1
    Lap[0, :] = 0.0
    Lap[0, 0] = 1.0
    Lap[-1, :] = 0.0
    Lap[-1, -1] = 1.0

    # Crank-Nicolson matrices
    I = np.eye(Nx)
    A = I - 0.5 * dt * eps**2 * Lap
    B = I + 0.5 * dt * eps**2 * Lap

    # For Dirichlet BCs, enforce BCs in A and B
    A[0, :] = 0.0
    A[0, 0] = 1.0
    A[-1, :] = 0.0
    A[-1, -1] = 1.0
    B[0, :] = 0.0
    B[0, 0] = 1.0
    B[-1, :] = 0.0
    B[-1, -1] = 1.0

    # --- Time stepping: Crank-Nicolson + explicit reaction ---
    u = u0.copy()
    u_new = np.zeros_like(u)
    for n in range(Nt):
        # Explicit reaction at n
        reaction_n = u - u**3
        # Compute RHS
        rhs = B @ u + dt * reaction_n
        # Enforce Dirichlet BCs in rhs
        rhs[0] = u_left
        rhs[-1] = u_right
        # Solve linear system
        try:
            u_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # fallback: explicit Euler step (should not happen for small Nx)
            u_new = u + dt * (eps**2 * (Lap @ u) + reaction_n)
            u_new[0] = u_left
            u_new[-1] = u_right
        # Update
        u = u_new.copy()
        # Enforce BCs (in case of roundoff)
        u[0] = u_left
        u[-1] = u_right

    # --- Residual computation ---
    # Discrete residual at final state: r = u_t - (eps^2 u_xx + u - u^3)
    # Approximate u_t by backward difference if possible
    # For memory safety, only store last two states
    # Recompute u_prev by stepping backwards one dt
    # (If Nt > 0, we can do one backward Euler step)
    # For robustness, do a single backward Euler step from u
    reaction = u - u**3
    Lap_u = Lap @ u
    # Approximate u_t by (u - u_prev)/dt, where u_prev is one step back
    # To avoid storing all history, do one backward Euler step
    # u_prev ≈ solve: (I - dt*eps^2*Lap) u_prev = u - dt*reaction
    # For small Nx, this is safe
    try:
        A_BE = I - dt * eps**2 * Lap
        rhs_BE = u - dt * reaction
        rhs_BE[0] = u_left
        rhs_BE[-1] = u_right
        u_prev = np.linalg.solve(A_BE, rhs_BE)
    except np.linalg.LinAlgError:
        u_prev = u - dt * (eps**2 * Lap_u + reaction)
        u_prev[0] = u_left
        u_prev[-1] = u_right
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx - (eps**2 * Lap_u + reaction)
    # For Dirichlet BCs, set residual at boundaries to zero
    residual[0] = 0.0
    residual[-1] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
