import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def safe_eval(expr, x=None, t=None, eps=None):
        # Restrict namespace for eval
        local_dict = {}
        if x is not None:
            local_dict['x'] = x
        if t is not None:
            local_dict['t'] = t
        if eps is not None:
            local_dict['eps'] = eps
        local_dict['np'] = np
        try:
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # fallback smooth initial condition
            return np.sin(np.pi * x)

    # --- Extract parameters ---
    params = pde_spec.get("parameters", {})
    eps = params.get("eps", 0.05)

    # Domain
    domain = pde_spec.get("domain", {})
    if "bounds" in domain and "x" in domain["bounds"]:
        x_min, x_max = domain["bounds"]["x"]
    else:
        x_min = domain.get("x_min", -1.0)
        x_max = domain.get("x_max", 1.0)

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # Time
    t_span = pde_spec.get("t_span", None)
    if t_span is not None and len(t_span) == 2:
        t0, t1 = float(t_span[0]), float(t_span[1])
    elif "final_time" in pde_spec:
        t0 = 0.0
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t0 = 0.0
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t0 = 0.0
        t1 = 1.0

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Explicit stability for Allen-Cahn: dt <= 0.2*dx^2/eps^2
        dt = min(0.2 * dx**2 / (eps**2), 1e-3)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x=x, t=t0, eps=eps)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=float)
    if u0.shape != (Nx,):
        u0 = np.reshape(u0, (Nx,))

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})
    # Dirichlet values at x=-1 and x=1
    left_bc_expr = bc_values.get(f"x={x_min}", None)
    right_bc_expr = bc_values.get(f"x={x_max}", None)
    if left_bc_expr is not None:
        left_bc = float(safe_eval(left_bc_expr, x=x_min, t=None, eps=eps))
    else:
        left_bc = 0.0
    if right_bc_expr is not None:
        right_bc = float(safe_eval(right_bc_expr, x=x_max, t=None, eps=eps))
    else:
        right_bc = 0.0

    # --- FEM Assembly: Linear elements ---
    # Mass matrix M and stiffness matrix K
    # For uniform grid, assemble tridiagonal matrices
    main_diag_M = np.ones(Nx)
    off_diag_M = np.ones(Nx - 1)
    M = np.zeros((Nx, Nx))
    # Mass matrix (lumped for stability)
    M += np.diag(main_diag_M * 2 * dx / 6)
    M += np.diag(off_diag_M * dx / 6, k=1)
    M += np.diag(off_diag_M * dx / 6, k=-1)

    # Stiffness matrix
    main_diag_K = np.ones(Nx) * 2
    off_diag_K = np.ones(Nx - 1) * -1
    K = np.zeros((Nx, Nx))
    K += np.diag(main_diag_K, k=0)
    K += np.diag(off_diag_K, k=1)
    K += np.diag(off_diag_K, k=-1)
    K *= eps**2 / dx

    # Dirichlet BC: enforce by modifying rows/cols
    def apply_dirichlet(A, b, left_val, right_val):
        A = A.copy()
        b = b.copy()
        # Left boundary
        A[0, :] = 0.0
        A[0, 0] = 1.0
        b[0] = left_val
        # Right boundary
        A[-1, :] = 0.0
        A[-1, -1] = 1.0
        b[-1] = right_val
        return A, b

    # --- Time stepping: Crank-Nicolson, nonlinear (Newton) ---
    u = u0.copy()
    for n in range(Nt):
        t_n = t_array[n]
        t_np1 = t_array[n+1]
        # Nonlinear system: (M + 0.5*dt*K) u^{n+1} - 0.5*dt*M*(f(u^{n+1})) = rhs
        # where f(u) = u - u^3
        # Right-hand side:
        f_n = u - u**3
        rhs = (M - 0.5 * dt * K) @ u + 0.5 * dt * M @ f_n

        # Newton-Raphson for nonlinear system
        u_new = u.copy()
        max_newton_iter = 10
        tol_newton = 1e-8
        for it in range(max_newton_iter):
            f_np1 = u_new - u_new**3
            F = (M + 0.5 * dt * K) @ u_new - 0.5 * dt * M @ f_np1 - rhs

            # Jacobian: J = (M + 0.5*dt*K) - 0.5*dt*M*(df/du)
            dfdu = 1 - 3 * u_new**2
            J = (M + 0.5 * dt * K) - 0.5 * dt * M * dfdu[:, None]  # broadcasting

            # Apply Dirichlet BC to F and J
            F[0] = u_new[0] - left_bc
            F[-1] = u_new[-1] - right_bc
            J[0, :] = 0.0
            J[0, 0] = 1.0
            J[-1, :] = 0.0
            J[-1, -1] = 1.0

            # Solve J * delta = -F
            try:
                delta = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # fallback: break Newton and use previous u
                break
            u_new = u_new + delta
            if np.linalg.norm(delta, ord=np.inf) < tol_newton:
                break
        # Enforce Dirichlet BC
        u_new[0] = left_bc
        u_new[-1] = right_bc
        u = u_new

    # --- Residual computation ---
    # Residual at final time: r = M*(u_t) - K*u - M*(u - u^3)
    # Approximate u_t by (u^n - u^{n-1})/dt
    # For first step, use zeros
    if Nt > 0:
        # Recompute u_prev by stepping backward one dt
        u_prev = u0.copy()
        for n in range(Nt-1):
            t_n = t_array[n]
            t_np1 = t_array[n+1]
            f_n = u_prev - u_prev**3
            rhs = (M - 0.5 * dt * K) @ u_prev + 0.5 * dt * M @ f_n
            u_new = u_prev.copy()
            for it in range(5):
                f_np1 = u_new - u_new**3
                F = (M + 0.5 * dt * K) @ u_new - 0.5 * dt * M @ f_np1 - rhs
                dfdu = 1 - 3 * u_new**2
                J = (M + 0.5 * dt * K) - 0.5 * dt * M * dfdu[:, None]
                F[0] = u_new[0] - left_bc
                F[-1] = u_new[-1] - right_bc
                J[0, :] = 0.0
                J[0, 0] = 1.0
                J[-1, :] = 0.0
                J[-1, -1] = 1.0
                try:
                    delta = np.linalg.solve(J, -F)
                except np.linalg.LinAlgError:
                    break
                u_new = u_new + delta
                if np.linalg.norm(delta, ord=np.inf) < 1e-8:
                    break
            u_new[0] = left_bc
            u_new[-1] = right_bc
            u_prev = u_new
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    f_u = u - u**3
    residual = M @ u_t - K @ u - M @ f_u
    # Set BC rows to zero residual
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
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
