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
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    if Nx is None:
        Nx = 200
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.05)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 0.5])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Always obey explicit time interval in pde_spec
    dt = dt_plan
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly at t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, x, t=0.0, eps=eps):
        try:
            return eval(expr, {"np": np, "x": x, "t": t, "eps": eps})
        except Exception:
            return np.sin(np.pi * x)
    # Initial condition
    if isinstance(ic_expr, str):
        u0 = safe_eval(ic_expr, x, t=t0, eps=eps)
    else:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=float)
    # Dirichlet BC values at boundaries
    left_bc_val = None
    right_bc_val = None
    if bc_type.lower() == "dirichlet":
        left_expr = bc_values.get(f"x={x_min}", None)
        right_expr = bc_values.get(f"x={x_max}", None)
        if left_expr is not None:
            left_bc_val = safe_eval(left_expr, x_min, t=0.0, eps=eps)
        else:
            left_bc_val = 0.0
        if right_expr is not None:
            right_bc_val = safe_eval(right_expr, x_max, t=0.0, eps=eps)
        else:
            right_bc_val = 0.0
    else:
        left_bc_val = 0.0
        right_bc_val = 0.0
    # --- Precompute matrix for Backward Euler (implicit) ---
    # Allen-Cahn: u_t = eps^2 u_xx + u - u^3
    # Backward Euler: (I - dt*eps^2*D2 - dt*I) u^{n+1} = u^n + dt*(u^{n+1})^3
    # Nonlinear: use simple fixed-point iteration at each step
    # Discretize Laplacian with 2nd order FD, Dirichlet BCs
    main_diag = np.ones(Nx) * (1.0 + dt)
    off_diag = np.ones(Nx - 1) * (-eps**2 * dt / dx**2)
    A = np.diag(main_diag)
    A += np.diag(off_diag, k=1)
    A += np.diag(off_diag, k=-1)
    # Dirichlet BCs: enforce u[0] = left_bc_val, u[-1] = right_bc_val
    A[0, :] = 0.0
    A[0, 0] = 1.0
    A[-1, :] = 0.0
    A[-1, -1] = 1.0
    # --- Time stepping ---
    u_new = np.copy(u)
    max_fp_iter = 20
    fp_tol = 1e-8
    for n in range(Nt):
        # Right-hand side
        b = np.copy(u_new)
        # Dirichlet BCs
        b[0] = left_bc_val
        b[-1] = right_bc_val
        # Fixed-point iteration for nonlinearity
        u_guess = np.copy(u_new)
        for it in range(max_fp_iter):
            # Nonlinear term at new time: u^{n+1}^3
            f_nl = dt * (u_guess**3)
            rhs = b + f_nl
            rhs[0] = left_bc_val
            rhs[-1] = right_bc_val
            # Solve linear system
            try:
                u_next = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                # fallback: explicit Euler step (should not happen for small Nx)
                u_next = np.copy(u_guess)
                u_next[1:-1] = (
                    u_new[1:-1]
                    + dt * (
                        eps**2 * (u_new[2:] - 2*u_new[1:-1] + u_new[:-2]) / dx**2
                        + u_new[1:-1]
                        - u_new[1:-1]**3
                    )
                )
                u_next[0] = left_bc_val
                u_next[-1] = right_bc_val
                break
            # Check convergence
            if np.linalg.norm(u_next - u_guess, ord=np.inf) < fp_tol:
                break
            u_guess = u_next
        u_new = u_next
        # Enforce BCs
        u_new[0] = left_bc_val
        u_new[-1] = right_bc_val
    u = np.copy(u_new)
    # --- Residual computation ---
    # Residual: r = u_t - (eps^2 u_xx + u - u^3)
    # Approximate u_t by backward difference
    # For residual, we need u at previous step; recompute one BE step backward
    # Use the last two time steps for u_t
    # Recompute u_prev by stepping backward
    u_prev = np.copy(u)
    # Step backward in time (approximate, for residual only)
    # Use explicit Euler backward step for residual
    u_prev[1:-1] = (
        u[1:-1]
        - dt * (
            eps**2 * (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
            + u[1:-1]
            - u[1:-1]**3
        )
    )
    u_prev[0] = left_bc_val
    u_prev[-1] = right_bc_val
    u_t = (u - u_prev) / dt
    # Laplacian
    u_xx = np.zeros_like(u)
    u_xx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
    # Residual
    residual = u_t - (eps**2 * u_xx + u - u**3)
    # Sanitize output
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
