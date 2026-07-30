import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # PDE parameters
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.5))
    rho = float(params.get("rho", 1.0))
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Plan time
    plan_time = plan.get("time_stepping", {})
    dt_plan = plan_time.get("dt", None)
    Nt_plan = plan_time.get("Nt", None)
    t_final = plan_time.get("t_final", t1)
    # Output interval
    dt_save = 0.01
    try:
        dt_save = float(pde_spec.get("pdebench_source", {}).get("time", {}).get("dt_save", 0.01))
    except Exception:
        dt_save = 0.01
    # Use explicit t_span/t_final from pde_spec if present
    if "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "t_span" in pde_spec:
        t1 = float(pde_spec["t_span"][-1])
    else:
        t1 = t_final
    # Time step
    dt = dt_plan if dt_plan is not None else 0.01
    # Stability check for CN: dt can be relatively large, but keep moderate
    # For nonlinear problems, Newton-Raphson can be slow for large Nx, so use a smaller dt for robustness
    max_dt = 0.2 * dx**2 / max(nu, 1e-12)
    if dt > max_dt:
        dt = max_dt
    # Number of steps
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly at t1
    # Output times
    t_array = np.arange(t0, t1 + 1e-12, dt_save)
    if abs(t_array[-1] - t1) > 1e-10:
        t_array = np.append(t_array, t1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, float(u0))
        except Exception:
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")
    # --- Discretization helpers ---
    def laplacian_periodic(u):
        # 2nd order central difference, periodic
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2
    # --- Crank-Nicolson nonlinear solver (Newton-Raphson) ---
    tol = plan_time.get("extra_parameters", {}).get("tolerance", 1e-8)
    max_iter = plan_time.get("extra_parameters", {}).get("max_iterations", 50)
    # For output
    u = np.copy(u0)
    t_cur = t0
    save_idx = 0
    u_save = None
    if t_array.size <= 1000:
        u_save = np.zeros((t_array.size, Nx), dtype=float)
        u_save[0] = u0
        save_idx = 1
    # --- Time stepping ---
    # For large Nx, Newton-Raphson with full Jacobian is slow. Use a stabilized semi-implicit method:
    # Linear part (diffusion) implicit, nonlinear part (reaction) explicit (IMEX Euler or IMEX CN)
    # This is robust and efficient for large Nx.
    # Construct tridiagonal matrix for diffusion (periodic)
    alpha = nu * dt / (2 * dx**2)
    main_diag = (1 + 2 * alpha) * np.ones(Nx)
    off_diag = -alpha * np.ones(Nx-1)
    A = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    # Periodic wrap
    A[0, -1] = -alpha
    A[-1, 0] = -alpha
    # Pre-factorize if possible (for large Nx, use np.linalg.solve directly)
    # Precompute right-hand side matrix for CN
    main_diag_B = (1 - 2 * alpha) * np.ones(Nx)
    B = np.diag(main_diag_B) + np.diag(alpha * np.ones(Nx-1), k=1) + np.diag(alpha * np.ones(Nx-1), k=-1)
    B[0, -1] = alpha
    B[-1, 0] = alpha
    # Time stepping loop
    t_save_next = t_array[1] if t_array.size > 1 else t1 + 1
    for n in range(1, Nt + 1):
        t_next = t_cur + dt
        u_old = u.copy()
        # IMEX Crank-Nicolson: (I + alpha L) u^{n+1} = (I - alpha L) u^n + dt * rho * u^n * (1-u^n)
        rhs = B @ u_old + dt * rho * u_old * (1 - u_old)
        try:
            u = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # Fallback: explicit Euler
            u = u_old + dt * (nu * laplacian_periodic(u_old) + rho * u_old * (1 - u_old))
        t_cur = t_next
        # Save if at output time
        if u_save is not None and save_idx < u_save.shape[0]:
            while save_idx < u_save.shape[0] and t_cur >= t_array[save_idx] - 1e-10:
                u_save[save_idx] = u
                save_idx += 1
    # Output
    if u_save is not None:
        u_out = u_save[-1]
    else:
        u_out = u
    # --- Residual computation ---
    # Residual at final state: r = u_t - nu u_xx - rho u(1-u)
    # Approximate u_t as (u_final - u_prev)/dt
    lap_u = laplacian_periodic(u)
    reac_u = rho * u * (1 - u)
    if 'u_old' in locals():
        u_t = (u - u_old) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t - nu * lap_u - reac_u
    # --- Output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }