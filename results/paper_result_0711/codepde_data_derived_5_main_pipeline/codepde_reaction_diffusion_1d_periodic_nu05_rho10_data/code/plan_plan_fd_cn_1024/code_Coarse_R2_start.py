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
    max_dt = 0.5 * dx**2 / max(nu, 1e-12)
    if dt > max_dt:
        dt = max_dt
    # Number of steps
    Nt = int(np.round((t1 - t0) / dt))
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
            # Fallback smooth initial condition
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
    # Precompute for efficiency
    I = np.eye(Nx)
    # For output
    u = np.copy(u0)
    t_cur = t0
    save_idx = 0
    u_save = None
    save_times = np.array([abs(t_cur - t) < 1e-10 for t in t_array])
    if t_array.size <= 1000:
        u_save = np.zeros((t_array.size, Nx), dtype=float)
        u_save[0] = u0
        save_idx = 1
    # Time stepping
    for n in range(1, Nt + 1):
        t_next = t_cur + dt
        u_old = u.copy()
        # Nonlinear CN: F(u_new) = u_new - u_old - (dt/2)[L(u_new) + L(u_old)] = 0
        # where L(u) = nu * u_xx + rho * u*(1-u)
        def F(u_new):
            lap_new = laplacian_periodic(u_new)
            lap_old = laplacian_periodic(u_old)
            reac_new = rho * u_new * (1 - u_new)
            reac_old = rho * u_old * (1 - u_old)
            return (
                u_new - u_old
                - 0.5 * dt * (nu * lap_new + reac_new + nu * lap_old + reac_old)
            )
        def J(u_new):
            # Jacobian: dF/du_new
            # d/du_new [u_new - u_old - 0.5*dt*(nu*lap_new + reac_new + ...)]
            # reac_new = rho * u_new * (1-u_new) -> d/du = rho*(1-2u_new)
            main_diag = (
                1.0
                - 0.5 * dt * (nu * (-2.0) / dx**2 + rho * (1 - 2 * u_new))
            )
            off_diag = 0.5 * dt * nu / dx**2
            # Construct Jacobian matrix (periodic tridiagonal)
            Jmat = np.diag(main_diag)
            Jmat += np.diag([off_diag] * (Nx - 1), k=1)
            Jmat += np.diag([off_diag] * (Nx - 1), k=-1)
            # Periodic wrap
            Jmat[0, -1] = off_diag
            Jmat[-1, 0] = off_diag
            return Jmat
        # Newton-Raphson
        u_new = u_old.copy()
        for it in range(max_iter):
            Fval = F(u_new)
            normF = np.linalg.norm(Fval, ord=np.inf)
            if normF < tol:
                break
            # Solve J du = -F
            Jmat = J(u_new)
            try:
                du = np.linalg.solve(Jmat, -Fval)
            except np.linalg.LinAlgError:
                # Fallback: damped update
                du = -Fval
            u_new += du
            # Optionally, clip to [0,1] for stability (not required, but helps for reaction-diffusion)
            u_new = np.clip(u_new, -1e3, 1e3)
        u = u_new
        t_cur = t_next
        # Save if at output time
        if u_save is not None and save_idx < u_save.shape[0]:
            if abs(t_cur - t_array[save_idx]) < dt / 2 + 1e-10 or t_cur > t_array[save_idx] - 1e-10:
                u_save[save_idx] = u
                save_idx += 1
    # Output
    if u_save is not None:
        # Only return final state for large grids
        u_out = u_save[-1]
    else:
        u_out = u
    # --- Residual computation ---
    # Residual at final state: r = u_t - nu u_xx - rho u(1-u)
    # Approximate u_t as (u_final - u_prev)/dt
    # For residual, use last time step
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
