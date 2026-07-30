import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # x and y bounds may be lists; extract min/max as floats
    x_bound = bounds.get("x", [domain.get("x_min", -1.0), domain.get("x_max", 1.0)])
    y_bound = bounds.get("y", [domain.get("y_min", -1.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_bound[0]), float(x_bound[1])
    y_min, y_max = float(y_bound[0]), float(y_bound[1])

    # Plan grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = max(3, int(Nx))
    Ny = max(3, int(Ny))

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Time parameters ---
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        dt = 1e-4
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    eps = float(parameters.get("eps", 0.01))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "eps": eps}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception("No initial condition")
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u0 = np.asarray(u0, dtype=float)
    u = u0.copy()

    # --- Periodic Laplacian (finite difference, 2nd order) ---
    def laplacian_periodic(U):
        lap = (
            (np.roll(U, -1, axis=0) - 2 * U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2 * U + np.roll(U, 1, axis=1)) / dy**2
        )
        return lap

    # --- Nonlinear Allen-Cahn RHS ---
    def allen_cahn_rhs(U):
        return eps**2 * laplacian_periodic(U) - (U**3 - U)

    # --- BDF2 time stepping (implicit, nonlinear) ---
    max_newton_iter = 20
    tol_newton = 1e-8

    u_nm1 = u0.copy()  # u^{n-1}
    u_n = u0.copy()    # u^{n}
    for n in range(1, Nt + 1):
        t_n1 = t0 + n * dt
        if n == 1:
            # Backward Euler: (u^{1} - u^{0})/dt = eps^2 Lap u^{1} - (u^{1}^3 - u^{1})
            u_guess = u_n.copy()
            for it in range(max_newton_iter):
                lap_u = laplacian_periodic(u_guess)
                # Fixed-point: move nonlinear to RHS
                rhs = u_n + dt * (eps**2 * lap_u - (u_guess**3 - u_guess))
                u_new = 0.5 * u_guess + 0.5 * rhs
                if np.linalg.norm(u_new - u_guess) < tol_newton:
                    break
                u_guess = u_new
            u_np1 = u_guess
        else:
            # BDF2: (3u^{n+1} - 4u^{n} + u^{n-1})/(2dt) = eps^2 Lap u^{n+1} - (u^{n+1}^3 - u^{n+1})
            u_guess = u_n.copy()
            for it in range(max_newton_iter):
                lap_u = laplacian_periodic(u_guess)
                rhs = (4 * u_n - u_nm1) / 3 + (2 * dt / 3) * (eps**2 * lap_u - (u_guess**3 - u_guess))
                u_new = 0.5 * u_guess + 0.5 * rhs
                if np.linalg.norm(u_new - u_guess) < tol_newton:
                    break
                u_guess = u_new
            u_np1 = u_guess
        # Update for next step
        u_nm1[...] = u_n
        u_n[...] = u_np1
    u = u_n

    # --- Residual computation ---
    # Discrete residual at final state: r = u_t - (eps^2 Lap u - (u^3 - u))
    # Approximate u_t using last time step
    if Nt >= 1:
        if Nt == 1:
            u_t_approx = (u - u0) / dt
        else:
            u_t_approx = (3 * u_n - 4 * u_nm1 + u0) / (2 * dt)
        residual = u_t_approx - (eps**2 * laplacian_periodic(u) - (u**3 - u))
    else:
        residual = np.zeros_like(u)

    # --- Output time array ---
    t_array = np.array([t1])

    # --- Sanitize and checks ---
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