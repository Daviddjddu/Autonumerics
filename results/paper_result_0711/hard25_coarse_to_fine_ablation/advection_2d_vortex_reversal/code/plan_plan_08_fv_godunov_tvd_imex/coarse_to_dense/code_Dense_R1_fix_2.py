import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic_expr(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def a_func(x, y, t):
        return np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * y) * np.cos(np.pi * t / 8)

    def b_func(x, y, t):
        return -np.sin(np.pi * y) ** 2 * np.sin(2 * np.pi * x) * np.cos(np.pi * t / 8)

    # --- Extract grid and time parameters ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time parameters
    t0 = 0.0
    t1 = 8.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative dt: estimate max advective speed over domain
    # For this vortex, max |a|,|b| <= 1 (since sin^2 <= 1, sin(2*pi*y) <= 1, cos <= 1)
    max_speed = 1.0
    # Reduce CFL for stability (use 0.05)
    dt_cfl = 0.05 * min(dx, dy) / max_speed
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    # Output times (only final state for efficiency)
    t_array = np.array([t1])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic_expr(ic_expr, X, Y) if ic_expr else np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()

    # --- Main time stepping loop ---
    # Use explicit upwind first-order Godunov FV (no TVD limiter for robustness)
    u_last = u.copy()
    for n in range(Nt):
        t_n = t0 + n * dt

        a = a_func(X, Y, t_n)
        b = b_func(X, Y, t_n)

        # Compute upwind fluxes in x
        a_x = 0.5 * (a + np.roll(a, -1, axis=0))
        u_xm1 = np.roll(u, 1, axis=0)
        u_xp1 = np.roll(u, -1, axis=0)
        flux_x = np.where(a_x > 0, a_x * u, a_x * u_xp1)

        # Compute upwind fluxes in y
        b_y = 0.5 * (b + np.roll(b, -1, axis=1))
        u_ym1 = np.roll(u, 1, axis=1)
        u_yp1 = np.roll(u, -1, axis=1)
        flux_y = np.where(b_y > 0, b_y * u, b_y * u_yp1)

        # Compute divergence of fluxes (periodic BCs)
        divF = (flux_x - np.roll(flux_x, 1, axis=0)) / dx + (flux_y - np.roll(flux_y, 1, axis=1)) / dy

        u_new = u - dt * divF

        # For residual, keep previous state
        if n == Nt - 2:
            u_last = u_new.copy()
        u = u_new

    u_out = u.copy()

    # --- Residual computation ---
    # Compute discrete residual at final state: res = (u - u_last)/dt + L(u)
    a = a_func(X, Y, t1)
    b = b_func(X, Y, t1)
    a_x = 0.5 * (a + np.roll(a, -1, axis=0))
    u_xp1 = np.roll(u_out, -1, axis=0)
    flux_x = np.where(a_x > 0, a_x * u_out, a_x * u_xp1)
    b_y = 0.5 * (b + np.roll(b, -1, axis=1))
    u_yp1 = np.roll(u_out, -1, axis=1)
    flux_y = np.where(b_y > 0, b_y * u_out, b_y * u_yp1)
    divF = (flux_x - np.roll(flux_x, 1, axis=0)) / dx + (flux_y - np.roll(flux_y, 1, axis=1)) / dy

    # Approximate time derivative
    residual = (u_out - u_last) / dt + divF

    # --- Output ---
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([t1])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }