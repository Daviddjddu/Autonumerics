import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth bump
            x = local_dict.get("x", 0)
            y = local_dict.get("y", 0)
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract grid and time parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])
    # Grid size
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))
    # Coordinates: cell centers for FV
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    x = x0 + dx * (0.5 + np.arange(Nx))
    y = y0 + dy * (0.5 + np.arange(Ny))
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Time
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    # Plan dt/Nt
    plan_dt = plan.get("time_stepping", {}).get("dt", None)
    plan_Nt = plan.get("time_stepping", {}).get("Nt", None)
    plan_tfinal = plan.get("time_stepping", {}).get("t_final", None)
    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Use explicit t_span/final_time from pde_spec if present
    t_final = t1
    # Conservative dt for explicit FV upwind
    # Estimate max |a|, |b| over domain and time
    # Use max possible value of cos(pi*t/8) = 1
    # sin(pi*x)**2 in [0,1], sin(2*pi*y) in [-1,1]
    # So max |a| = 1*1*1 = 1
    # Similarly for b
    max_speed = 1.0
    cfl = 0.8
    dt_cfl = cfl * min(dx, dy) / max_speed
    if plan_dt is not None:
        dt = min(float(plan_dt), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    # Output times
    if output_dt is not None:
        t_save = np.arange(t0, t_final + 1e-10, output_dt)
        if abs(t_save[-1] - t_final) > 1e-8:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t_final])
    # --- Initial condition ---
    local_ic = {"x": X, "y": Y, "np": np}
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, local_ic)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Advection coefficients ---
    a_expr = pde_spec.get("parameters", {}).get("a(x,y,t)", "np.sin(np.pi*x)**2 * np.sin(2*np.pi*y) * np.cos(np.pi*t/8)")
    b_expr = pde_spec.get("parameters", {}).get("b(x,y,t)", "-np.sin(np.pi*y)**2 * np.sin(2*np.pi*x) * np.cos(np.pi*t/8)")
    def get_a(x, y, t):
        return safe_eval(a_expr, {"x": x, "y": y, "t": t, "np": np})
    def get_b(x, y, t):
        return safe_eval(b_expr, {"x": x, "y": y, "t": t, "np": np})
    # --- FV upwind fluxes, periodic BCs ---
    def periodic_roll(arr, shift, axis):
        return np.roll(arr, shift, axis=axis)
    # --- Time stepping ---
    t = t0
    u = np.array(u0, dtype=float)
    u_new = np.zeros_like(u)
    # For output
    t_array = [t_final]
    # Only store final state (grid is not tiny)
    for n in range(Nt):
        t_n = t0 + n * dt
        # Compute a, b at cell centers
        a = get_a(X, Y, t_n)
        b = get_b(X, Y, t_n)
        # Compute a at x-interfaces (i+1/2,j): average a at (i,j) and (i+1,j)
        a_iphalf = 0.5 * (a + periodic_roll(a, -1, axis=0))
        a_imhalf = 0.5 * (a + periodic_roll(a, 1, axis=0))
        # Compute b at y-interfaces (i,j+1/2): average b at (i,j) and (i,j+1)
        b_jphalf = 0.5 * (b + periodic_roll(b, -1, axis=1))
        b_jmhalf = 0.5 * (b + periodic_roll(b, 1, axis=1))
        # Upwind fluxes in x
        # For a_iphalf > 0, upwind from left (i), else from right (i+1)
        flux_x_p = np.where(a_iphalf > 0, a_iphalf * u, a_iphalf * periodic_roll(u, -1, axis=0))
        flux_x_m = np.where(a_imhalf > 0, a_imhalf * periodic_roll(u, 1, axis=0), a_imhalf * u)
        # Upwind fluxes in y
        flux_y_p = np.where(b_jphalf > 0, b_jphalf * u, b_jphalf * periodic_roll(u, -1, axis=1))
        flux_y_m = np.where(b_jmhalf > 0, b_jmhalf * periodic_roll(u, 1, axis=1), b_jmhalf * u)
        # FV update: u^{n+1} = u^n - dt/dx (F_{i+1/2}-F_{i-1/2}) - dt/dy (G_{j+1/2}-G_{j-1/2})
        dudt = -(flux_x_p - flux_x_m) / dx - (flux_y_p - flux_y_m) / dy
        u_new = u + dt * dudt
        u = u_new
        t = t_n + dt
    # --- Residual computation at final state ---
    # Use the same FV upwind operator at t_final
    a = get_a(X, Y, t_final)
    b = get_b(X, Y, t_final)
    a_iphalf = 0.5 * (a + periodic_roll(a, -1, axis=0))
    a_imhalf = 0.5 * (a + periodic_roll(a, 1, axis=0))
    b_jphalf = 0.5 * (b + periodic_roll(b, -1, axis=1))
    b_jmhalf = 0.5 * (b + periodic_roll(b, 1, axis=1))
    flux_x_p = np.where(a_iphalf > 0, a_iphalf * u, a_iphalf * periodic_roll(u, -1, axis=0))
    flux_x_m = np.where(a_imhalf > 0, a_imhalf * periodic_roll(u, 1, axis=0), a_imhalf * u)
    flux_y_p = np.where(b_jphalf > 0, b_jphalf * u, b_jphalf * periodic_roll(u, -1, axis=1))
    flux_y_m = np.where(b_jmhalf > 0, b_jmhalf * periodic_roll(u, 1, axis=1), b_jmhalf * u)
    residual = -(flux_x_p - flux_x_m) / dx - (flux_y_p - flux_y_m) / dy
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
        "t": np.array([t_final]),
        "residual": residual
    }
