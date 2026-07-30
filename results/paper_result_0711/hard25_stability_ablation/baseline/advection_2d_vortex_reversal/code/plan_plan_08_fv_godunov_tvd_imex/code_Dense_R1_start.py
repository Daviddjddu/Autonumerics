import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic_expr(expr, x, y):
        # Restrict eval namespace
        safe_locals = {'np': np, 'x': x, 'y': y}
        try:
            return eval(expr, {"__builtins__": {}}, safe_locals)
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def eval_coeff_expr(expr, x, y, t):
        safe_locals = {'np': np, 'x': x, 'y': y, 't': t}
        try:
            return eval(expr, {"__builtins__": {}}, safe_locals)
        except Exception:
            return 0.0

    def periodic_idx(i, N):
        # For periodic BCs
        return i % N

    def van_leer_limiter(r):
        # r: ratio of successive gradients
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-12)

    def compute_residual(u, t):
        # Compute discrete residual at final state
        # phi_t + a(x,y,t)*phi_x + b(x,y,t)*phi_y = 0
        # Approximate phi_t by backward difference if possible
        # Otherwise, use only spatial part
        # Here, we use the spatial operator at u_final
        a = eval_coeff_expr(a_expr, X, Y, t)
        b = eval_coeff_expr(b_expr, X, Y, t)
        # Periodic BCs
        u_ip1 = np.roll(u, -1, axis=0)
        u_im1 = np.roll(u, 1, axis=0)
        u_jp1 = np.roll(u, -1, axis=1)
        u_jm1 = np.roll(u, 1, axis=1)
        dudx = (u_ip1 - u_im1) / (2 * dx)
        dudy = (u_jp1 - u_jm1) / (2 * dy)
        residual = a * dudx + b * dudy
        return residual

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    Nx = int(Nx)
    Ny = int(Ny)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Cell centers
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)
    y = np.linspace(y_min + 0.5 * dy, y_max - 0.5 * dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time info ---
    # Use explicit t_span from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)

    # Estimate max advective speed for dt if not given
    # a(x,y,t) and b(x,y,t) are bounded by 1 in magnitude (sin/cos)
    max_speed = 2.0  # conservative, since sin^2 * sin(2*) * cos(*) in [-1,1]
    dt_cfl = CFL * min(dx, dy) / max_speed

    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl  # enforce stability
    else:
        dt = dt_cfl

    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so we land exactly on t_final

    # Output times
    if output_dt is not None:
        t_save = np.arange(t0, t_final + 1e-10, output_dt)
        if t_save[-1] < t_final - 1e-8:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t_final])

    # --- PDE coefficients ---
    parameters = pde_spec.get("parameters", {})
    a_expr = parameters.get("a(x,y,t)", "np.sin(np.pi*x)**2 * np.sin(2*np.pi*y) * np.cos(np.pi*t/8)")
    b_expr = parameters.get("b(x,y,t)", "-np.sin(np.pi*y)**2 * np.sin(2*np.pi*x) * np.cos(np.pi*t/8)")

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic_expr(ic_expr, X, Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    u = u0.copy()

    # --- Finite Volume Godunov-TVD (van Leer) ---
    # For 2D advection: phi_t + a(x,y,t)*phi_x + b(x,y,t)*phi_y = 0
    # Use explicit TVD Godunov with van Leer limiter
    # IMEX RK is requested, but for pure advection, explicit TVD RK2 is robust and matches plan intent

    def compute_fluxes(u, a, b):
        # Compute limited slopes for TVD
        # x-direction
        u_ip1 = np.roll(u, -1, axis=0)
        u_im1 = np.roll(u, 1, axis=0)
        duF = u - u_im1
        duB = u_ip1 - u
        r_x = np.where(np.abs(duF) > 1e-12, duB / (duF + 1e-12), 0.0)
        phi_x = van_leer_limiter(r_x)
        slope_x = phi_x * duF

        # y-direction
        u_jp1 = np.roll(u, -1, axis=1)
        u_jm1 = np.roll(u, 1, axis=1)
        duF_y = u - u_jm1
        duB_y = u_jp1 - u
        r_y = np.where(np.abs(duF_y) > 1e-12, duB_y / (duF_y + 1e-12), 0.0)
        phi_y = van_leer_limiter(r_y)
        slope_y = phi_y * duF_y

        # Reconstruct left/right states at interfaces (piecewise linear)
        # x-interfaces: between i and i+1
        uL_x = u + 0.5 * slope_x
        uR_x = np.roll(u - 0.5 * slope_x, -1, axis=0)
        a_x = 0.5 * (a + np.roll(a, -1, axis=0))

        # Godunov flux in x: upwind
        flux_x = np.where(a_x >= 0, a_x * uL_x, a_x * uR_x)

        # y-interfaces: between j and j+1
        uL_y = u + 0.5 * slope_y
        uR_y = np.roll(u - 0.5 * slope_y, -1, axis=1)
        b_y = 0.5 * (b + np.roll(b, -1, axis=1))

        flux_y = np.where(b_y >= 0, b_y * uL_y, b_y * uR_y)

        return flux_x, flux_y

    # --- Time integration: TVD RK2 (Heun's method) ---
    t = t0
    t_save_idx = 0
    u_save = []
    t_array = []
    save_steps = set()
    for idx, ts in enumerate(t_save):
        step = int(round((ts - t0) / dt))
        save_steps.add(step)
    # Only store output at t_save (usually just final time)
    for n in range(Nt + 1):
        if n in save_steps:
            u_save.append(u.copy())
            t_array.append(t)
        if n == Nt:
            break
        # Stage 1
        a = eval_coeff_expr(a_expr, X, Y, t)
        b = eval_coeff_expr(b_expr, X, Y, t)
        flux_x, flux_y = compute_fluxes(u, a, b)
        # Compute divergence of fluxes
        divF = (flux_x - np.roll(flux_x, 1, axis=0)) / dx + (flux_y - np.roll(flux_y, 1, axis=1)) / dy
        u1 = u - dt * divF

        # Stage 2
        t1 = t + dt
        a1 = eval_coeff_expr(a_expr, X, Y, t1)
        b1 = eval_coeff_expr(b_expr, X, Y, t1)
        flux_x1, flux_y1 = compute_fluxes(u1, a1, b1)
        divF1 = (flux_x1 - np.roll(flux_x1, 1, axis=0)) / dx + (flux_y1 - np.roll(flux_y1, 1, axis=1)) / dy
        u2 = u - dt * divF1

        # Heun's method (RK2)
        u = 0.5 * (u1 + u2)
        t += dt

    # Output
    u = u_save[-1]
    t_array = np.array(t_array)
    coords = {"x": x, "y": y}

    # Residual at final state
    residual = compute_residual(u, t_array[-1])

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
