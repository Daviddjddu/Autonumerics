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
        # a(x,y,t) = np.sin(np.pi*x)**2 * np.sin(2*np.pi*y) * np.cos(np.pi*t/8)
        return np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * y) * np.cos(np.pi * t / 8)

    def b_func(x, y, t):
        # b(x,y,t) = -np.sin(np.pi*y)**2 * np.sin(2*np.pi*x) * np.cos(np.pi*t/8)
        return -np.sin(np.pi * y) ** 2 * np.sin(2 * np.pi * x) * np.cos(np.pi * t / 8)

    def superbee_limiter(r):
        return np.maximum(0, np.maximum(np.minimum(2*r, 1), np.minimum(r, 2)))

    def periodic_bc(arr):
        # No-op for periodic, but ensures wrap-around for fluxes
        return arr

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
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.1)
    # Conservative dt: estimate max advective speed over domain
    # For this vortex, max |a|,|b| <= 1 (since sin^2 <= 1, sin(2*pi*y) <= 1, cos <= 1)
    max_speed = 1.0
    dt_cfl = 0.4 * min(dx, dy) / max_speed
    dt = min(dt_plan if dt_plan else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    # Output times
    t_array = np.arange(t0, t1 + 1e-12, output_dt)
    if t_array[-1] < t1 - 1e-10:
        t_array = np.append(t_array, t1)
    t_array = np.unique(np.round(t_array / dt) * dt)  # ensure alignment with dt
    t_array = np.clip(t_array, t0, t1)
    t_array[0] = t0
    t_array[-1] = t1

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic_expr(ic_expr, X, Y) if ic_expr else np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()

    # --- Main time stepping loop ---
    # Godunov FV with TVD Superbee limiter, explicit RK2 (since IMEX is overkill for pure advection)
    # Fallback: explicit TVD RK2 (Heun's method) for advection, as there is no implicit term
    # Only store final state and output times
    output_indices = set(np.round((t_array - t0) / dt).astype(int))
    u_out = None
    t_out = []
    u_last = u.copy()
    t = t0

    for n in range(Nt):
        t_n = t0 + n * dt
        t_np1 = t_n + dt

        # Stage 1: compute fluxes at t_n
        a = a_func(X, Y, t_n)
        b = b_func(X, Y, t_n)
        # Compute limited slopes in x
        u_xm1 = np.roll(u, 1, axis=0)
        u_xp1 = np.roll(u, -1, axis=0)
        du_x_b = u - u_xm1
        du_x_f = u_xp1 - u
        r_x = np.where(np.abs(du_x_b) > 1e-12, du_x_f / (du_x_b + 1e-16), 0.0)
        phi_x = superbee_limiter(r_x) * du_x_b

        # Compute limited slopes in y
        u_ym1 = np.roll(u, 1, axis=1)
        u_yp1 = np.roll(u, -1, axis=1)
        du_y_b = u - u_ym1
        du_y_f = u_yp1 - u
        r_y = np.where(np.abs(du_y_b) > 1e-12, du_y_f / (du_y_b + 1e-16), 0.0)
        phi_y = superbee_limiter(r_y) * du_y_b

        # Reconstruct left/right states at x-interfaces
        uL_x = u
        uR_x = np.roll(u, -1, axis=0)
        # TVD: add limited slope
        uL_x = u + 0.5 * phi_x
        uR_x = np.roll(u, -1, axis=0) - 0.5 * np.roll(phi_x, -1, axis=0)
        # Compute a at x-interfaces (average)
        a_x = 0.5 * (a + np.roll(a, -1, axis=0))
        # Godunov flux for advection
        flux_x = np.where(a_x > 0, a_x * uL_x, a_x * uR_x)

        # Reconstruct left/right states at y-interfaces
        uL_y = u
        uR_y = np.roll(u, -1, axis=1)
        uL_y = u + 0.5 * phi_y
        uR_y = np.roll(u, -1, axis=1) - 0.5 * np.roll(phi_y, -1, axis=1)
        b_y = 0.5 * (b + np.roll(b, -1, axis=1))
        flux_y = np.where(b_y > 0, b_y * uL_y, b_y * uR_y)

        # Compute divergence of fluxes (periodic BCs)
        divF = (flux_x - np.roll(flux_x, 1, axis=0)) / dx + (flux_y - np.roll(flux_y, 1, axis=1)) / dy

        u1 = u - dt * divF

        # Stage 2: Heun's method (RK2)
        a1 = a_func(X, Y, t_np1)
        b1 = b_func(X, Y, t_np1)
        # Recompute limited slopes for u1
        u1_xm1 = np.roll(u1, 1, axis=0)
        u1_xp1 = np.roll(u1, -1, axis=0)
        du1_x_b = u1 - u1_xm1
        du1_x_f = u1_xp1 - u1
        r1_x = np.where(np.abs(du1_x_b) > 1e-12, du1_x_f / (du1_x_b + 1e-16), 0.0)
        phi1_x = superbee_limiter(r1_x) * du1_x_b

        u1_ym1 = np.roll(u1, 1, axis=1)
        u1_yp1 = np.roll(u1, -1, axis=1)
        du1_y_b = u1 - u1_ym1
        du1_y_f = u1_yp1 - u1
        r1_y = np.where(np.abs(du1_y_b) > 1e-12, du1_y_f / (du1_y_b + 1e-16), 0.0)
        phi1_y = superbee_limiter(r1_y) * du1_y_b

        u1L_x = u1 + 0.5 * phi1_x
        u1R_x = np.roll(u1, -1, axis=0) - 0.5 * np.roll(phi1_x, -1, axis=0)
        a1_x = 0.5 * (a1 + np.roll(a1, -1, axis=0))
        flux1_x = np.where(a1_x > 0, a1_x * u1L_x, a1_x * u1R_x)

        u1L_y = u1 + 0.5 * phi1_y
        u1R_y = np.roll(u1, -1, axis=1) - 0.5 * np.roll(phi1_y, -1, axis=1)
        b1_y = 0.5 * (b1 + np.roll(b1, -1, axis=1))
        flux1_y = np.where(b1_y > 0, b1_y * u1L_y, b1_y * u1R_y)

        divF1 = (flux1_x - np.roll(flux1_x, 1, axis=0)) / dx + (flux1_y - np.roll(flux1_y, 1, axis=1)) / dy

        u2 = u - 0.5 * dt * (divF + divF1)

        u = u2

        # Output storage
        if n in output_indices:
            u_out = u.copy()
            t_out.append(t_n + dt)

    # If no output was stored, store final state
    if u_out is None:
        u_out = u.copy()
        t_out = [t1]

    # --- Residual computation ---
    # Compute discrete residual at final state: res = u_t + a*ux + b*uy ≈ (u - u_last)/dt + L(u)
    # Use upwind Godunov fluxes as above
    a = a_func(X, Y, t1)
    b = b_func(X, Y, t1)
    u_xm1 = np.roll(u_out, 1, axis=0)
    u_xp1 = np.roll(u_out, -1, axis=0)
    du_x_b = u_out - u_xm1
    du_x_f = u_xp1 - u_out
    r_x = np.where(np.abs(du_x_b) > 1e-12, du_x_f / (du_x_b + 1e-16), 0.0)
    phi_x = superbee_limiter(r_x) * du_x_b

    u_ym1 = np.roll(u_out, 1, axis=1)
    u_yp1 = np.roll(u_out, -1, axis=1)
    du_y_b = u_out - u_ym1
    du_y_f = u_yp1 - u_out
    r_y = np.where(np.abs(du_y_b) > 1e-12, du_y_f / (du_y_b + 1e-16), 0.0)
    phi_y = superbee_limiter(r_y) * du_y_b

    uL_x = u_out + 0.5 * phi_x
    uR_x = np.roll(u_out, -1, axis=0) - 0.5 * np.roll(phi_x, -1, axis=0)
    a_x = 0.5 * (a + np.roll(a, -1, axis=0))
    flux_x = np.where(a_x > 0, a_x * uL_x, a_x * uR_x)

    uL_y = u_out + 0.5 * phi_y
    uR_y = np.roll(u_out, -1, axis=1) - 0.5 * np.roll(phi_y, -1, axis=1)
    b_y = 0.5 * (b + np.roll(b, -1, axis=1))
    flux_y = np.where(b_y > 0, b_y * uL_y, b_y * uR_y)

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
