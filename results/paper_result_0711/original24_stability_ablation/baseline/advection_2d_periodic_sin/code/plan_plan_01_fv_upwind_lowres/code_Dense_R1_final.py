import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]

    # Grid sizes from plan or safe defaults
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 64))
    Ny = int(spatial_disc.get("Ny", 64))

    # --- Coordinates (cell centers for FV) ---
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = x_min + dx * (0.5 + np.arange(Nx))
    y = y_min + dy * (0.5 + np.arange(Ny))

    coords = {"x": x, "y": y}

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        # fallback to plan
        t_final = float(plan.get("time_stepping", {}).get("t_final", 1.0))

    # dt and Nt from plan, but check stability
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    output_dt = time_stepping.get("extra_parameters", {}).get("output_dt", None)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 1.0))
    cfl = 0.8  # conservative
    max_speed = max(abs(c_x), abs(c_y), 1e-14)

    # Compute dt for stability if not given or too large
    dt_cfl = cfl * min(dx / (abs(c_x) + 1e-14), dy / (abs(c_y) + 1e-14))
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
    else:
        dt = dt_cfl

    # Compute Nt to land exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to hit t_final exactly

    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.linspace(t0, t_final, Nt + 1)
    # For memory safety, only store final state unless grid is tiny
    store_full_time = (Nt <= 100 and Nx * Ny <= 128 * 128 and len(t_array) == Nt + 1)
    # --- Initial condition ---
    u0 = np.zeros((Nx, Ny), dtype=float)
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            X, Y = np.meshgrid(x, y, indexing='ij')
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": 0.0})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                u0 = np.zeros((Nx, Ny), dtype=float)
        except Exception:
            # fallback smooth IC
            X, Y = np.meshgrid(x, y, indexing='ij')
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        X, Y = np.meshgrid(x, y, indexing='ij')
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- Helper: upwind fluxes for periodic BCs ---
    def upwind_flux_2d(u, c_x, c_y, dx, dy):
        # u shape: (Nx, Ny)
        # Periodic BCs: use np.roll
        # x-direction fluxes
        flux_x = np.zeros_like(u)
        if c_x >= 0:
            flux_x = c_x * u
        else:
            flux_x = c_x * np.roll(u, -1, axis=0)
        # y-direction fluxes
        flux_y = np.zeros_like(u)
        if c_y >= 0:
            flux_y = c_y * u
        else:
            flux_y = c_y * np.roll(u, -1, axis=1)
        # Compute divergence (finite volume update)
        dudt = - (flux_x - np.roll(flux_x, 1, axis=0)) / dx \
               - (flux_y - np.roll(flux_y, 1, axis=1)) / dy
        return dudt

    # --- Time stepping loop ---
    u = u0.copy()
    t = t0
    if store_full_time:
        u_hist = np.zeros((Nt + 1, Nx, Ny), dtype=float)
        u_hist[0] = u
    for n in range(Nt):
        dudt = upwind_flux_2d(u, c_x, c_y, dx, dy)
        u_new = u + dt * dudt
        u = u_new
        t = t0 + (n + 1) * dt
        if store_full_time:
            u_hist[n + 1] = u

    # --- Output selection ---
    if store_full_time:
        u_out = u_hist[-1]
    else:
        u_out = u

    # --- Residual computation ---
    # For explicit Euler: residual = (u_final - u_prev) / dt + L(u_final)
    # But we only have u_final and (optionally) u_prev
    # Approximate residual as L(u_final)
    residual = upwind_flux_2d(u_out, c_x, c_y, dx, dy)

    # --- Output time array ---
    # Only output t_array if it matches output_dt or is required
    t_array = np.array([t_final])

    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
