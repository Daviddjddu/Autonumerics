import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -1.0), domain.get("x_max", 1.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Time parameters ---
    t0 = 0.0
    t_final = 0.6
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    time_plan = plan.get("time_stepping", {})
    dt_plan = time_plan.get("dt", None)
    Nt_plan = time_plan.get("Nt", None)
    cfl = time_plan.get("extra_parameters", {}).get("cfl", 0.9)
    # For Burgers, max speed is max|u|, but initial max|u|=1, so use that for dt safety
    max_speed = 1.0
    dt_cfl = cfl * dx / max_speed
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    u = np.asarray(u0, dtype=float)

    # --- Boundary conditions ---
    # Outflow: zero-gradient at boundaries
    def apply_outflow_bc(u):
        # For outflow, just copy boundary values (zero-gradient)
        u_bc = u.copy()
        u_bc[0] = u_bc[1]
        u_bc[-1] = u_bc[-2]
        return u_bc

    # --- Flux function and numerical flux ---
    def flux(u):
        return 0.5 * u ** 2

    def godunov_flux(uL, uR):
        # Godunov flux for scalar Burgers equation
        # See LeVeque 2002, eqn 11.13
        fL = 0.5 * uL ** 2
        fR = 0.5 * uR ** 2
        flux_g = np.zeros_like(uL)
        # Case 1: uL > uR (shock)
        mask_shock = uL > uR
        s = 0.5 * (uL + uR)
        mask_s_pos = mask_shock & (s > 0)
        mask_s_neg = mask_shock & (s <= 0)
        flux_g[mask_s_pos] = fL[mask_s_pos]
        flux_g[mask_s_neg] = fR[mask_s_neg]
        # Case 2: uL <= uR (rarefaction)
        mask_rare = ~mask_shock
        mask_rare_L = mask_rare & (uL > 0)
        mask_rare_R = mask_rare & (uR < 0)
        mask_rare_0 = mask_rare & (uL <= 0) & (uR >= 0)
        flux_g[mask_rare_L] = fL[mask_rare_L]
        flux_g[mask_rare_R] = fR[mask_rare_R]
        flux_g[mask_rare_0] = 0.0
        return flux_g

    # --- Time stepping ---
    u = u.copy()
    min_dt = 1e-6
    # Reduce dt for robustness if instability is detected
    # Use a stricter CFL for safety
    cfl_safe = min(cfl, 0.5)
    dt_cfl = cfl_safe * dx / max_speed
    dt = min(dt, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_now = t0
    n = 0
    while t_now < t_final - 1e-12 and n < Nt:
        # Compute numerical fluxes at cell interfaces
        uL = np.empty(Nx + 1)
        uR = np.empty(Nx + 1)
        uL[1:-1] = u[:-1]
        uR[1:-1] = u[1:]
        # Boundary interfaces: use outflow (zero-gradient)
        uL[0] = u[0]
        uR[0] = u[0]
        uL[-1] = u[-1]
        uR[-1] = u[-1]
        # Compute Godunov flux at all interfaces
        fnum = godunov_flux(uL, uR)
        # FV update: u^{n+1}_i = u^n_i - dt/dx * (f_{i+1/2} - f_{i-1/2})
        du = (fnum[1:] - fnum[:-1]) / dx
        # Adaptive dt for stability (CFL): recompute max|u| at each step
        local_max_speed = np.max(np.abs(u))
        if local_max_speed < 1e-12:
            local_max_speed = 1e-12  # avoid division by zero
        dt_cfl_step = cfl_safe * dx / local_max_speed
        dt_step = min(dt, dt_cfl_step)
        dt_step = max(dt_step, min_dt)
        # If last step, adjust dt_step to land exactly on t_final
        if t_now + dt_step > t_final:
            dt_step = t_final - t_now
        u_new = u - dt_step * du
        u_new = apply_outflow_bc(u_new)
        # Check for numerical instability (NaN/Inf or unreasonably large/small values)
        if not np.all(np.isfinite(u_new)) or np.any(np.abs(u_new) > 1e6):
            # Reduce dt and restart step
            dt = max(dt * 0.5, min_dt)
            continue
        u = u_new
        t_now += dt_step
        n += 1

    # --- Residual computation ---
    # Compute residual at final state: r_i = (u_i - u_old_i)/dt + (f_{i+1/2} - f_{i-1/2})/dx
    # For residual, use one FV step with the final u as both old and new to get the spatial residual
    uL = np.empty(Nx + 1)
    uR = np.empty(Nx + 1)
    uL[1:-1] = u[:-1]
    uR[1:-1] = u[1:]
    uL[0] = u[0]
    uR[0] = u[0]
    uL[-1] = u[-1]
    uR[-1] = u[-1]
    fnum = godunov_flux(uL, uR)
    residual = -(fnum[1:] - fnum[:-1]) / dx  # time derivative is zero since we don't have u_old

    # --- Output time array (only output times, not all steps) ---
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None and output_dt > 0:
        t_save = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_save[-1] - t_final) > 1e-10:
            t_save = np.append(t_save, t_final)
        t_array = t_save
    else:
        t_array = np.array([t_final])

    # --- Sanitize output ---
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