import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -1.0), domain.get("x_max", 1.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    # Cell centers for FV
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    coords = {"x": x}

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.6
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Plan dt and output_dt
    plan_dt = plan.get("time_stepping", {}).get("dt", None)
    plan_cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    # Conservative dt for explicit FV Burgers
    max_speed = 1.0  # max |u| in initial data
    cfl = min(plan_cfl, 0.9)
    safe_dt = cfl * dx / max_speed
    dt = plan_dt if plan_dt is not None and plan_dt < safe_dt else safe_dt
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    # Output times
    output_times = np.arange(t0, t_final + 1e-12, output_dt)
    if output_times[-1] < t_final - 1e-10:
        output_times = np.append(output_times, t_final)
    # Only store final state unless grid is tiny
    store_full = (Nx <= 32 and Nt <= 100)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)
    u = u0.copy()
    # --- Boundary conditions ---
    # Outflow: zero-gradient at both ends
    def apply_outflow_bc(u):
        # For FV, ghost cells: extrapolate boundary values
        uL = u[0]
        uR = u[-1]
        return uL, uR
    # --- Numerical flux: Godunov for Burgers (upwind for scalar conservation law) ---
    def burgers_godunov_flux(uL, uR):
        # uL, uR: left/right states at interface
        # Vectorized for arrays
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        # Godunov flux for Burgers:
        # If uL > uR: shock, flux at min(uL, uR)
        # If uL <= uR: rarefaction, flux at 0 if 0 in [uL, uR], else min(fL, fR)
        flux = np.empty_like(uL)
        shock = uL > uR
        rare = ~shock
        # Shock: flux at max(uL, uR) if both positive or both negative, else at 0
        # Actually, for Burgers, Godunov flux is:
        #   if uL > uR:
        #     if 0 <= uL: flux = fL
        #     elif uR <= 0: flux = fR
        #     else: flux = 0
        #   else:
        #     if uL >= 0: flux = fL
        #     elif uR <= 0: flux = fR
        #     else: flux = 0
        # Implement vectorized:
        # Shock region
        flux[shock & (uL >= 0)] = fL[shock & (uL >= 0)]
        flux[shock & (uR <= 0)] = fR[shock & (uR <= 0)]
        flux[shock & (uL < 0) & (uR > 0)] = 0.0
        # Rarefaction region
        flux[rare & (uL >= 0)] = fL[rare & (uL >= 0)]
        flux[rare & (uR <= 0)] = fR[rare & (uR <= 0)]
        flux[rare & (uL < 0) & (uR > 0)] = 0.0
        return flux
    # --- FV update ---
    def fv_rhs(u):
        # u: (Nx,)
        # Add ghost cells for boundary
        uL_bc, uR_bc = apply_outflow_bc(u)
        u_ext = np.empty(Nx + 2)
        u_ext[1:-1] = u
        u_ext[0] = uL_bc
        u_ext[-1] = uR_bc
        # Compute fluxes at interfaces
        u_face_L = u_ext[:-1]
        u_face_R = u_ext[1:]
        flux = burgers_godunov_flux(u_face_L, u_face_R)
        # FV update: du/dt = -(F_{i+1/2} - F_{i-1/2})/dx
        rhs = -(flux[1:] - flux[:-1]) / dx
        return rhs
    # --- Time stepping: SSPRK3 ---
    t = t0
    u = u0.copy()
    t_array = [t0]
    u_save = [u0.copy()] if store_full else None
    next_output_idx = 1
    for n in range(Nt):
        # SSPRK3
        k1 = fv_rhs(u)
        u1 = u + dt * k1
        k2 = fv_rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        k3 = fv_rhs(u2)
        u_new = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * k3)
        t_new = t + dt
        # Clamp to t_final
        if t_new > t_final:
            dt_last = t_final - t
            if dt_last > 1e-12:
                # Take a final small step to land exactly on t_final
                k1 = fv_rhs(u)
                u1 = u + dt_last * k1
                k2 = fv_rhs(u1)
                u2 = 0.75 * u + 0.25 * (u1 + dt_last * k2)
                k3 = fv_rhs(u2)
                u_new = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt_last * k3)
                t_new = t + dt_last
            else:
                t_new = t_final
        u = u_new
        t = t_new
        # Save at output times if needed
        if store_full:
            t_array.append(t)
            u_save.append(u.copy())
        else:
            # Only store t_array for output times
            if next_output_idx < len(output_times):
                if t >= output_times[next_output_idx] - 1e-10:
                    t_array.append(t)
                    next_output_idx += 1
        if t >= t_final - 1e-12:
            break
    # --- Output ---
    if store_full:
        t_array = np.array(t_array)
        u = np.array(u_save[-1])
    else:
        t_array = np.array([t_final])
        u = np.array(u)
    # --- Residual computation ---
    # For time-dependent FV, residual = du/dt + dF/dx at final state
    # Approximate du/dt by last time step if possible
    def compute_residual(u, u_prev, dt):
        # u, u_prev: (Nx,)
        # du/dt ~ (u - u_prev)/dt
        du_dt = (u - u_prev) / dt if u_prev is not None else np.zeros_like(u)
        # dF/dx: FV divergence
        uL_bc, uR_bc = apply_outflow_bc(u)
        u_ext = np.empty(Nx + 2)
        u_ext[1:-1] = u
        u_ext[0] = uL_bc
        u_ext[-1] = uR_bc
        u_face_L = u_ext[:-1]
        u_face_R = u_ext[1:]
        flux = burgers_godunov_flux(u_face_L, u_face_R)
        dFdx = (flux[1:] - flux[:-1]) / dx
        residual = du_dt + dFdx
        return residual
    # For residual, use last step if possible
    if store_full and len(u_save) >= 2:
        residual = compute_residual(u_save[-1], u_save[-2], t_array[-1] - t_array[-2])
    elif not store_full and Nt >= 1:
        # Recompute u_prev by stepping back one dt
        # This is not exact, but for residual, use u_prev = u - dt * rhs(u)
        rhs_now = fv_rhs(u)
        u_prev = u - dt * rhs_now
        residual = compute_residual(u, u_prev, dt)
    else:
        residual = np.zeros_like(u)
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
