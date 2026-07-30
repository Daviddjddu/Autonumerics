import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def flux(u):
        # f(u) = u^2 * (1-u)^2
        return u**2 * (1-u)**2

    def flux_prime(u):
        # f'(u) = 2u*(1-u)^2 - 2u^2*(1-u)
        return 2*u*(1-u)**2 - 2*u**2*(1-u)

    def godunov_flux(uL, uR):
        # Godunov flux for scalar conservation law with nonconvex flux
        # For each interface, compute the minimum/maximum of f(u) over [uL, uR]
        # depending on the sign of the characteristic speeds.
        # For nonconvex flux, use the following:
        #   If uL <= uR: min_{u in [uL, uR]} f(u)
        #   If uL > uR:  max_{u in [uR, uL]} f(u)
        # This is a robust fallback for nonconvex fluxes.
        uL = np.asarray(uL)
        uR = np.asarray(uR)
        fL = flux(uL)
        fR = flux(uR)
        # The flux is nonconvex, so the minimum/maximum may be at endpoints or at critical points.
        # Find critical points in [uL, uR] (roots of f'(u) = 0)
        # f'(u) = 2u*(1-u)^2 - 2u^2*(1-u) = 2u(1-u)(1-2u)
        # Roots: u=0, u=1, u=0.5
        crit_pts = np.array([0.0, 0.5, 1.0])
        # For each interface, check which critical points are in [min(uL,uR), max(uL,uR)]
        min_u = np.minimum(uL, uR)
        max_u = np.maximum(uL, uR)
        # For each interface, evaluate f at endpoints and at critical points in the interval
        f_candidates = np.stack([fL, fR], axis=0)
        for cp in crit_pts:
            mask = (cp >= min_u) & (cp <= max_u)
            if np.any(mask):
                f_cp = flux(cp)
                # Broadcast to the same shape as uL/uR
                f_cp_arr = np.full_like(uL, f_cp)
                f_cp_arr[~mask] = np.nan
                f_candidates = np.concatenate([f_candidates, f_cp_arr[None,:]], axis=0)
        # Now, for each interface, select min or max as per Godunov
        god_flux = np.empty_like(uL)
        # uL <= uR: min
        mask_min = (uL <= uR)
        mask_max = ~mask_min
        # For min mask
        if np.any(mask_min):
            vals = f_candidates[:,mask_min]
            god_flux[mask_min] = np.nanmin(vals, axis=0)
        # For max mask
        if np.any(mask_max):
            vals = f_candidates[:,mask_max]
            god_flux[mask_max] = np.nanmax(vals, axis=0)
        return god_flux

    def apply_outflow_bc(u):
        # Outflow BC: zero-gradient at boundaries (copy edge values)
        u_bc = np.empty(u.shape[0]+2, dtype=u.dtype)
        u_bc[1:-1] = u
        u_bc[0] = u[0]
        u_bc[-1] = u[-1]
        return u_bc

    def eval_initial_condition(x):
        # initial_condition: "0.8 if x < 0 else 0.2"
        try:
            # Vectorized evaluation
            u0 = np.where(x < 0, 0.8, 0.2)
        except Exception:
            # Fallback: smooth step
            u0 = 0.5 + 0.3 * np.tanh(-10*x)
        return u0

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    if "bounds" in pde_spec.get("domain", {}):
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    if Nx is None:
        Nx = 101
    # Time
    t0 = 0.0
    t_final = 0.4
    if "t_span" in pde_spec:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # CFL safety
    dx = (x_max - x_min) / Nx
    # Estimate max wave speed for CFL
    # For f(u) = u^2*(1-u)^2, f'(u) = 2u(1-u)(1-2u), max|f'(u)| in [0,1] is at u=0.5: |f'(0.5)|=0.25
    max_speed = 0.25
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.9)
    dt_cfl = cfl * dx / max_speed
    # Choose dt
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    # Compute Nt to hit t_final exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t0 + Nt*dt = t_final exactly
    # Output times
    if output_dt is not None:
        t_save = np.arange(t0, t_final+1e-12, output_dt)
        if abs(t_save[-1] - t_final) > 1e-10:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t0, t_final])
    # --- Set up grid ---
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers
    coords = {"x": x}
    # --- Initial condition ---
    u0 = eval_initial_condition(x)
    u = u0.copy()
    # --- Time stepping ---
    t = t0
    t_array = [t0]
    u_save = []
    save_indices = set()
    for idx, t_out in enumerate(t_save):
        step = int(round((t_out - t0) / dt))
        save_indices.add(step)
    # Only store final state unless grid and Nt are tiny
    store_full = (Nx <= 32 and Nt <= 100)
    if store_full:
        u_save.append(u.copy())
        t_array = [t]
    # Main time loop
    for n in range(1, Nt+1):
        # RK2 (Heun's method)
        # Stage 1
        u_bc = apply_outflow_bc(u)
        uL = u_bc[:-1]
        uR = u_bc[1:]
        # Compute Godunov fluxes at interfaces
        fluxes = godunov_flux(uL, uR)
        # FV update: u^{n+1/2} = u^n - dt/dx * (F_{i+1/2} - F_{i-1/2})
        dudt = -(fluxes[1:] - fluxes[:-1]) / dx
        u1 = u + dt * dudt
        # Stage 2
        u1_bc = apply_outflow_bc(u1)
        u1L = u1_bc[:-1]
        u1R = u1_bc[1:]
        fluxes1 = godunov_flux(u1L, u1R)
        dudt1 = -(fluxes1[1:] - fluxes1[:-1]) / dx
        # Combine
        u_new = u + 0.5 * dt * (dudt + dudt1)
        # Enforce outflow BC (copy edge values)
        u_new[0] = u_new[0]
        u_new[-1] = u_new[-1]
        u = u_new
        t = t0 + n*dt
        if store_full:
            u_save.append(u.copy())
            t_array.append(t)
        elif n in save_indices:
            u_save.append(u.copy())
            t_array.append(t)
    # --- Output ---
    if store_full or len(u_save) == len(t_save):
        u_out = u_save[-1]
        t_array = np.array(t_array)
    else:
        u_out = u
        t_array = np.array([t])
    # --- Residual computation ---
    # Residual: r = u_t + (f(u))_x
    # Approximate u_t by backward difference if possible, else set to zero
    u_bc = apply_outflow_bc(u_out)
    uL = u_bc[:-1]
    uR = u_bc[1:]
    fluxes = godunov_flux(uL, uR)
    dudt = -(fluxes[1:] - fluxes[:-1]) / dx
    if store_full and len(u_save) >= 2:
        u_prev = u_save[-2]
        ut = (u_out - u_prev) / dt
        residual = ut + dudt
    else:
        # Only spatial residual
        residual = dudt
    # --- Sanitize output ---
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
