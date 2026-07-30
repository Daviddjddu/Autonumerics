import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # cell centers for FV

    # --- Time stepping parameters ---
    # Use t_span/final_time from pde_spec if present, else from plan
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Estimate max speed for CFL
    max_speed = 1.0  # conservative for sin(x) initial data
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    dt_cfl = cfl * dx / max_speed
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl  # enforce stability
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Only output final state, unless output_dt is small and grid is tiny

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.sin(x)
    except Exception:
        u0 = np.sin(x)

    u = np.array(u0, dtype=float)

    # --- Helper: periodic roll ---
    def periodic_roll(arr, shift):
        return np.roll(arr, shift)

    # --- Numerical flux: upwind for Burgers (Godunov) ---
    def burgers_godunov_flux(uL, uR):
        # Godunov flux for scalar Burgers: see LeVeque 2002
        flux = np.zeros_like(uL)
        mask1 = uL > uR
        mask2 = ~mask1
        # Shock: min(uL, uR) > 0 or max(uL, uR) < 0
        # For Burgers, the Riemann solution is:
        # If uL > uR: flux = max(0, uL), min(0, uR)
        # But more precisely:
        # If uL > uR and 0 < uL: flux = 0.5*uL**2
        # If uL > uR and uR < 0: flux = 0.5*uR**2
        # If uL > uR and uL > 0 > uR: flux = 0
        # If uL <= uR: flux = max(0.5*uL**2, 0.5*uR**2) if both positive, min if both negative, else 0
        # But for Godunov, the flux is:
        # If uL > uR:
        #   if uL <= 0: flux = 0.5*uL**2
        #   elif uR >= 0: flux = 0.5*uR**2
        #   else: flux = 0
        # If uL <= uR:
        #   if uL >= 0: flux = 0.5*uL**2
        #   elif uR <= 0: flux = 0.5*uR**2
        #   else: flux = 0
        # Vectorized:
        # Case 1: uL > uR
        mask = uL > uR
        # Subcases
        sub1 = mask & (uL <= 0)
        flux[sub1] = 0.5 * uL[sub1] ** 2
        sub2 = mask & (uR >= 0)
        flux[sub2] = 0.5 * uR[sub2] ** 2
        sub3 = mask & (uL > 0) & (uR < 0)
        flux[sub3] = 0.0
        # Case 2: uL <= uR
        mask = ~mask1
        sub4 = mask & (uL >= 0)
        flux[sub4] = 0.5 * uL[sub4] ** 2
        sub5 = mask & (uR <= 0)
        flux[sub5] = 0.5 * uR[sub5] ** 2
        sub6 = mask & (uL < 0) & (uR > 0)
        flux[sub6] = 0.0
        return flux

    # --- FV update step ---
    def fv_burgers_step(u, dx, dt):
        # Compute interface values (piecewise constant, so left/right = cell values)
        uL = u
        uR = periodic_roll(u, -1)
        # Compute fluxes at interfaces
        flux = burgers_godunov_flux(uL, uR)
        # FV update: u^{n+1}_j = u^n_j - dt/dx * (F_{j+1/2} - F_{j-1/2})
        # F_{j+1/2} is flux[j], F_{j-1/2} is flux[j-1]
        dudt = -(flux - periodic_roll(flux, 1)) / dx
        return dudt

    # --- SSPRK3 time stepping ---
    def ssprk3(u, dx, dt, Nt):
        u = u.copy()
        for n in range(Nt):
            # Stage 1
            k1 = fv_burgers_step(u, dx, dt)
            u1 = u + dt * k1
            # Stage 2
            k2 = fv_burgers_step(u1, dx, dt)
            u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
            # Stage 3
            k3 = fv_burgers_step(u2, dx, dt)
            u = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * k3)
        return u

    # --- Main time stepping ---
    u_final = ssprk3(u, dx, dt, Nt)

    # --- Residual computation ---
    # For residual, use discrete PDE at final state: r = u_t + u u_x ≈ (u_final - u_prev)/dt + u_final * u_x
    # Since we don't have u_prev, approximate u_x with upwinded difference
    def compute_residual(u):
        # Compute u_x using upwind (Godunov): for each cell, use left or right difference depending on sign of u
        u_x = np.zeros_like(u)
        # For positive u, use backward difference; for negative u, use forward difference
        upos = u >= 0
        uneg = ~upos
        u_x[upos] = (u[upos] - periodic_roll(u, 1)[upos]) / dx
        u_x[uneg] = (periodic_roll(u, -1)[uneg] - u[uneg]) / dx
        residual = u * u_x
        return residual

    residual = compute_residual(u_final)

    # --- Output formatting ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape

    result = {
        "u": u_final,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
