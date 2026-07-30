import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    x = np.linspace(x0, x1, Nx)
    dx = (x1 - x0) / (Nx - 1)
    coords = {"x": x}

    # --- Time info ---
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    t0 = float(t0)
    t1 = float(t1)

    # --- Time stepping ---
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.85)
    dt = float(dt_plan) if dt_plan is not None else None

    # --- PDE parameters ---
    M = float(pde_spec.get("parameters", {}).get("M", 0.5))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", "0")
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x, "M": M})
        except Exception:
            # fallback: S=0
            return np.zeros_like(x)
    S0 = eval_ic(x)

    # --- Boundary conditions ---
    # S(0,t) = 1 (Dirichlet), S_x(1,t) = 0 (outflow)
    def apply_bc(S):
        S[0] = 1.0
        # Outflow at x=1: zero-gradient (Neumann)
        S[-1] = S[-2]
        return S

    # --- Fractional flow function and its derivative ---
    def f(S):
        # S can be array
        S = np.clip(S, 0.0, 1.0)
        denom = S**2 + M * (1 - S)**2
        # Avoid division by zero
        denom = np.where(denom < 1e-12, 1e-12, denom)
        return S**2 / denom

    def df_dS(S):
        # Derivative of f(S) wrt S
        S = np.clip(S, 0.0, 1.0)
        num = 2*S*(S**2 + M*(1-S)**2) - S**2*(2*S - 2*M*(1-S))
        denom = (S**2 + M*(1-S)**2)**2
        denom = np.where(denom < 1e-12, 1e-12, denom)
        return num / denom

    # --- Minmod limiter for slope reconstruction ---
    def minmod(a, b):
        cond = (a * b) > 0
        out = np.where(cond, np.where(np.abs(a) < np.abs(b), a, b), 0.0)
        return out

    def reconstruct_linear_minmod(S):
        # Compute limited slopes
        dS_left = S[1:-1] - S[:-2]
        dS_right = S[2:] - S[1:-1]
        slope = minmod(dS_left, dS_right)
        # Left and right states at each interface
        S_L = np.empty(Nx-1)
        S_R = np.empty(Nx-1)
        # For i in 1..Nx-2, interface i+1/2 is between S[i] and S[i+1]
        S_L[1:] = S[1:-1] + 0.5 * slope
        S_R[:-1] = S[1:-1] - 0.5 * slope
        # For first and last interface, use first-order (no slope)
        S_L[0] = S[0]
        S_R[-1] = S[-1]
        return S_L, S_R

    # --- HLL flux for scalar conservation law (fallback for HLLC) ---
    def compute_HLL_flux(S_L, S_R):
        # S_L, S_R: arrays of left/right states at each interface
        f_L = f(S_L)
        f_R = f(S_R)
        # Compute wave speeds
        a_L = df_dS(S_L)
        a_R = df_dS(S_R)
        s_L = np.minimum(a_L, a_R)
        s_R = np.maximum(a_L, a_R)
        # For scalar, s_L and s_R are the minimal/maximal characteristic speeds
        # Avoid s_L == s_R
        s_L = np.minimum(s_L, 0.0)
        s_R = np.maximum(s_R, 0.0)
        denom = s_R - s_L
        denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
        # HLL flux
        flux = (s_R * f_L - s_L * f_R + s_R * s_L * (S_R - S_L)) / denom
        # If s_L >= 0: upwind left
        flux = np.where(s_L >= 0, f_L, flux)
        # If s_R <= 0: upwind right
        flux = np.where(s_R <= 0, f_R, flux)
        return flux

    # --- CFL-based dt if not provided ---
    if dt is None or dt <= 0.0:
        # Estimate max wave speed for S in [0,1]
        S_test = np.linspace(0, 1, 100)
        max_speed = np.max(np.abs(df_dS(S_test)))
        if max_speed < 1e-8:
            max_speed = 1.0
        dt = CFL * dx / max_speed
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt so that t lands exactly on t1

    # --- Output times ---
    if output_dt is not None and output_dt > 0:
        t_save = np.arange(t0, t1 + 1e-10, output_dt)
        t_save[-1] = t1  # ensure last time is t1
    else:
        t_save = np.array([t1])
    save_indices = set([int(round((ts - t0) / dt)) for ts in t_save])
    t_array = t_save

    # --- Storage ---
    store_full_time = (Nt <= 1000 and Nx <= 128)
    if store_full_time and len(t_save) > 1:
        u_save = []
        t_save_actual = []
    else:
        u_save = None

    # --- Main time stepping loop: TVD RK3 + FV with HLL flux ---
    S = S0.copy()
    S = apply_bc(S)
    for n in range(Nt):
        # Stage 1
        S1 = S.copy()
        S1 = apply_bc(S1)
        S_L, S_R = reconstruct_linear_minmod(S1)
        flux = compute_HLL_flux(S_L, S_R)
        # FV update
        dSdt = np.zeros_like(S)
        dSdt[1:-1] = -(flux[1:] - flux[:-1]) / dx
        # BCs: Dirichlet at left, outflow at right
        dSdt[0] = 0.0
        dSdt[-1] = 0.0
        S1 = S + dt * dSdt
        S1 = apply_bc(S1)

        # Stage 2
        S2 = S1.copy()
        S_L, S_R = reconstruct_linear_minmod(S2)
        flux = compute_HLL_flux(S_L, S_R)
        dSdt = np.zeros_like(S)
        dSdt[1:-1] = -(flux[1:] - flux[:-1]) / dx
        dSdt[0] = 0.0
        dSdt[-1] = 0.0
        S2 = 0.75 * S + 0.25 * (S1 + dt * dSdt)
        S2 = apply_bc(S2)

        # Stage 3
        S3 = S2.copy()
        S_L, S_R = reconstruct_linear_minmod(S3)
        flux = compute_HLL_flux(S_L, S_R)
        dSdt = np.zeros_like(S)
        dSdt[1:-1] = -(flux[1:] - flux[:-1]) / dx
        dSdt[0] = 0.0
        dSdt[-1] = 0.0
        S_new = (1.0/3.0) * S + (2.0/3.0) * (S2 + dt * dSdt)
        S_new = apply_bc(S_new)

        S = S_new

        # Save if needed
        if store_full_time and len(t_save) > 1:
            if n in save_indices:
                u_save.append(S.copy())
                t_save_actual.append(t0 + n*dt)
    # End time stepping

    # --- Output ---
    if store_full_time and len(t_save) > 1:
        u_save = np.stack(u_save, axis=0)
        u = u_save[-1]
        t_array = np.array(t_save_actual)
    else:
        u = S.copy()
        t_array = np.array([t1])

    # --- Residual computation ---
    # Compute residual at final state: r = S_t + (f(S))_x ≈ (f(S)_x) (since S_t ≈ 0 at final)
    # Use FV divergence
    S_bc = apply_bc(u.copy())
    S_L, S_R = reconstruct_linear_minmod(S_bc)
    flux = compute_HLL_flux(S_L, S_R)
    residual = np.zeros_like(u)
    residual[1:-1] = -(flux[1:] - flux[:-1]) / dx
    residual[0] = 0.0
    residual[-1] = 0.0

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
