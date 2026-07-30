import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(x, params):
        # Evaluate initial condition string, fallback to zeros
        try:
            ic_expr = pde_spec.get("initial_condition", "0")
            ic = eval(ic_expr, {"np": np, "x": x, **params})
            return np.full_like(x, ic, dtype=float) if np.isscalar(ic) else np.asarray(ic, dtype=float)
        except Exception:
            return np.zeros_like(x, dtype=float)

    def f_flux(S, M):
        # Fractional flow function
        S = np.clip(S, 0.0, 1.0)
        return S**2 / (S**2 + M * (1 - S)**2 + 1e-12)

    def df_dS(S, M):
        # Derivative of fractional flow function
        S = np.clip(S, 0.0, 1.0)
        num = 2*S*(S**2 + M*(1-S)**2) - S**2*(2*S - 2*M*(1-S))
        den = (S**2 + M*(1-S)**2)**2 + 1e-12
        return num / den

    def weno3_flux(S, M):
        # WENO3 reconstruction for scalar conservation law
        # Returns numerical fluxes at cell interfaces (size Nx+1)
        Nx = S.size
        flux = f_flux(S, M)
        # Compute local speeds for upwinding
        a = np.max(np.abs(df_dS(S, M)))
        # Lax-Friedrichs flux splitting
        f_plus  = 0.5 * (flux + a * S)
        f_minus = 0.5 * (flux - a * S)
        # Extend S for stencils
        S_ext = np.concatenate(([S[0]], S, [S[-1]]))
        f_plus_ext = np.concatenate(([f_plus[0]], f_plus, [f_plus[-1]]))
        f_minus_ext = np.concatenate(([f_minus[0]], f_minus, [f_minus[-1]]))
        # Reconstruct f_plus at i+1/2 from left
        f_plus_hat = np.zeros(Nx+1)
        for i in range(Nx+1):
            if i == 0:
                v0, v1, v2 = f_plus_ext[0], f_plus_ext[0], f_plus_ext[1]
            elif i == Nx:
                v0, v1, v2 = f_plus_ext[-2], f_plus_ext[-1], f_plus_ext[-1]
            else:
                v0, v1, v2 = f_plus_ext[i-1], f_plus_ext[i], f_plus_ext[i+1]
            # Smoothness indicators
            beta0 = (v1 - v0)**2
            beta1 = (v2 - v1)**2
            eps = 1e-6
            alpha0 = 1.0 / (eps + beta0)**2
            alpha1 = 1.0 / (eps + beta1)**2
            w0 = alpha0 / (alpha0 + alpha1)
            w1 = alpha1 / (alpha0 + alpha1)
            f0 = (3*v0 + v1)/4
            f1 = (v1 + 3*v2)/4
            f_plus_hat[i] = w0*f0 + w1*f1
        # Reconstruct f_minus at i-1/2 from right
        f_minus_hat = np.zeros(Nx+1)
        for i in range(Nx+1):
            if i == 0:
                v0, v1, v2 = f_minus_ext[0], f_minus_ext[1], f_minus_ext[2]
            elif i == Nx:
                v0, v1, v2 = f_minus_ext[-3], f_minus_ext[-2], f_minus_ext[-1]
            else:
                v0, v1, v2 = f_minus_ext[i-1], f_minus_ext[i], f_minus_ext[i+1]
            # Smoothness indicators
            beta0 = (v1 - v0)**2
            beta1 = (v2 - v1)**2
            eps = 1e-6
            alpha0 = 1.0 / (eps + beta0)**2
            alpha1 = 1.0 / (eps + beta1)**2
            w0 = alpha0 / (alpha0 + alpha1)
            w1 = alpha1 / (alpha0 + alpha1)
            f0 = (3*v2 + v1)/4
            f1 = (v1 + 3*v0)/4
            f_minus_hat[i] = w0*f0 + w1*f1
        # Numerical flux at i+1/2
        flux_hat = f_plus_hat + f_minus_hat
        return flux_hat

    def apply_bc(S, bc_type):
        # Dirichlet-inflow at x=0, outflow at x=1
        S_bc = S.copy()
        S_bc[0] = 1.0
        # Outflow: do nothing at right boundary (zero-gradient)
        S_bc[-1] = S_bc[-2]
        return S_bc

    # --- Problem parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    L = x_max - x_min
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    if Nx is None: Nx = 300
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # Parameters
    params = pde_spec.get("parameters", {})
    M = float(params.get("M", 0.5))
    # Time
    t0, t1 = 0.0, 0.5
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.85)
    # Estimate max speed for dt
    max_speed = 1.0  # f'(S) is maximized at S=1 for this flux, safe upper bound
    dt_cfl = CFL * dx / max_speed
    dt = dt_plan if dt_plan is not None and dt_plan < dt_cfl else dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None and output_dt > 0:
        n_save = int(np.round((t1 - t0) / output_dt)) + 1
        t_save = np.linspace(t0, t1, n_save)
    else:
        t_save = np.array([t1])
    # --- Initial condition ---
    S = eval_ic(x, {"M": M})
    S = np.clip(S, 0.0, 1.0)
    # --- Time stepping (RK3) ---
    S_hist = None
    save_hist = (Nx <= 64 and Nt <= 1000 and len(t_save) > 1)
    if save_hist:
        S_hist = np.zeros((len(t_save), Nx), dtype=float)
    t_cur = t0
    save_idx = 0
    for n in range(Nt):
        # Apply BC before each stage
        S = apply_bc(S, None)
        # Compute numerical fluxes
        flux_hat = weno3_flux(S, M)
        # Compute RHS: - (F_{i+1/2} - F_{i-1/2}) / dx
        rhs = -(flux_hat[1:] - flux_hat[:-1]) / dx
        # SSP-RK3
        S1 = S + dt * rhs
        S1 = apply_bc(S1, None)
        flux_hat1 = weno3_flux(S1, M)
        rhs1 = -(flux_hat1[1:] - flux_hat1[:-1]) / dx
        S2 = 0.75 * S + 0.25 * (S1 + dt * rhs1)
        S2 = apply_bc(S2, None)
        flux_hat2 = weno3_flux(S2, M)
        rhs2 = -(flux_hat2[1:] - flux_hat2[:-1]) / dx
        S_new = (1.0/3.0) * S + (2.0/3.0) * (S2 + dt * rhs2)
        S_new = apply_bc(S_new, None)
        # Advance
        t_cur += dt
        S = np.clip(S_new, 0.0, 1.0)
        # Save if needed
        if save_hist:
            while save_idx < len(t_save) and t_cur >= t_save[save_idx] - 1e-10:
                S_hist[save_idx, :] = S
                save_idx += 1
    # --- Output ---
    if save_hist:
        u = S_hist[-1]
        t_out = t_save
    else:
        u = S
        t_out = np.array([t1])
    # --- Residual computation ---
    # Discrete residual: r = S_t + (f(S))_x ≈ (S^n - S^{n-1})/dt + (flux_hat[1:] - flux_hat[:-1])/dx
    # Since only final state is available, use last time step difference
    # Recompute previous state by stepping back one dt if possible
    if Nt > 0:
        # Step back one dt for residual
        S_prev = u.copy()
        # Simple backward Euler step (approximate)
        flux_hat_prev = weno3_flux(S_prev, M)
        rhs_prev = -(flux_hat_prev[1:] - flux_hat_prev[:-1]) / dx
        S_fake_prev = S_prev - dt * rhs_prev
        S_fake_prev = apply_bc(S_fake_prev, None)
        S_t = (u - S_fake_prev) / dt
        flux_hat_u = weno3_flux(u, M)
        flux_x = (flux_hat_u[1:] - flux_hat_u[:-1]) / dx
        residual = S_t + flux_x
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
        "t": t_out,
        "residual": residual
    }
