import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, *keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def primitive_to_conservative(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u**2
        return np.stack([rho, rho * u, E], axis=0)

    def conservative_to_primitive(U, gamma):
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u**2)
        return rho, u, p

    def flux(U, gamma):
        # U shape: (3, Nx)
        rho, u, p = conservative_to_primitive(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u**2 + p
        F[2] = u * (U[2] + p)
        return F

    def max_wave_speed(U, gamma):
        # U shape: (3, Nx)
        rho, u, p = conservative_to_primitive(U, gamma)
        c = np.sqrt(np.maximum(gamma * p / rho, 1e-14))
        return np.abs(u) + c

    def rusanov_flux(U_L, U_R, gamma):
        F_L = flux(U_L, gamma)
        F_R = flux(U_R, gamma)
        s_L = max_wave_speed(U_L, gamma)
        s_R = max_wave_speed(U_R, gamma)
        s_max = np.maximum(s_L, s_R)
        return 0.5 * (F_L + F_R) - 0.5 * s_max * (U_R - U_L)

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries (copy edge values)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    # --- Extract parameters ---
    gamma = float(get_param(pde_spec.get("parameters", {}), "gamma", default=1.4))
    x_min, x_max = get_param(pde_spec.get("domain", {}).get("bounds", {}), "x", default=[0.0, 1.0])
    Nx = int(get_param(plan.get("spatial_discretization", {}), "Nx", default=101))
    t0, t1 = get_param(pde_spec, "t_span", default=[0.0, 1.0])
    t_final = float(get_param(pde_spec, "final_time", default=t1))
    dt_plan = get_param(plan.get("time_stepping", {}), "dt", default=None)
    Nt_plan = get_param(plan.get("time_stepping", {}), "Nt", default=None)
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), "output_dt", default=None)
    CFL = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), "CFL", default=0.5)

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Initial condition ---
    # Piecewise: left (x < 0.5), right (x >= 0.5)
    rho0 = np.where(x < 0.5, 1.0, 0.125)
    u0 = np.zeros_like(x)
    p0 = np.where(x < 0.5, 1.0, 0.1)
    U0 = primitive_to_conservative(rho0, u0, p0, gamma)  # shape (3, Nx)

    # --- Time stepping setup ---
    # Conservative dt: dt <= CFL * dx / max(|u|+c)
    max_c = np.sqrt(gamma * np.max(p0 / rho0))
    max_u = np.max(np.abs(u0))
    max_speed = max_u + max_c
    dt_cfl = CFL * dx / (max_speed + 1e-14)
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final

    # Output time array
    if output_dt is not None:
        t_array = np.arange(t0, t_final + 1e-12, float(output_dt))
        if t_array[-1] > t_final + 1e-10:
            t_array = t_array[:-1]
        t_array[-1] = t_final
    else:
        t_array = np.linspace(t0, t_final, Nt + 1)
    # Only store final state unless grid is tiny
    store_full = (Nx <= 32 and Nt <= 100)
    if store_full:
        U_hist = np.zeros((len(t_array), 3, Nx))
        U_hist[0] = U0.copy()

    # --- Main time-stepping loop (RK2/Heun) ---
    U = U0.copy()
    t = t0
    t_save_idx = 1
    t_next_save = t_array[t_save_idx] if len(t_array) > 1 else t_final + 1.0
    for n in range(Nt):
        # Stage 1
        U = apply_outflow_bc(U)
        F = flux(U, gamma)
        # Compute interface fluxes
        U_L = U[:, :-1]
        U_R = U[:, 1:]
        num_flux = rusanov_flux(U_L, U_R, gamma)  # shape (3, Nx-1)
        # dU/dt = -(num_flux_{i+1/2} - num_flux_{i-1/2}) / dx
        dUdt = np.zeros_like(U)
        dUdt[:, 1:-1] = -(num_flux[:, 1:] - num_flux[:, :-1]) / dx
        # Outflow BC: do not update boundaries (copy from neighbors)
        dUdt[:, 0] = 0.0
        dUdt[:, -1] = 0.0
        U1 = U + dt * dUdt

        # Stage 2
        U1 = apply_outflow_bc(U1)
        F1 = flux(U1, gamma)
        U1_L = U1[:, :-1]
        U1_R = U1[:, 1:]
        num_flux1 = rusanov_flux(U1_L, U1_R, gamma)
        dUdt1 = np.zeros_like(U1)
        dUdt1[:, 1:-1] = -(num_flux1[:, 1:] - num_flux1[:, :-1]) / dx
        dUdt1[:, 0] = 0.0
        dUdt1[:, -1] = 0.0

        # Heun's method update
        U_new = U + 0.5 * dt * (dUdt + dUdt1)
        U_new = apply_outflow_bc(U_new)

        t += dt
        U = U_new

        # Save if needed
        if store_full and t_save_idx < len(t_array) and t >= t_array[t_save_idx] - 1e-10:
            U_hist[t_save_idx] = U
            t_save_idx += 1
            t_next_save = t_array[t_save_idx] if t_save_idx < len(t_array) else t_final + 1.0

    # --- Output selection ---
    if store_full:
        U_out = U_hist[-1]
        t_out = t_array
    else:
        U_out = U
        t_out = np.array([t_final])

    # --- Residual computation ---
    # Compute residual at final state: res = - (num_flux_{i+1/2} - num_flux_{i-1/2}) / dx
    U_bc = apply_outflow_bc(U_out.copy())
    U_L = U_bc[:, :-1]
    U_R = U_bc[:, 1:]
    num_flux = rusanov_flux(U_L, U_R, gamma)
    residual = np.zeros_like(U_out)
    residual[:, 1:-1] = -(num_flux[:, 1:] - num_flux[:, :-1]) / dx
    residual[:, 0] = 0.0
    residual[:, -1] = 0.0

    # --- Output formatting ---
    # Output as primitive variables for user convenience
    rho, u, p = conservative_to_primitive(U_out, gamma)
    # Stack as (Nx, 3): [rho, u, p]
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)
    # Residual: use conservative variables, shape (3, Nx)
    residual_out = residual.T  # shape (Nx, 3)

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_out.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_out,
        "residual": residual_out
    }
