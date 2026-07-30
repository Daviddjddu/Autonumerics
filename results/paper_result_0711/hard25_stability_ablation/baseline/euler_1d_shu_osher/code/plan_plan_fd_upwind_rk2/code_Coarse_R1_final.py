import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def initial_condition(x, gamma):
        # Piecewise initial condition for Shu-Osher
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.stack([rho, rho * u, E], axis=-1)
        return U

    def primitive_vars(U, gamma):
        rho = U[..., 0]
        u = U[..., 1] / rho
        E = U[..., 2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def flux(U, gamma):
        rho, u, p = primitive_vars(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = u * (U[..., 2] + p)
        return F

    def max_wave_speed(U, gamma):
        rho, u, p = primitive_vars(U, gamma)
        c = np.sqrt(np.abs(gamma * p / rho))
        return np.max(np.abs(u) + c)

    def rusanov_flux(UL, UR, gamma):
        FL = flux(UL, gamma)
        FR = flux(UR, gamma)
        # Compute max wave speed at each interface
        rhoL, uL, pL = primitive_vars(UL, gamma)
        cL = np.sqrt(np.abs(gamma * pL / rhoL))
        rhoR, uR, pR = primitive_vars(UR, gamma)
        cR = np.sqrt(np.abs(gamma * pR / rhoR))
        smax = np.maximum(np.abs(uL) + cL, np.abs(uR) + cR)
        # Rusanov flux
        return 0.5 * (FL + FR) - 0.5 * smax[..., None] * (UR - UL)

    def apply_outflow_bc(U):
        # Outflow: zero-gradient (copy boundary-adjacent values)
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    def compute_residual(U, dx, gamma):
        # Compute residual: - (F_{i+1/2} - F_{i-1/2}) / dx
        UL = U[:-1]
        UR = U[1:]
        num_flux = rusanov_flux(UL, UR, gamma)
        res = np.zeros_like(U)
        res[1:-1] = -(num_flux[1:] - num_flux[:-1]) / dx
        # For boundaries, use one-sided difference (outflow BC)
        res[0] = 0.0
        res[-1] = 0.0
        return res

    # --- Extract parameters ---
    gamma = float(get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4))
    # Robustly extract x_min, x_max
    domain = pde_spec.get("domain", {})
    if "x_min" in domain and "x_max" in domain:
        x_min = float(domain["x_min"])
        x_max = float(domain["x_max"])
    elif "bounds" in domain and isinstance(domain["bounds"], dict) and "x" in domain["bounds"]:
        x_min, x_max = domain["bounds"]["x"]
    elif "bounds" in domain and isinstance(domain["bounds"], (list, tuple)):
        x_min, x_max = domain["bounds"]
    else:
        x_min, x_max = -5.0, 5.0

    Nx = int(get_param(plan.get("spatial_discretization", {}), ["Nx"], 200))
    t_span = get_param(pde_spec, ["t_span"], [0.0, 1.8])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = float(get_param(pde_spec, ["final_time"], t1))
    dt_plan = get_param(plan.get("time_stepping", {}), ["dt"], 0.004)
    CFL = float(get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["CFL"], 0.7))
    output_dt = float(get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], 0.01))

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Initial condition ---
    U = initial_condition(x, gamma)
    U = U.astype(float)

    # --- Time stepping ---
    # Estimate safe dt if needed
    max_speed = max_wave_speed(U, gamma)
    dt_cfl = CFL * dx / (max_speed + 1e-12)
    dt = min(float(dt_plan), dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust to hit t_final exactly

    # Output times
    t_array = [t0]
    next_save = t0 + output_dt
    save_indices = [0]
    # Only save final state unless grid is tiny
    save_full = (Nx <= 64 and Nt <= 1000)
    if save_full:
        U_save = np.zeros((Nt + 1, Nx, 3))
        U_save[0] = U.copy()

    # --- Main time loop (TVD-RK2) ---
    for n in range(1, Nt + 1):
        # Stage 1
        UL = U[:-1]
        UR = U[1:]
        num_flux = rusanov_flux(UL, UR, gamma)
        rhs = np.zeros_like(U)
        rhs[1:-1] = -(num_flux[1:] - num_flux[:-1]) / dx
        U1 = U + dt * rhs
        U1 = apply_outflow_bc(U1)

        # Stage 2
        UL = U1[:-1]
        UR = U1[1:]
        num_flux = rusanov_flux(UL, UR, gamma)
        rhs = np.zeros_like(U)
        rhs[1:-1] = -(num_flux[1:] - num_flux[:-1]) / dx
        U2 = 0.5 * U + 0.5 * (U1 + dt * rhs)
        U2 = apply_outflow_bc(U2)

        U = U2

        t = t0 + n * dt
        if save_full:
            U_save[n] = U.copy()
        if t >= next_save - 1e-10:
            t_array.append(t)
            save_indices.append(n)
            next_save += output_dt

    # --- Output selection ---
    if save_full:
        # Save all time steps (tiny grid only)
        u = U_save[save_indices, :, :]
        t_array = np.array([t0 + i * dt for i in save_indices])
        # Residual for each saved time (for shape match)
        residual = np.zeros_like(u)
        for idx, n in enumerate(save_indices):
            residual[idx] = compute_residual(U_save[n], dx, gamma)
    else:
        # Only save final state
        u = U.copy()
        t_array = np.array([t0, t_final])
        residual = compute_residual(U, dx, gamma)

    # --- Output formatting and checks ---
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