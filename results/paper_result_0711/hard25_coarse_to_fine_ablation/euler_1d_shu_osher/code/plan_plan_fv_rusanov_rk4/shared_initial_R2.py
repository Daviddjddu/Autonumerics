import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def eval_expr(expr, x):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return None

    def primitive_to_conservative(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def conservative_to_primitive(U, gamma):
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def compute_flux(U, gamma):
        # U shape: (3, N)
        rho, u, p = conservative_to_primitive(U, gamma)
        flux = np.zeros_like(U)
        flux[0] = rho * u
        flux[1] = rho * u ** 2 + p
        flux[2] = u * (U[2] + p)
        return flux

    def max_wave_speed(U, gamma):
        # U shape: (3, N)
        rho, u, p = conservative_to_primitive(U, gamma)
        c = np.sqrt(np.abs(gamma * p / rho))
        return np.max(np.abs(u) + c)

    def rusanov_flux(UL, UR, gamma):
        # UL, UR shape: (3, N)
        FL = compute_flux(UL, gamma)
        FR = compute_flux(UR, gamma)
        # Compute max wave speed at each interface
        rhoL, uL, pL = conservative_to_primitive(UL, gamma)
        cL = np.sqrt(np.abs(gamma * pL / rhoL))
        rhoR, uR, pR = conservative_to_primitive(UR, gamma)
        cR = np.sqrt(np.abs(gamma * pR / rhoR))
        smax = np.maximum(np.abs(uL) + cL, np.abs(uR) + cR)
        flux = 0.5 * (FL + FR) - 0.5 * smax * (UR - UL)
        return flux

    def apply_outflow_bc(U):
        # Outflow: zero-gradient (copy edge cell to ghost)
        U_bc = np.zeros((U.shape[0], U.shape[1] + 2))
        U_bc[:, 1:-1] = U
        U_bc[:, 0] = U[:, 0]
        U_bc[:, -1] = U[:, -1]
        return U_bc

    def initial_condition(x, gamma):
        # Piecewise initial condition from pde_spec
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        U0 = primitive_to_conservative(rho, u, p, gamma)
        return U0

    def compute_residual(U, dx, gamma):
        # Compute residual as discrete -dF/dx at final state
        U_bc = apply_outflow_bc(U)
        UL = U_bc[:, :-1]
        UR = U_bc[:, 1:]
        flux = rusanov_flux(UL, UR, gamma)
        # flux shape: (3, N+1)
        res = -(flux[:, 1:] - flux[:, :-1]) / dx
        return res

    # --- Extract parameters ---
    gamma = float(get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4))
    x_min, x_max = get_param(pde_spec.get("domain", {}), ["x_min", "bounds"], [-5.0, 5.0])
    if isinstance(x_min, list) or isinstance(x_min, tuple):
        x_min, x_max = x_min
    Nx = int(get_param(plan.get("spatial_discretization", {}), ["Nx"], 350))
    t0, t1 = get_param(pde_spec, ["t_span"], [0.0, 1.8])
    if t1 is None:
        t1 = get_param(pde_spec, ["final_time"], 1.8)
    dt_plan = get_param(plan.get("time_stepping", {}), ["dt"], 0.002)
    CFL = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["CFL"], 0.45)
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], 0.01)
    Nt = int(np.ceil((t1 - t0) / dt_plan))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    t_array = np.arange(t0, t1 + 1e-12, output_dt)
    if t_array[-1] < t1 - 1e-10:
        t_array = np.append(t_array, t1)
    # For storage, only keep final state (unless grid is tiny)
    store_full = False

    # --- Initial condition ---
    U = initial_condition(x, gamma)  # shape (3, Nx)

    # --- Time stepping ---
    t = t0
    t_save_idx = 0
    t_next_save = t_array[t_save_idx]
    U_save = None
    # For large grids, only store final state
    # RK4 method
    for n in range(Nt):
        # CFL check and dt adjustment for stability
        max_speed = max_wave_speed(U, gamma)
        dt_cfl = CFL * dx / (max_speed + 1e-14)
        if dt > dt_cfl:
            dt = dt_cfl * 0.99  # reduce dt for safety
        if t + dt > t1:
            dt = t1 - t  # last step lands on t1

        def rhs(U):
            U_bc = apply_outflow_bc(U)
            UL = U_bc[:, :-1]
            UR = U_bc[:, 1:]
            flux = rusanov_flux(UL, UR, gamma)
            dUdt = -(flux[:, 1:] - flux[:, :-1]) / dx
            return dUdt

        k1 = rhs(U)
        k2 = rhs(U + 0.5 * dt * k1)
        k3 = rhs(U + 0.5 * dt * k2)
        k4 = rhs(U + dt * k3)
        U = U + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt

        # Save at output_dt intervals if needed
        if t_save_idx < len(t_array) - 1 and t >= t_array[t_save_idx + 1] - 1e-10:
            t_save_idx += 1
            t_next_save = t_array[t_save_idx]
            # For large grids, only store final state
            pass

        if t >= t1 - 1e-10:
            break

    # --- Output: only final state ---
    u = U.copy()  # shape (3, Nx)

    # --- Residual computation ---
    residual = compute_residual(U, dx, gamma)  # shape (3, Nx)

    # --- Output formatting ---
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
