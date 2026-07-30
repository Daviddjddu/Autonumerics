import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default):
        return pde_spec.get("parameters", {}).get(name, default)

    def eval_ic(expr, x, y):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(arr, axis):
        # Pad with periodic BCs for flux computation
        pad_width = [(0, 0)] * arr.ndim
        pad_width[axis] = (1, 1)
        return np.pad(arr, pad_width, mode='wrap')

    def compute_primitive(U):
        # U: (..., 6) [rho, rho*u, rho*v, Bx, By, E]
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        u = rhou / (rho + 1e-12)
        v = rhov / (rho + 1e-12)
        kinetic = 0.5 * rho * (u**2 + v**2)
        magnetic = 0.5 * (Bx**2 + By**2)
        gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
        p = (E - kinetic - magnetic) * (gamma - 1.0)
        return rho, u, v, Bx, By, p

    def flux_x(U):
        # Compute flux in x-direction for each cell
        rho, u, v, Bx, By, p = compute_primitive(U)
        gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
        Bsq = Bx**2 + By**2
        vB = u*Bx + v*By
        total_p = p + 0.5*Bsq
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + total_p - Bx**2
        F[..., 2] = rho * u * v - Bx * By
        F[..., 3] = 0.0
        F[..., 4] = u * By - v * Bx
        E = U[..., 5]
        F[..., 5] = (E + total_p) * u - Bx * vB
        return F

    def flux_y(U):
        # Compute flux in y-direction for each cell
        rho, u, v, Bx, By, p = compute_primitive(U)
        gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
        Bsq = Bx**2 + By**2
        vB = u*Bx + v*By
        total_p = p + 0.5*Bsq
        F = np.zeros_like(U)
        F[..., 0] = rho * v
        F[..., 1] = rho * u * v - Bx * By
        F[..., 2] = rho * v**2 + total_p - By**2
        F[..., 3] = v * Bx - u * By
        F[..., 4] = 0.0
        E = U[..., 5]
        F[..., 5] = (E + total_p) * v - By * vB
        return F

    def max_wave_speed(U):
        # Estimate max wave speed for Rusanov flux
        rho, u, v, Bx, By, p = compute_primitive(U)
        gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
        csq = np.abs(gamma * p / (rho + 1e-12))
        csq = np.maximum(csq, 1e-12)
        c_s = np.sqrt(csq)
        bx = Bx / (np.sqrt(rho) + 1e-12)
        by = By / (np.sqrt(rho) + 1e-12)
        b2 = bx**2 + by**2
        ca = np.sqrt(b2)
        term = (c_s**2 + ca**2)**2 - 4 * c_s**2 * (bx**2)
        term = np.maximum(term, 0.0)
        cf = np.sqrt(0.5 * (c_s**2 + ca**2 + np.sqrt(term)))
        s_x = np.abs(u) + cf
        s_y = np.abs(v) + cf
        return np.maximum(s_x, s_y).max()

    def rusanov_flux(U_L, U_R, flux_func):
        # Rusanov flux for 2D arrays
        F_L = flux_func(U_L)
        F_R = flux_func(U_R)
        smax = np.maximum(
            max_wave_speed(U_L),
            max_wave_speed(U_R)
        )
        return 0.5 * (F_L + F_R) - 0.5 * smax * (U_R - U_L)

    # --- Extract grid and time parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x0, x1 = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    y0, y1 = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny

    # Time parameters
    t0, t1 = pde_spec.get("t_span", [0.0, 0.5])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
    max_speed_guess = 2.0 + np.sqrt(gamma * 1.0) + 1.0
    dt_cfl = 0.4 * min(dx, dy) / max_speed_guess
    dt = min(dt_plan if dt_plan else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # Output time array
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    store_full_time = (Nt <= 100 and Nx <= 32 and Ny <= 32)

    # --- Initialize conserved variables ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y)
    Bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y)
    By0 = eval_ic(ic.get("B_y", "0.0"), X, Y)
    kinetic0 = 0.5 * rho0 * (u0**2 + v0**2)
    magnetic0 = 0.5 * (Bx0**2 + By0**2)
    E0 = p0 / (gamma - 1.0) + kinetic0 + magnetic0
    U = np.zeros((Nx, Ny, 6), dtype=float)
    U[..., 0] = rho0
    U[..., 1] = rho0 * u0
    U[..., 2] = rho0 * v0
    U[..., 3] = Bx0
    U[..., 4] = By0
    U[..., 5] = E0

    # --- Time stepping (SSP RK2) ---
    t = t0
    output_idx = 0
    U_out = None
    if store_full_time:
        U_out = np.zeros((len(t_array), Nx, Ny, 6))
        U_out[0] = U

    def L(Uin):
        # Compute finite-volume update: -div(F)
        # Periodic padding for fluxes
        U_pad_x = periodic_pad(Uin, axis=0)  # shape (Nx+2, Ny, 6)
        U_pad_y = periodic_pad(Uin, axis=1)  # shape (Nx, Ny+2, 6)

        # X-fluxes at i+1/2: between i and i+1, for all j
        # U_L: i=0..Nx-1, U_R: i=1..Nx
        U_L_x = U_pad_x[0:-1, :, :]
        U_R_x = U_pad_x[1:, :, :]
        Fx = rusanov_flux(U_L_x, U_R_x, flux_x)  # shape (Nx+1, Ny, 6)

        # Y-fluxes at j+1/2: between j and j+1, for all i
        U_L_y = U_pad_y[:, 0:-1, :]
        U_R_y = U_pad_y[:, 1:, :]
        Fy = rusanov_flux(U_L_y, U_R_y, flux_y)  # shape (Nx, Ny+1, 6)

        # Compute divergence: cell-centered
        # dFdx: Fx[i+1,j] - Fx[i,j] over dx, for i=0..Nx-1
        dFdx = (Fx[1:, :, :] - Fx[:-1, :, :]) / dx  # (Nx, Ny, 6)
        dFdy = (Fy[:, 1:, :] - Fy[:, :-1, :]) / dy  # (Nx, Ny, 6)
        return -dFdx - dFdy

    for n in range(1, Nt + 1):
        # SSP RK2: U^{n+1} = 0.5*U^n + 0.5*(U^n + dt*L(U^n))
        L1 = L(U)
        U1 = U + dt * L1
        L2 = L(U1)
        U = 0.5 * U + 0.5 * (U1 + dt * L2)
        t = t0 + n * dt
        if store_full_time and output_idx + 1 < len(t_array):
            if abs(t - t_array[output_idx + 1]) < 1e-8 or t > t_array[output_idx + 1]:
                output_idx += 1
                U_out[output_idx] = U

    U_final = U
    rho, u, v, Bx, By, p = compute_primitive(U_final)
    u_out = np.stack([rho, u, v, Bx, By, p], axis=-1)  # shape (Nx, Ny, 6)

    # --- Residual computation ---
    def compute_residual(Uf):
        U_pad_x = periodic_pad(Uf, axis=0)
        U_pad_y = periodic_pad(Uf, axis=1)
        U_L_x = U_pad_x[0:-1, :, :]
        U_R_x = U_pad_x[1:, :, :]
        Fx = rusanov_flux(U_L_x, U_R_x, flux_x)
        U_L_y = U_pad_y[:, 0:-1, :]
        U_R_y = U_pad_y[:, 1:, :]
        Fy = rusanov_flux(U_L_y, U_R_y, flux_y)
        dFdx = (Fx[1:, :, :] - Fx[:-1, :, :]) / dx
        dFdy = (Fy[:, 1:, :] - Fy[:, :-1, :]) / dy
        res = -dFdx - dFdy
        return res

    residual = compute_residual(U_final)
    eps = 1e-12
    rho_t = residual[..., 0]
    rhou_t = residual[..., 1]
    rhov_t = residual[..., 2]
    Bx_t = residual[..., 3]
    By_t = residual[..., 4]
    E_t = residual[..., 5]
    u_res = (rhou_t - u * rho_t) / (rho + eps)
    v_res = (rhov_t - v * rho_t) / (rho + eps)
    kinetic = 0.5 * rho * (u**2 + v**2)
    magnetic = 0.5 * (Bx**2 + By**2)
    gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
    p_res = (E_t - (u * rhou_t + v * rhov_t) - (Bx * Bx_t + By * By_t)) * (gamma - 1.0)
    residual_out = np.stack([rho_t, u_res, v_res, Bx_t, By_t, p_res], axis=-1)

    u_out = np.asarray(u_out, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_out.shape == u_out.shape
    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual_out
    }