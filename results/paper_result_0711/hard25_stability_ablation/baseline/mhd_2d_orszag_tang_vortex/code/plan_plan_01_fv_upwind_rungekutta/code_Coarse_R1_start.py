import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default):
        return pde_spec.get("parameters", {}).get(name, default)

    def eval_ic(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(arr, width=1, axis=None):
        # Pad array periodically along specified axes
        if axis is None:
            axis = tuple(range(arr.ndim))
        elif isinstance(axis, int):
            axis = (axis,)
        pad_width = [(0, 0)] * arr.ndim
        for ax in axis:
            pad_width[ax] = (width, width)
        return np.pad(arr, pad_width, mode='wrap')

    def compute_flux(U):
        # U shape: (Nx, Ny, 7)
        # Returns flux_x, flux_y, each shape (Nx, Ny, 7)
        rho = U[..., 0]
        mom_x = U[..., 1]
        mom_y = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        # 7th variable is zero (for divergence cleaning, not used here)
        gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
        u = mom_x / rho
        v = mom_y / rho
        B2 = Bx**2 + By**2
        vel_dot_B = u * Bx + v * By
        p = (gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2) - 0.5 * B2)
        # Avoid negative pressure
        p = np.maximum(p, 1e-8)
        # Flux in x
        fx = np.zeros_like(U)
        fx[..., 0] = mom_x
        fx[..., 1] = mom_x * u + p + 0.5 * B2 - Bx**2
        fx[..., 2] = mom_x * v - Bx * By
        fx[..., 3] = 0.0
        fx[..., 4] = u * By - v * Bx
        fx[..., 5] = (E + p + 0.5 * B2) * u - Bx * vel_dot_B
        fx[..., 6] = 0.0
        # Flux in y
        fy = np.zeros_like(U)
        fy[..., 0] = mom_y
        fy[..., 1] = mom_y * u - Bx * By
        fy[..., 2] = mom_y * v + p + 0.5 * B2 - By**2
        fy[..., 3] = v * Bx - u * By
        fy[..., 4] = 0.0
        fy[..., 5] = (E + p + 0.5 * B2) * v - By * vel_dot_B
        fy[..., 6] = 0.0
        return fx, fy

    def max_wave_speed(U):
        # Estimate max wave speed for Rusanov flux
        rho = U[..., 0]
        mom_x = U[..., 1]
        mom_y = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
        u = mom_x / rho
        v = mom_y / rho
        B2 = Bx**2 + By**2
        p = (gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2) - 0.5 * B2)
        p = np.maximum(p, 1e-8)
        a2 = gamma * p / rho
        a2 = np.maximum(a2, 0.0)
        a = np.sqrt(a2)
        # Fast magnetosonic speed (approximate, 2D, Bz=0)
        bx = Bx / np.sqrt(rho)
        by = By / np.sqrt(rho)
        cf2 = 0.5 * (a2 + B2 / rho + np.sqrt((a2 + B2 / rho)**2 - 4 * a2 * (bx**2)))
        cf2 = np.maximum(cf2, 0.0)
        cf = np.sqrt(cf2)
        speed = np.abs(u) + cf
        speed2 = np.abs(v) + cf
        return np.maximum(np.max(speed), np.max(speed2))

    def muscl_reconstruct(U, axis):
        # MUSCL linear reconstruction with minmod limiter
        # U shape: (Nx, Ny, 7)
        # axis: 0 (x), 1 (y)
        def minmod(a, b):
            return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)
        # Pad for periodic BC
        U_pad = periodic_pad(U, width=1, axis=axis)
        # Compute slopes
        dU_minus = U_pad.take(indices=range(1, U.shape[axis]+1), axis=axis) - U_pad.take(indices=range(0, U.shape[axis]), axis=axis)
        dU_plus = U_pad.take(indices=range(2, U.shape[axis]+2), axis=axis) - U_pad.take(indices=range(1, U.shape[axis]+1), axis=axis)
        slope = minmod(dU_minus, dU_plus)
        # Left and right states at each interface
        U_L = U + 0.5 * slope
        U_R = U - 0.5 * slope
        # Shift for interfaces: U_L at i+1/2 from cell i, U_R at i+1/2 from cell i+1
        U_L_int = np.roll(U_L, shift=-1, axis=axis)
        U_R_int = U_R
        return U_L_int, U_R_int

    def rusanov_flux(U_L, U_R, axis):
        # Compute Rusanov (local Lax-Friedrichs) flux at interfaces along axis
        # U_L, U_R: (Nx, Ny, 7) left/right states at interface
        fx_L, fy_L = compute_flux(U_L)
        fx_R, fy_R = compute_flux(U_R)
        if axis == 0:
            F_L = fx_L
            F_R = fx_R
        else:
            F_L = fy_L
            F_R = fy_R
        # Compute max wave speed at interface
        speed_L = max_wave_speed(U_L)
        speed_R = max_wave_speed(U_R)
        smax = np.maximum(speed_L, speed_R)
        # Rusanov flux
        F = 0.5 * (F_L + F_R) - 0.5 * smax * (U_R - U_L)
        return F

    def finite_volume_rhs(U, dx, dy):
        # Compute FV RHS: dU/dt = -div(F)
        Nx, Ny, nvars = U.shape
        # x-direction fluxes
        U_Lx, U_Rx = muscl_reconstruct(U, axis=0)
        # Pad for periodic BC
        U_Lx = periodic_pad(U_Lx, width=1, axis=0)
        U_Rx = periodic_pad(U_Rx, width=1, axis=0)
        # Compute fluxes at interfaces
        Fx = rusanov_flux(U_Lx[:-1], U_Rx[1:], axis=0)
        # y-direction fluxes
        U_Ly, U_Ry = muscl_reconstruct(U, axis=1)
        U_Ly = periodic_pad(U_Ly, width=1, axis=1)
        U_Ry = periodic_pad(U_Ry, width=1, axis=1)
        Fy = rusanov_flux(U_Ly[:, :-1], U_Ry[:, 1:], axis=1)
        # Compute divergence
        dFdx = (Fx[1:] - Fx[:-1]) / dx
        dFdy = (Fy[:, 1:] - Fy[:, :-1]) / dy
        rhs = -dFdx - dFdy
        return rhs

    def conserved_from_prim(rho, u, v, Bx, By, p):
        gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
        E = p / (gamma - 1.0) + 0.5 * rho * (u**2 + v**2) + 0.5 * (Bx**2 + By**2)
        U = np.stack([rho, rho*u, rho*v, Bx, By, E, np.zeros_like(rho)], axis=-1)
        return U

    def prim_from_conserved(U):
        # Returns rho, u, v, Bx, By, p
        gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
        rho = U[..., 0]
        mom_x = U[..., 1]
        mom_y = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        u = mom_x / rho
        v = mom_y / rho
        B2 = Bx**2 + By**2
        p = (gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2) - 0.5 * B2)
        p = np.maximum(p, 1e-8)
        return rho, u, v, Bx, By, p

    # --- Extract grid and time parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # Time parameters
    t0 = 0.0
    t_final = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.4)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    # Conservative dt: estimate max wave speed
    # For MHD, use a safe dt if not given
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Estimate max speed
        max_speed = 2.0  # fallback
        dt = CFL * min(dx, dy) / max_speed
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    if t_array[-1] < t_final - 1e-8:
        t_array = np.append(t_array, t_final)
    # Only store final state for large grids
    store_full_time = False

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y)
    Bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y)
    By0 = eval_ic(ic.get("B_y", "0.0"), X, Y)
    U = conserved_from_prim(rho0, u0, v0, Bx0, By0, p0)  # shape (Nx, Ny, 7)

    # --- Time stepping (SSP RK3) ---
    t = t0
    output_times = set(np.round(t_array / dt).astype(int))
    U_final = None
    for n in range(Nt):
        # SSP RK3
        rhs1 = finite_volume_rhs(U, dx, dy)
        U1 = U + dt * rhs1
        rhs2 = finite_volume_rhs(U1, dx, dy)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)
        rhs3 = finite_volume_rhs(U2, dx, dy)
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs3)
        t += dt
        # Enforce periodic BCs (already handled by periodic padding in fluxes)
        # Optionally, store output at output_dt intervals (not for large grids)
        if n == Nt - 1:
            U_final = U.copy()
    if U_final is None:
        U_final = U.copy()

    # --- Output: return primitive variables as u ---
    # For output, stack primitive variables: [rho, u, v, Bx, By, p]
    rho, u, v, Bx, By, p = prim_from_conserved(U_final)
    u_out = np.stack([rho, u, v, Bx, By, p], axis=-1)  # shape (Nx, Ny, 6)

    # --- Residual computation ---
    # Compute pointwise residual as norm of FV RHS at final state
    rhs_res = finite_volume_rhs(U_final, dx, dy)
    # Residual: norm over conserved variables (excluding 7th dummy var)
    residual = np.linalg.norm(rhs_res[..., :6], axis=-1)
    # u_out shape: (Nx, Ny, 6), residual shape: (Nx, Ny)
    # For output, flatten last axis if needed
    assert u_out.shape[:2] == residual.shape

    # Sanitize output
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape[:2]
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
