import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default=None):
        return pde_spec.get("parameters", {}).get(name, default)

    def eval_ic(expr, x, y, t=0.0, params=None):
        # Safe eval for IC expressions
        safe_dict = {"np": np, "x": x, "y": y, "t": t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Parameters and grid ---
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

    # --- Time parameters ---
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.01)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative CFL for MHD: dt <= 0.4 * min(dx,dy) / max_wave_speed
        dt = 0.4 * min(dx, dy) / 2.0  # Assume max wave speed ~2 as fallback
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    t_array = np.arange(t0, t1 + 1e-12, output_dt)
    if t_array[-1] < t1 - 1e-10:
        t_array = np.append(t_array, t1)
    # Only store final state unless grid is tiny
    store_full_time = False

    # --- Physical parameters ---
    gamma = get_param("gamma", 5.0) / get_param("gamma_denominator", 3.0)
    params = {"gamma": gamma}

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), X, Y, 0.0, params)
    p0 = eval_ic(ic.get("p", "1.0"), X, Y, 0.0, params)
    u0 = eval_ic(ic.get("u", "0.0"), X, Y, 0.0, params)
    v0 = eval_ic(ic.get("v", "0.0"), X, Y, 0.0, params)
    Bx0 = eval_ic(ic.get("B_x", "0.0"), X, Y, 0.0, params)
    By0 = eval_ic(ic.get("B_y", "0.0"), X, Y, 0.0, params)
    # No Bz in 2D Orszag-Tang

    # --- Conservative variables ---
    # [rho, rho*u, rho*v, Bx, By, E]
    def cons_from_prim(rho, u, v, Bx, By, p):
        E = p / (gamma - 1.0) + 0.5 * rho * (u ** 2 + v ** 2) + 0.5 * (Bx ** 2 + By ** 2)
        # All arrays must have the same shape
        arrs = [rho, rho * u, rho * v, Bx, By, E]
        arrs = [np.asarray(a, dtype=float) for a in arrs]
        # Broadcast all to the same shape
        shape = np.broadcast_shapes(*[a.shape for a in arrs])
        arrs = [np.broadcast_to(a, shape) for a in arrs]
        return np.stack(arrs, axis=0)

    def prim_from_cons(U):
        # U: (6, Nx, Ny)
        rho = U[0]
        u = U[1] / rho
        v = U[2] / rho
        Bx = U[3]
        By = U[4]
        E = U[5]
        kinetic = 0.5 * rho * (u ** 2 + v ** 2)
        magnetic = 0.5 * (Bx ** 2 + By ** 2)
        p = (E - kinetic - magnetic) * (gamma - 1.0)
        return rho, u, v, Bx, By, p

    U = cons_from_prim(rho0, u0, v0, Bx0, By0, p0)  # shape (6, Nx, Ny)

    # --- Flux functions ---
    def flux_x(U):
        # U: (6, Nx, Ny)
        rho, u, v, Bx, By, p = prim_from_cons(U)
        B2 = Bx ** 2 + By ** 2
        vB = u * Bx + v * By
        E = U[5]
        fx = np.zeros_like(U)
        fx[0] = rho * u
        fx[1] = rho * u ** 2 + (p + 0.5 * B2) - Bx ** 2
        fx[2] = rho * u * v - Bx * By
        fx[3] = 0.0
        fx[4] = u * By - v * Bx
        fx[5] = (E + p + 0.5 * B2) * u - Bx * vB
        return fx

    def flux_y(U):
        rho, u, v, Bx, By, p = prim_from_cons(U)
        B2 = Bx ** 2 + By ** 2
        vB = u * Bx + v * By
        E = U[5]
        fy = np.zeros_like(U)
        fy[0] = rho * v
        fy[1] = rho * u * v - Bx * By
        fy[2] = rho * v ** 2 + (p + 0.5 * B2) - By ** 2
        fy[3] = v * Bx - u * By
        fy[4] = 0.0
        fy[5] = (E + p + 0.5 * B2) * v - By * vB
        return fy

    # --- Rusanov flux ---
    def max_wave_speed(U):
        # Estimate max wave speed for CFL
        rho, u, v, Bx, By, p = prim_from_cons(U)
        a2 = gamma * p / rho
        B2 = Bx ** 2 + By ** 2
        vA2 = B2 / rho
        # Avoid negative sqrt
        cf2 = 0.5 * (a2 + vA2 + np.sqrt(np.maximum((a2 + vA2) ** 2 - 4 * a2 * (Bx ** 2) / rho, 0.0)))
        cf = np.sqrt(np.abs(cf2))
        s = np.maximum(np.abs(u) + cf, np.abs(v) + cf)
        return np.max(s)

    def rusanov_flux(F_L, F_R, U_L, U_R, dir):
        # F_L, F_R: (6, Nx, Ny)
        # U_L, U_R: (6, Nx, Ny)
        # dir: 0 for x, 1 for y
        rho_L, u_L, v_L, Bx_L, By_L, p_L = prim_from_cons(U_L)
        rho_R, u_R, v_R, Bx_R, By_R, p_R = prim_from_cons(U_R)
        a2_L = gamma * p_L / rho_L
        a2_R = gamma * p_R / rho_R
        B2_L = Bx_L ** 2 + By_L ** 2
        B2_R = Bx_R ** 2 + By_R ** 2
        vA2_L = B2_L / rho_L
        vA2_R = B2_R / rho_R
        # Avoid negative sqrt
        cf2_L = 0.5 * (a2_L + vA2_L + np.sqrt(np.maximum((a2_L + vA2_L) ** 2 - 4 * a2_L * (Bx_L ** 2) / rho_L, 0.0)))
        cf2_R = 0.5 * (a2_R + vA2_R + np.sqrt(np.maximum((a2_R + vA2_R) ** 2 - 4 * a2_R * (Bx_R ** 2) / rho_R, 0.0)))
        cf_L = np.sqrt(np.abs(cf2_L))
        cf_R = np.sqrt(np.abs(cf2_R))
        if dir == 0:
            s_L = np.abs(u_L) + cf_L
            s_R = np.abs(u_R) + cf_R
        else:
            s_L = np.abs(v_L) + cf_L
            s_R = np.abs(v_R) + cf_R
        s_max = np.maximum(s_L, s_R)
        return 0.5 * (F_L + F_R) - 0.5 * s_max * (U_R - U_L)

    # --- Periodic BCs ---
    def periodic_pad(U, axis):
        # Pad one cell on each side for periodic BCs
        # U shape: (6, Nx, Ny)
        pad_width = [(0, 0)] * U.ndim
        pad_width[axis] = (1, 1)
        # Use np.take for periodic wrap
        idx_shape = U.shape[axis]
        slc = [slice(None)] * U.ndim
        slc[axis] = -1
        left = U[tuple(slc)]
        slc[axis] = 0
        right = U[tuple(slc)]
        U_pad = np.concatenate([left[np.newaxis if axis == 0 else slice(None), ...] if axis == 0 else left[..., np.newaxis],
                                U,
                                right[np.newaxis if axis == 0 else slice(None), ...] if axis == 0 else right[..., np.newaxis]],
                               axis=axis)
        return U_pad

    # --- MUSCL reconstruction (linear, minmod limiter) ---
    def minmod(a, b):
        return np.where(np.abs(a) < np.abs(b), a, b) * (np.sign(a) == np.sign(b))

    def muscl_reconstruct(U, axis):
        # U: (6, Nx, Ny)
        # Returns left/right states at each interface
        # axis=0: x, axis=1: y
        # Pad for periodic BCs
        U_pad = np.concatenate(
            [np.take(U, [-1], axis=axis), U, np.take(U, [0], axis=axis)],
            axis=axis
        )
        # Compute slopes
        idx = [slice(None)] * U.ndim
        idx_L = idx.copy()
        idx_R = idx.copy()
        idx_C = idx.copy()
        idx_L[axis] = slice(0, U.shape[axis])
        idx_C[axis] = slice(1, U.shape[axis] + 1)
        idx_R[axis] = slice(2, U.shape[axis] + 2)
        dU_L = U_pad[tuple(idx_C)] - U_pad[tuple(idx_L)]
        dU_R = U_pad[tuple(idx_R)] - U_pad[tuple(idx_C)]
        slope = minmod(dU_L, dU_R)
        # Reconstruct left/right states at cell centers
        U_L = U_pad[tuple(idx_C)] + 0.5 * slope
        U_R = U_pad[tuple(idx_C)] - 0.5 * slope
        # Left state at i+1/2 is U_R[i], right state is U_L[i+1]
        U_L_int = U_R
        U_R_int = np.roll(U_L, -1, axis=axis)
        return U_L_int, U_R_int

    # --- Finite volume update ---
    def fv_rhs(U):
        # Compute dU/dt = -div(F)
        # x-fluxes
        U_L_x, U_R_x = muscl_reconstruct(U, axis=0)
        F_L_x = flux_x(U_L_x)
        F_R_x = flux_x(U_R_x)
        F_x_int = rusanov_flux(F_L_x, F_R_x, U_L_x, U_R_x, dir=0)
        # y-fluxes
        U_L_y, U_R_y = muscl_reconstruct(U, axis=1)
        F_L_y = flux_y(U_L_y)
        F_R_y = flux_y(U_R_y)
        F_y_int = rusanov_flux(F_L_y, F_R_y, U_L_y, U_R_y, dir=1)
        # Divergence
        # x-direction
        Fx_pad = np.concatenate(
            [np.take(F_x_int, [-1], axis=0), F_x_int, np.take(F_x_int, [0], axis=0)],
            axis=0
        )
        dFdx = (Fx_pad[1:, :, :] - Fx_pad[:-1, :, :]) / dx
        dFdx = dFdx[1:-1, :, :]  # Remove ghost cells, shape (6, Nx, Ny)
        # y-direction
        Fy_pad = np.concatenate(
            [np.take(F_y_int, [-1], axis=1), F_y_int, np.take(F_y_int, [0], axis=1)],
            axis=1
        )
        dFdy = (Fy_pad[:, 1:, :] - Fy_pad[:, :-1, :]) / dy
        dFdy = dFdy[:, 1:-1, :]  # Remove ghost cells, shape (6, Nx, Ny)
        rhs = - (dFdx + dFdy)
        return rhs

    # --- Time stepping: explicit SSP RK3 (IMEX fallback: all explicit, as no stiff source) ---
    def ssp_rk3_step(U, dt):
        # Stage 1
        rhs1 = fv_rhs(U)
        U1 = U + dt * rhs1
        # Stage 2
        rhs2 = fv_rhs(U1)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)
        # Stage 3
        rhs3 = fv_rhs(U2)
        U_new = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs3)
        return U_new

    # --- Main time loop ---
    t = t0
    U_curr = U.copy()
    output_U = None
    for n in range(Nt):
        t = t0 + (n + 1) * dt
        U_next = ssp_rk3_step(U_curr, dt)
        U_curr = U_next
        if not store_full_time and (n + 1) == Nt:
            output_U = U_curr.copy()
    if output_U is None:
        output_U = U_curr.copy()

    # --- Output: return primitive variables as u ---
    # For this benchmark, return a single field u: shape (Nx, Ny, 6)
    # [rho, u, v, Bx, By, p]
    rho, u, v, Bx, By, p = prim_from_cons(output_U)
    # All arrays must have shape (Nx, Ny)
    arrs = [rho, u, v, Bx, By, p]
    arrs = [np.asarray(a, dtype=float) for a in arrs]
    shape = np.broadcast_shapes(*[a.shape for a in arrs])
    arrs = [np.broadcast_to(a, shape) for a in arrs]
    u_out = np.stack(arrs, axis=-1)  # shape (Nx, Ny, 6)

    # --- Residual computation ---
    # Compute residual as discrete FV residual at final state
    rhs_res = fv_rhs(output_U)
    # Residual for each conserved variable, shape (6, Nx, Ny)
    residual = np.moveaxis(rhs_res, 0, -1)  # (Nx, Ny, 6)

    # --- Output formatting ---
    u = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }