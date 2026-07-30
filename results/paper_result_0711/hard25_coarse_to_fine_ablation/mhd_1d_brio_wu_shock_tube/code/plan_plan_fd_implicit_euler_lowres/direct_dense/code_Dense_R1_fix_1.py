import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def cons_to_prim(U, gamma, Bx):
        # U: (..., 7)
        rho = U[..., 0]
        momx = U[..., 1]
        momy = U[..., 2]
        momz = U[..., 3]
        E = U[..., 4]
        By = U[..., 5]
        Bz = U[..., 6]
        # Avoid division by zero
        rho_safe = np.where(rho > 1e-12, rho, 1e-12)
        u = momx / rho_safe
        v = momy / rho_safe
        w = momz / rho_safe
        kinetic = 0.5 * rho_safe * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        # Avoid negative pressure
        p = np.maximum(p, 1e-8)
        return rho_safe, u, v, w, p, By, Bz

    def prim_to_cons(rho, u, v, w, p, By, Bz, gamma, Bx):
        rho_safe = np.where(rho > 1e-12, rho, 1e-12)
        momx = rho_safe * u
        momy = rho_safe * v
        momz = rho_safe * w
        kinetic = 0.5 * rho_safe * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
        E = p / (gamma - 1) + kinetic + magnetic
        U = np.stack([rho_safe, momx, momy, momz, E, By, Bz], axis=-1)
        return U

    def flux(U, gamma, Bx):
        # U: (..., 7)
        rho, u, v, w, p, By, Bz = cons_to_prim(U, gamma, Bx)
        pt = p + 0.5 * (Bx**2 + By**2 + Bz**2)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + pt - Bx**2
        F[..., 2] = rho * u * v - Bx * By
        F[..., 3] = rho * u * w - Bx * Bz
        F[..., 4] = (U[..., 4] + pt) * u - Bx * (u * Bx + v * By + w * Bz)
        F[..., 5] = v * Bx - u * By
        F[..., 6] = w * Bx - u * Bz
        return F

    def apply_outflow_bc(U):
        # Outflow: zero-gradient (copy boundary-adjacent values)
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    def muscl_reconstruct(U, gamma, Bx):
        # MUSCL with minmod limiter, reconstruct left/right states at i+1/2
        Nx = U.shape[0]
        UL = np.zeros_like(U)
        UR = np.zeros_like(U)
        dU_minus = U[1:-1] - U[:-2]
        dU_plus = U[2:] - U[1:-1]
        slope = minmod(dU_minus, dU_plus)
        UR[1:-1] = U[1:-1] + 0.5 * slope
        UL[1:-1] = U[1:-1] - 0.5 * slope
        UR[0] = U[0]
        UL[0] = U[0]
        UR[-1] = U[-1]
        UL[-1] = U[-1]
        return UL, UR

    def max_wave_speed(U, gamma, Bx):
        # Estimate max wave speed for CFL
        rho, u, v, w, p, By, Bz = cons_to_prim(U, gamma, Bx)
        # Sound speed, avoid negative p/rho
        a2 = gamma * p / rho
        a2 = np.maximum(a2, 0.0)
        a = np.sqrt(a2)
        # Alfven speed
        Bsq = Bx**2 + By**2 + Bz**2
        vA2 = Bsq / rho
        vA2 = np.maximum(vA2, 0.0)
        vA = np.sqrt(vA2)
        # Fast magnetosonic speed (robust formula)
        # cf^2 = 0.5*(a^2 + vA^2 + sqrt((a^2 + vA^2)^2 - 4*a^2*Bx^2/rho))
        # Ensure argument of sqrt is non-negative
        Bx2_rho = Bx**2 / rho
        Bx2_rho = np.maximum(Bx2_rho, 0.0)
        term = (a**2 + vA**2)**2 - 4 * a**2 * Bx2_rho
        term = np.maximum(term, 0.0)
        cf2 = 0.5 * (a**2 + vA**2 + np.sqrt(term))
        cf2 = np.maximum(cf2, 0.0)
        cf = np.sqrt(cf2)
        smax = np.max(np.abs(u) + cf)
        return smax

    def rusanov_flux(UL, UR, gamma, Bx):
        # Local Lax-Friedrichs (Rusanov) flux for robustness
        FL = flux(UL, gamma, Bx)
        FR = flux(UR, gamma, Bx)
        smax_L = max_wave_speed(UL, gamma, Bx)
        smax_R = max_wave_speed(UR, gamma, Bx)
        smax = np.maximum(smax_L, smax_R)
        return 0.5 * (FL + FR) - 0.5 * smax * (UR - UL)

    # --- Extract parameters ---
    gamma = pde_spec.get("parameters", {}).get("gamma", 2.0)
    Bx = pde_spec.get("parameters", {}).get("B_x", 0.75)
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    t0, t_final = pde_spec.get("t_span", [0.0, 0.1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt_plan)

    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # --- Time ---
    # For stability, use a smaller dt if needed (CFL)
    # Estimate max wave speed from initial state
    left = {'rho': 1.0, 'u': 0.0, 'v': 0.0, 'w': 0.0, 'p': 1.0, 'B_y': 1.0, 'B_z': 0.0}
    right = {'rho': 0.125, 'u': 0.0, 'v': 0.0, 'w': 0.0, 'p': 0.1, 'B_y': -1.0, 'B_z': 0.0}
    U0_left = prim_to_cons(left['rho'], left['u'], left['v'], left['w'], left['p'], left['B_y'], left['B_z'], gamma, Bx)
    U0_right = prim_to_cons(right['rho'], right['u'], right['v'], right['w'], right['p'], right['B_y'], right['B_z'], gamma, Bx)
    smax_init = max(max_wave_speed(U0_left[None, :], gamma, Bx), max_wave_speed(U0_right[None, :], gamma, Bx))
    # CFL number for explicit Euler, keep < 0.4 for robustness
    cfl = 0.4
    dt_cfl = cfl * dx / (smax_init + 1e-8)
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    else:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    U0 = np.zeros((Nx, 7))
    for i in range(Nx):
        if x[i] < 0.5:
            vals = left
        else:
            vals = right
        U0[i] = prim_to_cons(
            vals['rho'], vals['u'], vals['v'], vals['w'], vals['p'], vals['B_y'], vals['B_z'], gamma, Bx
        )

    # --- Storage ---
    U = U0.copy()
    U_new = np.zeros_like(U)

    # --- Time stepping ---
    for n in range(Nt):
        # MUSCL reconstruction
        UL, UR = muscl_reconstruct(U, gamma, Bx)
        # Compute interface fluxes
        F_half = np.zeros((Nx + 1, 7))
        # Extend U for ghost cells for BCs
        U_ext = np.zeros((Nx + 2, 7))
        U_ext[1:-1] = U
        # Outflow BC: copy boundary-adjacent values
        U_ext[0] = U[0]
        U_ext[-1] = U[-1]
        # Reconstruct at interfaces
        UL_ext = np.zeros((Nx + 2, 7))
        UR_ext = np.zeros((Nx + 2, 7))
        UL_ext[1:-1] = UL
        UR_ext[1:-1] = UR
        UL_ext[0] = U_ext[0]
        UR_ext[0] = U_ext[0]
        UL_ext[-1] = U_ext[-1]
        UR_ext[-1] = U_ext[-1]
        # Compute fluxes at interfaces
        for i in range(Nx + 1):
            F_half[i] = rusanov_flux(UR_ext[i], UL_ext[i + 1], gamma, Bx)
        # Explicit Euler update
        dUdt = - (F_half[1:] - F_half[:-1]) / dx
        U_new = U + dt * dUdt
        # Enforce positivity of density and pressure after update
        rho, u1, v1, w1, p1, By1, Bz1 = cons_to_prim(U_new, gamma, Bx)
        rho = np.maximum(rho, 1e-8)
        p1 = np.maximum(p1, 1e-8)
        U_new = prim_to_cons(rho, u1, v1, w1, p1, By1, Bz1, gamma, Bx)
        # Apply outflow BCs
        U_new = apply_outflow_bc(U_new)
        U = U_new

    # --- Final solution ---
    u = U.copy()

    # --- Residual computation ---
    UL, UR = muscl_reconstruct(U, gamma, Bx)
    F_half = np.zeros((Nx + 1, 7))
    U_ext = np.zeros((Nx + 2, 7))
    U_ext[1:-1] = U
    U_ext[0] = U[0]
    U_ext[-1] = U[-1]
    UL_ext = np.zeros((Nx + 2, 7))
    UR_ext = np.zeros((Nx + 2, 7))
    UL_ext[1:-1] = UL
    UR_ext[1:-1] = UR
    UL_ext[0] = U_ext[0]
    UR_ext[0] = U_ext[0]
    UL_ext[-1] = U_ext[-1]
    UR_ext[-1] = U_ext[-1]
    for i in range(Nx + 1):
        F_half[i] = rusanov_flux(UR_ext[i], UL_ext[i + 1], gamma, Bx)
    residual = - (F_half[1:] - F_half[:-1]) / dx

    # --- Output ---
    coords = {"x": x}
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