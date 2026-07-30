import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(key, default):
        return pde_spec.get("parameters", {}).get(key, default)

    def van_leer_limiter(a, b):
        # TVD van Leer limiter
        s = np.sign(a) + np.sign(b)
        return np.where(s == 0, 0.0, (2 * a * b) / (a + b + 1e-16))

    def cons_to_prim(U, gamma, Bx):
        # U: (..., 7) [rho, rho*u, rho*v, rho*w, E, By, Bz]
        rho = U[..., 0]
        # Avoid division by zero
        rho_safe = np.where(rho > 1e-12, rho, 1e-12)
        u = U[..., 1] / rho_safe
        v = U[..., 2] / rho_safe
        w = U[..., 3] / rho_safe
        By = U[..., 5]
        Bz = U[..., 6]
        kinetic = 0.5 * rho_safe * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
        p = (U[..., 4] - kinetic - magnetic) * (gamma - 1)
        # Avoid negative pressures
        p = np.maximum(p, 1e-8)
        return rho, u, v, w, p, By, Bz

    def prim_to_cons(rho, u, v, w, p, By, Bz, gamma, Bx):
        # Returns (..., 7)
        rho_safe = np.where(rho > 1e-12, rho, 1e-12)
        kinetic = 0.5 * rho_safe * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
        E = p / (gamma - 1) + kinetic + magnetic
        U = np.stack([
            rho,
            rho * u,
            rho * v,
            rho * w,
            E,
            By,
            Bz
        ], axis=-1)
        return U

    def compute_flux(U, gamma, Bx):
        # U: (..., 7)
        rho, u, v, w, p, By, Bz = cons_to_prim(U, gamma, Bx)
        pt = p + 0.5 * (Bx**2 + By**2 + Bz**2)
        E = U[..., 4]
        flux = np.empty_like(U)
        flux[..., 0] = rho * u
        flux[..., 1] = rho * u**2 + pt - Bx**2
        flux[..., 2] = rho * u * v - Bx * By
        flux[..., 3] = rho * u * w - Bx * Bz
        flux[..., 4] = (E + pt) * u - Bx * (u * Bx + v * By + w * Bz)
        flux[..., 5] = v * Bx - u * By
        flux[..., 6] = w * Bx - u * Bz
        return flux

    def max_wave_speed(U, gamma, Bx):
        # Estimate max wave speed for CFL
        # Use fast magnetosonic speed
        rho, u, v, w, p, By, Bz = cons_to_prim(U, gamma, Bx)
        # Avoid division by zero
        rho_safe = np.where(rho > 1e-12, rho, 1e-12)
        a2 = gamma * p / rho_safe
        B2 = Bx**2 + By**2 + Bz**2
        Bperp2 = By**2 + Bz**2
        vA2 = B2 / rho_safe
        vAx2 = Bx**2 / rho_safe
        # Ensure sqrt argument is positive
        sqrt_arg = (a2 + vA2)**2 - 4 * a2 * vAx2
        sqrt_arg = np.maximum(sqrt_arg, 0.0)
        cf2 = 0.5 * (a2 + vA2 + np.sqrt(sqrt_arg))
        cf2 = np.maximum(cf2, 0.0)
        cf = np.sqrt(cf2)
        return np.max(np.abs(u) + cf)

    def llf_riemann_flux(U_L, U_R, gamma, Bx):
        # Local Lax-Friedrichs flux for robustness
        F_L = compute_flux(U_L, gamma, Bx)
        F_R = compute_flux(U_R, gamma, Bx)
        smax = np.maximum(
            max_wave_speed(U_L, gamma, Bx),
            max_wave_speed(U_R, gamma, Bx)
        )
        return 0.5 * (F_L + F_R) - 0.5 * smax * (U_R - U_L)

    # --- Parse domain and grid ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    x0, x1 = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x = np.linspace(x0, x1, Nx)
    dx = (x1 - x0) / (Nx - 1)
    coords = {"x": x}

    # --- Time stepping ---
    t0, t1 = pde_spec.get("t_span", [0.0, 0.1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)
    # Use a stricter dt for stability
    dt_cfl = None
    gamma = get_param("gamma", 2.0)
    Bx = get_param("B_x", 0.75)
    # Estimate maximum possible wave speed for initial condition
    # (for MHD, can be large, so use a safety factor)
    # We'll use a conservative estimate for dt
    # Initial condition for max_wave_speed
    # Left state
    rhoL = 1.0
    pL = 1.0
    ByL = 1.0
    BzL = 0.0
    uL = vL = wL = 0.0
    UL = prim_to_cons(
        np.array([rhoL]), np.array([uL]), np.array([vL]), np.array([wL]),
        np.array([pL]), np.array([ByL]), np.array([BzL]), gamma, Bx
    )
    # Right state
    rhoR = 0.125
    pR = 0.1
    ByR = -1.0
    BzR = 0.0
    uR = vR = wR = 0.0
    UR = prim_to_cons(
        np.array([rhoR]), np.array([uR]), np.array([vR]), np.array([wR]),
        np.array([pR]), np.array([ByR]), np.array([BzR]), gamma, Bx
    )
    max_speed_L = max_wave_speed(UL, gamma, Bx)
    max_speed_R = max_wave_speed(UR, gamma, Bx)
    max_speed = max(max_speed_L, max_speed_R)
    # CFL number (use 0.3 for robustness)
    CFL = min(plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5), 0.3)
    dt_cfl = CFL * dx / (max_speed + 1e-8)
    # Use the minimum of planned dt and CFL dt
    if dt_plan is None:
        dt = dt_cfl
    else:
        dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.array([t_final])

    # --- Initial condition ---
    U0 = np.zeros((Nx, 7), dtype=float)
    left_mask = x < 0.5
    right_mask = ~left_mask
    # Left state
    U0[left_mask, :] = prim_to_cons(
        rho=np.full(np.sum(left_mask), 1.0),
        u=np.zeros(np.sum(left_mask)),
        v=np.zeros(np.sum(left_mask)),
        w=np.zeros(np.sum(left_mask)),
        p=np.full(np.sum(left_mask), 1.0),
        By=np.full(np.sum(left_mask), 1.0),
        Bz=np.zeros(np.sum(left_mask)),
        gamma=gamma,
        Bx=Bx
    )
    # Right state
    U0[right_mask, :] = prim_to_cons(
        rho=np.full(np.sum(right_mask), 0.125),
        u=np.zeros(np.sum(right_mask)),
        v=np.zeros(np.sum(right_mask)),
        w=np.zeros(np.sum(right_mask)),
        p=np.full(np.sum(right_mask), 0.1),
        By=np.full(np.sum(right_mask), -1.0),
        Bz=np.zeros(np.sum(right_mask)),
        gamma=gamma,
        Bx=Bx
    )

    # --- Boundary conditions ---
    def apply_outflow_bc(U):
        # Outflow (zero-gradient) BC: copy edge values to ghost cells
        U[0, :] = U[1, :]
        U[-1, :] = U[-2, :]

    # --- Main time stepping loop ---
    U = U0.copy()
    nvars = 7
    for n in range(Nt):
        # 2nd order TVD Runge-Kutta (Heun's method)
        # Stage 1
        rho, u_, v_, w_, p_, By_, Bz_ = cons_to_prim(U, gamma, Bx)
        prim = np.stack([rho, u_, v_, w_, p_, By_, Bz_], axis=-1)
        # Compute slopes
        dprim = np.zeros_like(prim)
        dprim[1:-1] = prim[1:-1] - prim[:-2]
        dprim_p = np.zeros_like(prim)
        dprim_p[1:-1] = prim[2:] - prim[1:-1]
        slope = van_leer_limiter(dprim, dprim_p)
        # Reconstruct left/right states at interfaces
        prim_L = prim - 0.5 * slope
        prim_R = prim + 0.5 * slope
        # Shift to interfaces
        prim_L_int = prim_R[:-1]
        prim_R_int = prim_L[1:]
        # Convert to conserved for fluxes
        U_L = prim_to_cons(
            prim_L_int[:, 0], prim_L_int[:, 1], prim_L_int[:, 2], prim_L_int[:, 3],
            prim_L_int[:, 4], prim_L_int[:, 5], prim_L_int[:, 6], gamma, Bx
        )
        U_R = prim_to_cons(
            prim_R_int[:, 0], prim_R_int[:, 1], prim_R_int[:, 2], prim_R_int[:, 3],
            prim_R_int[:, 4], prim_R_int[:, 5], prim_R_int[:, 6], gamma, Bx
        )
        # Compute numerical fluxes at interfaces
        fluxes = np.zeros((Nx + 1, nvars))
        # Internal interfaces
        fluxes[1:Nx] = llf_riemann_flux(U_L, U_R, gamma, Bx)
        # Boundary fluxes: outflow BC (copy edge values)
        fluxes[0] = compute_flux(U[0:1], gamma, Bx)[0]
        fluxes[Nx] = compute_flux(U[-1:], gamma, Bx)[0]
        # Update
        dUdt = -(fluxes[1:] - fluxes[:-1]) / dx
        U1 = U + dt * dUdt
        apply_outflow_bc(U1)
        # Stage 2
        rho, u_, v_, w_, p_, By_, Bz_ = cons_to_prim(U1, gamma, Bx)
        prim = np.stack([rho, u_, v_, w_, p_, By_, Bz_], axis=-1)
        dprim = np.zeros_like(prim)
        dprim[1:-1] = prim[1:-1] - prim[:-2]
        dprim_p = np.zeros_like(prim)
        dprim_p[1:-1] = prim[2:] - prim[1:-1]
        slope = van_leer_limiter(dprim, dprim_p)
        prim_L = prim - 0.5 * slope
        prim_R = prim + 0.5 * slope
        prim_L_int = prim_R[:-1]
        prim_R_int = prim_L[1:]
        U_L = prim_to_cons(
            prim_L_int[:, 0], prim_L_int[:, 1], prim_L_int[:, 2], prim_L_int[:, 3],
            prim_L_int[:, 4], prim_L_int[:, 5], prim_L_int[:, 6], gamma, Bx
        )
        U_R = prim_to_cons(
            prim_R_int[:, 0], prim_R_int[:, 1], prim_R_int[:, 2], prim_R_int[:, 3],
            prim_R_int[:, 4], prim_R_int[:, 5], prim_R_int[:, 6], gamma, Bx
        )
        fluxes[1:Nx] = llf_riemann_flux(U_L, U_R, gamma, Bx)
        fluxes[0] = compute_flux(U1[0:1], gamma, Bx)[0]
        fluxes[Nx] = compute_flux(U1[-1:], gamma, Bx)[0]
        dUdt2 = -(fluxes[1:] - fluxes[:-1]) / dx
        U2 = 0.5 * (U + U1 + dt * dUdt2)
        apply_outflow_bc(U2)
        U = U2

    # --- Output: return all variables as u ---
    u = U.copy()  # shape (Nx, 7)
    # --- Residual computation ---
    # Compute residual as discrete PDE residual at final state
    rho, u_, v_, w_, p_, By_, Bz_ = cons_to_prim(U, gamma, Bx)
    prim = np.stack([rho, u_, v_, w_, p_, By_, Bz_], axis=-1)
    dprim = np.zeros_like(prim)
    dprim[1:-1] = prim[1:-1] - prim[:-2]
    dprim_p = np.zeros_like(prim)
    dprim_p[1:-1] = prim[2:] - prim[1:-1]
    slope = van_leer_limiter(dprim, dprim_p)
    prim_L = prim - 0.5 * slope
    prim_R = prim + 0.5 * slope
    prim_L_int = prim_R[:-1]
    prim_R_int = prim_L[1:]
    U_L = prim_to_cons(
        prim_L_int[:, 0], prim_L_int[:, 1], prim_L_int[:, 2], prim_L_int[:, 3],
        prim_L_int[:, 4], prim_L_int[:, 5], prim_L_int[:, 6], gamma, Bx
    )
    U_R = prim_to_cons(
        prim_R_int[:, 0], prim_R_int[:, 1], prim_R_int[:, 2], prim_R_int[:, 3],
        prim_R_int[:, 4], prim_R_int[:, 5], prim_R_int[:, 6], gamma, Bx
    )
    fluxes = np.zeros((Nx + 1, nvars))
    fluxes[1:Nx] = llf_riemann_flux(U_L, U_R, gamma, Bx)
    fluxes[0] = compute_flux(U[0:1], gamma, Bx)[0]
    fluxes[Nx] = compute_flux(U[-1:], gamma, Bx)[0]
    residual = -(fluxes[1:] - fluxes[:-1]) / dx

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
        "t": np.array([t_final]),
        "residual": residual
    }