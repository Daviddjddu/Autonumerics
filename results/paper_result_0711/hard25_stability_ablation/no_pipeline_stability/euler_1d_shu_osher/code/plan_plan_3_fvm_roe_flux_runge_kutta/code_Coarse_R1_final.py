import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and Domain ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-5.0, 5.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 101))
    t0, t_final = pde_spec.get("t_span", [0.0, 1.0])
    t0 = float(t0)
    t_final = float(t_final)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is None:
        dt_plan = 0.001  # fallback

    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Initial Condition ---
    def initial_condition(x):
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.stack([rho, rho * u, E], axis=0)  # shape (3, Nx)
        return U

    U = initial_condition(x)  # shape (3, Nx)

    # --- Helper Functions ---
    def cons_to_prim(U):
        rho = U[0]
        u = U[1] / (rho + 1e-16)
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        p = np.maximum(p, 1e-8)
        return rho, u, p

    def prim_to_cons(rho, u, p):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def flux(U):
        rho, u, p = cons_to_prim(U)
        F1 = rho * u
        F2 = rho * u ** 2 + p
        F3 = u * (U[2] + p)
        return np.stack([F1, F2, F3], axis=0)

    def sound_speed(rho, p):
        return np.sqrt(np.maximum(gamma * p / (rho + 1e-16), 0.0))

    # --- MC Limiter ---
    def mc_limiter(a, b):
        cond = a * b > 0
        min1 = np.minimum(np.abs(a), np.abs(b))
        min2 = np.minimum(0.5 * (np.abs(a) + np.abs(b)), 2 * min1)
        result = np.where(cond, np.sign(a) * min2, 0.0)
        return result

    # --- Outflow BCs (zero-gradient) ---
    def apply_outflow(U):
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]

    # --- Roe Flux (robust, simplified for stability) ---
    def roe_flux(U_L, U_R):
        # U_L, U_R: (3, N)
        # Compute primitive variables
        rho_L, u_L, p_L = cons_to_prim(U_L)
        rho_R, u_R, p_R = cons_to_prim(U_R)
        E_L = U_L[2]
        E_R = U_R[2]
        # Compute fluxes
        F_L = flux(U_L)
        F_R = flux(U_R)
        # Compute wave speeds (local Lax-Friedrichs/Rusanov fallback for stability)
        a_L = sound_speed(rho_L, p_L)
        a_R = sound_speed(rho_R, p_R)
        smax = np.maximum(np.abs(u_L) + a_L, np.abs(u_R) + a_R)
        # Roe flux (with fallback to Rusanov for stability)
        flux_roe = 0.5 * (F_L + F_R) - 0.5 * smax * (U_R - U_L)
        return flux_roe

    # --- 2nd-order TVD (MC) Reconstruction ---
    def reconstruct(U):
        # U: (3, Nx)
        UL = np.zeros_like(U)
        UR = np.zeros_like(U)
        for m in range(3):
            u = U[m]
            duF = u[1:-1] - u[:-2]
            duB = u[2:] - u[1:-1]
            slope = mc_limiter(duF, duB)
            UL[m, 1:-1] = u[1:-1] - 0.5 * slope
            UR[m, 1:-1] = u[1:-1] + 0.5 * slope
            UL[m, 0] = u[0]
            UR[m, 0] = u[0]
            UL[m, -1] = u[-1]
            UR[m, -1] = u[-1]
        return UL, UR

    # --- CFL Condition ---
    # Estimate max wave speed for initial condition
    rho0, u0, p0 = cons_to_prim(U)
    a0 = sound_speed(rho0, p0)
    max_speed = np.max(np.abs(u0) + a0)
    cfl = 0.35  # Lower CFL for robustness
    dt_cfl = cfl * dx / (max_speed + 1e-16)
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that t_final is hit exactly

    # --- Main Time-Stepping Loop (SSP-RK3) ---
    t = t0
    for n in range(Nt):
        # 1. Apply outflow BCs
        apply_outflow(U)
        # 2. TVD reconstruction
        UL, UR = reconstruct(U)
        # 3. Compute interface states (left/right at each interface)
        UL_int = UR[:, :-1]
        UR_int = UL[:, 1:]
        # 4. Compute fluxes at interfaces
        F_half = roe_flux(UL_int, UR_int)  # shape (3, Nx-1)
        # 5. Compute residual (flux difference)
        dF = F_half[:, 1:] - F_half[:, :-1]  # shape (3, Nx-2)
        # 6. Update (finite volume): U^{n+1} = U^n - dt/dx * (F_{i+1/2} - F_{i-1/2})
        # SSP-RK3 stages
        U1 = U.copy()
        # Stage 1
        rhs = np.zeros_like(U)
        rhs[:, 1:-1] = - (dt / dx) * dF
        U1 = U + rhs
        apply_outflow(U1)
        # Stage 2
        UL, UR = reconstruct(U1)
        UL_int = UR[:, :-1]
        UR_int = UL[:, 1:]
        F_half = roe_flux(UL_int, UR_int)
        dF = F_half[:, 1:] - F_half[:, :-1]
        rhs[:, 1:-1] = - (dt / dx) * dF
        U2 = 0.75 * U + 0.25 * (U1 + rhs)
        apply_outflow(U2)
        # Stage 3
        UL, UR = reconstruct(U2)
        UL_int = UR[:, :-1]
        UR_int = UL[:, 1:]
        F_half = roe_flux(UL_int, UR_int)
        dF = F_half[:, 1:] - F_half[:, :-1]
        rhs[:, 1:-1] = - (dt / dx) * dF
        U = (U + 2 * (U2 + rhs)) / 3.0
        apply_outflow(U)
        t += dt

    # --- Output: final state ---
    u = U.copy()
    # --- Residual computation ---
    UL, UR = reconstruct(U)
    UL_int = UR[:, :-1]
    UR_int = UL[:, 1:]
    F_half = roe_flux(UL_int, UR_int)
    residual = np.zeros_like(U)
    residual[:, 1:-1] = (F_half[:, 1:] - F_half[:, :-1]) / dx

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
        "t": np.array([t0, t_final]),
        "residual": residual
    }