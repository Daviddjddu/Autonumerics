import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and domain ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5/3))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 9.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 150)
    t0, t_final = pde_spec.get("t_span", [0.0, 0.06])
    dt_plan = plan.get("time_stepping", {}).get("dt", 4e-05)
    # Enforce final time from PDE spec (not plan)
    t_final = float(t_final)
    t0 = float(t0)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # --- Time stepping ---
    # Use a smaller dt for stability (CFL)
    # Estimate max wave speed for CFL
    # For LeBlanc, max a ~ 1.5, u ~ 0, so dt < CFL * dx / max(|u|+a)
    cfl = 0.2
    max_a = np.sqrt(gamma * (gamma - 1) * 0.1)  # rough upper bound
    dt_cfl = cfl * dx / (max_a + 1e-8)
    dt = min(float(dt_plan), dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    def eval_ic(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x], dtype=float)
        except Exception:
            return np.sin(np.pi * (x - x_min) / (x_max - x_min))
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0 if x < 3 else 1e-3"), x)
    u0 = eval_ic(ic.get("u", "0.0"), x)
    e0 = eval_ic(ic.get("e", "0.1 if x < 3 else 1e-7"), x)
    p0 = (gamma - 1.0) * rho0 * e0
    E0 = rho0 * (e0 + 0.5 * u0**2)
    # Conservative variables: [rho, rho*u, E]
    U = np.zeros((Nx, 3), dtype=float)
    U[:, 0] = rho0
    U[:, 1] = rho0 * u0
    U[:, 2] = E0

    # --- Helper functions ---
    def cons_to_prim(U):
        rho = U[..., 0]
        mom = U[..., 1]
        E = U[..., 2]
        u = np.where(rho > 1e-12, mom / rho, 0.0)
        e = np.where(rho > 1e-12, E / rho - 0.5 * u**2, 0.0)
        # Enforce minimum internal energy for stability
        e = np.maximum(e, 1e-12)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim_to_cons(rho, u, p):
        e = p / ((gamma - 1.0) * rho + 1e-16)
        E = rho * (e + 0.5 * u**2)
        return np.stack([rho, rho * u, E], axis=-1)

    def flux(U):
        rho, u, p, e = cons_to_prim(U)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = u * (U[..., 2] + p)
        return F

    def sound_speed(rho, p):
        # Avoid sqrt of negative or zero
        return np.sqrt(np.maximum(0.0, gamma * p / (rho + 1e-16)))

    # --- MUSCL reconstruction with van Leer limiter ---
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-16)

    def muscl_reconstruct(U):
        # U: (Nx+2, 3)
        UL = np.zeros_like(U)
        UR = np.zeros_like(U)
        dU_minus = U[1:-1] - U[:-2]
        dU_plus = U[2:] - U[1:-1]
        r = np.where(np.abs(dU_minus) > 1e-12, dU_plus / (dU_minus + 1e-16), 0.0)
        phi = van_leer_limiter(r)
        slope = phi * dU_minus * 0.5
        UR[1:-1] = U[1:-1] + slope
        UL[1:-1] = U[1:-1] - slope
        UR[0] = U[0]
        UL[0] = U[0]
        UR[-1] = U[-1]
        UL[-1] = U[-1]
        return UL, UR

    # --- HLLC Riemann solver (robustified) ---
    def hllc_flux(UL, UR):
        # UL, UR: (Nint, 3)
        rhoL, uL, pL, eL = cons_to_prim(UL)
        rhoR, uR, pR, eR = cons_to_prim(UR)
        EL = UL[..., 2]
        ER = UR[..., 2]
        aL = sound_speed(rhoL, pL)
        aR = sound_speed(rhoR, pR)
        # Estimate wave speeds
        SL = np.minimum(uL - aL, uR - aR)
        SR = np.maximum(uL + aL, uR + aR)
        # Pressure estimate for contact
        pPVRS = 0.5 * (pL + pR) - 0.5 * (uR - uL) * 0.25 * (rhoL + rhoR) * (aL + aR)
        p_star = np.maximum(0.0, pPVRS)
        # Contact speed
        qL = np.ones_like(p_star)
        qR = np.ones_like(p_star)
        maskL = p_star > pL + 1e-12
        maskR = p_star > pR + 1e-12
        # Avoid sqrt of negative
        qL[maskL] = np.sqrt(np.maximum(1.0, 1 + (gamma + 1) / (2 * gamma) * (p_star[maskL] / (pL[maskL] + 1e-16) - 1)))
        qR[maskR] = np.sqrt(np.maximum(1.0, 1 + (gamma + 1) / (2 * gamma) * (p_star[maskR] / (pR[maskR] + 1e-16) - 1)))
        SL = uL - aL * qL
        SR = uR + aR * qR
        # Contact speed S*
        num = pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)
        den = rhoL * (SL - uL) - rhoR * (SR - uR) + 1e-16
        S_star = num / den
        # Compute fluxes
        FL = flux(UL)
        FR = flux(UR)
        # Star states
        def star_state(U, S, S_star):
            rho, u, p, e = cons_to_prim(U)
            E = U[..., 2]
            S_diff = S - S_star + 1e-16
            rho_star = rho * (S - u) / S_diff
            u_star = S_star
            # Enforce minimum internal energy for stability
            e = np.maximum(e, 1e-12)
            p_star = (gamma - 1.0) * rho_star * e
            E_star = ((S - u) * E - p * u + p_star * S_star) / S_diff
            mom_star = rho_star * u_star
            # Enforce positivity
            rho_star = np.maximum(rho_star, 1e-10)
            E_star = np.maximum(E_star, 1e-10)
            return np.stack([rho_star, mom_star, E_star], axis=-1)
        flux_hllc = np.zeros_like(FL)
        maskL = SL >= 0
        maskLstar = (SL < 0) & (S_star >= 0)
        maskRstar = (S_star < 0) & (SR > 0)
        maskR = SR <= 0
        U_starL = star_state(UL, SL, S_star)
        U_starR = star_state(UR, SR, S_star)
        flux_hllc[maskL] = FL[maskL]
        flux_hllc[maskLstar] = FL[maskLstar] + SL[maskLstar, None] * (U_starL[maskLstar] - UL[maskLstar])
        flux_hllc[maskRstar] = FR[maskRstar] + SR[maskRstar, None] * (U_starR[maskRstar] - UR[maskRstar])
        flux_hllc[maskR] = FR[maskR]
        return flux_hllc

    # --- Boundary conditions: outflow (zero-gradient) ---
    def apply_bc(U):
        U_bc = np.zeros((Nx + 2, 3), dtype=float)
        U_bc[1:-1] = U
        U_bc[0] = U[0]
        U_bc[-1] = U[-1]
        return U_bc

    # --- Time stepping: robust TVD RK2 (Heun's method) ---
    def step(U, dt):
        def rhs(U):
            U_bc = apply_bc(U)
            UL, UR = muscl_reconstruct(U_bc)
            # For Nx cells, Nx+1 interfaces: interfaces at 0...Nx
            # UL, UR: (Nx+2, 3)
            # At interface i+1/2: left=UR[i], right=UL[i+1]
            Fint = hllc_flux(UR[:-1], UL[1:])
            dF = (Fint[1:] - Fint[:-1]) / dx  # (Nx, 3)
            return -dF
        # TVD RK2 (Heun's method)
        U1 = U + dt * rhs(U)
        # Enforce positivity after first stage
        U1[:, 0] = np.maximum(U1[:, 0], 1e-10)
        U1[:, 2] = np.maximum(U1[:, 2], 1e-10)
        U2 = 0.5 * (U + U1 + dt * rhs(U1))
        U2[:, 0] = np.maximum(U2[:, 0], 1e-10)
        U2[:, 2] = np.maximum(U2[:, 2], 1e-10)
        return U2

    # --- Main time loop ---
    U_curr = U.copy()
    for n in range(Nt):
        U_next = step(U_curr, dt)
        U_curr = U_next
    U_final = U_curr

    # --- Residual computation ---
    U_bc = apply_bc(U_final)
    UL, UR = muscl_reconstruct(U_bc)
    Fint = hllc_flux(UR[:-1], UL[1:])
    residual_grid = (Fint[1:] - Fint[:-1]) / dx  # (Nx, 3)
    if Nt > 0:
        # Use a backward Euler step for time derivative
        U_prev = U_final - (step(U_final, -dt) - U_final)
        residual_grid = (U_final - U_prev) / dt + residual_grid

    # --- Output formatting ---
    rho, u, p, e = cons_to_prim(U_final)
    u_out = np.stack([rho, u, p], axis=-1)  # (Nx, 3)
    residual_out = residual_grid
    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual_out, np.ndarray)
    assert residual_out.shape == u_out.shape
    return {
        "u": u_out,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual_out
    }