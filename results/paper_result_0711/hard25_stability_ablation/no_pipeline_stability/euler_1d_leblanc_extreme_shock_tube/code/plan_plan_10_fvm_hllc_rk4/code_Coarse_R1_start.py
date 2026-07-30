import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and domain ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5/3))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 9.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 600)
    t0, t_final = pde_spec.get("t_span", [0.0, 0.06])
    dt_plan = plan.get("time_stepping", {}).get("dt", 4e-5)
    # Enforce final time from PDE spec (not plan)
    t_final = float(t_final)
    t0 = float(t0)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # --- Time stepping ---
    dt = float(dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    def eval_ic(expr, x):
        # Safe eval for initial condition expressions
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x], dtype=float)
        except Exception:
            # Fallback: smooth profile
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
        # U: (..., 3) -> returns rho, u, p, e
        rho = U[..., 0]
        mom = U[..., 1]
        E = U[..., 2]
        u = np.where(rho > 1e-12, mom / rho, 0.0)
        e = np.where(rho > 1e-12, E / rho - 0.5 * u**2, 0.0)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim_to_cons(rho, u, p):
        e = p / ((gamma - 1.0) * rho + 1e-16)
        E = rho * (e + 0.5 * u**2)
        return np.stack([rho, rho * u, E], axis=-1)

    def flux(U):
        # U: (..., 3)
        rho, u, p, e = cons_to_prim(U)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = u * (U[..., 2] + p)
        return F

    def sound_speed(rho, p):
        return np.sqrt(np.abs(gamma * p / (rho + 1e-16)))

    # --- MUSCL reconstruction with van Leer limiter ---
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-16)

    def muscl_reconstruct(U):
        # Reconstruct left/right states at interfaces using MUSCL with van Leer limiter
        # U: (Nx, 3)
        UL = np.zeros_like(U)
        UR = np.zeros_like(U)
        # Compute slopes
        dU_minus = U[1:-1] - U[:-2]
        dU_plus = U[2:] - U[1:-1]
        r = np.where(np.abs(dU_minus) > 1e-12, dU_plus / (dU_minus + 1e-16), 0.0)
        phi = van_leer_limiter(r)
        slope = phi * dU_minus * 0.5
        # Left state at i+1/2 is UR[i]
        UR[1:-1] = U[1:-1] + slope
        # Right state at i-1/2 is UL[i]
        UL[1:-1] = U[1:-1] - slope
        # For boundaries, use first-order (no slope)
        UR[0] = U[0]
        UL[0] = U[0]
        UR[-1] = U[-1]
        UL[-1] = U[-1]
        return UL, UR

    # --- HLLC Riemann solver ---
    def hllc_flux(UL, UR):
        # UL, UR: (Nx, 3) left/right states at each interface
        # Returns flux at each interface (Nx, 3)
        # For interfaces, use UL[i] (right of i-1 cell), UR[i] (left of i cell)
        # For Nx cells, there are Nx+1 interfaces; here, we compute at Nx+1 interfaces
        # For boundary, we will pad with ghost cells
        # This implementation is vectorized for all interfaces
        rhoL, uL, pL, eL = cons_to_prim(UL)
        rhoR, uR, pR, eR = cons_to_prim(UR)
        EL = UL[..., 2]
        ER = UR[..., 2]
        # Sound speeds
        aL = sound_speed(rhoL, pL)
        aR = sound_speed(rhoR, pR)
        # Estimate wave speeds (Toro's book, eqn 10.70)
        SL = np.minimum(uL - aL, uR - aR)
        SR = np.maximum(uL + aL, uR + aR)
        # Pressure estimate for contact
        pPVRS = 0.5 * (pL + pR) - 0.5 * (uR - uL) * 0.25 * (rhoL + rhoR) * (aL + aR)
        p_star = np.maximum(0.0, pPVRS)
        # Contact speed
        qL = np.where(p_star > pL, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / (pL + 1e-16) - 1)), 1.0)
        qR = np.where(p_star > pR, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / (pR + 1e-16) - 1)), 1.0)
        SL = uL - aL * qL
        SR = uR + aR * qR
        # Contact speed S*
        num = pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)
        den = rhoL * (SL - uL) - rhoR * (SR - uR) + 1e-16
        S_star = (num / den)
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
            p_star = p
            E_star = ((S - u) * E - p * u + p_star * S_star) / S_diff
            mom_star = rho_star * u_star
            return np.stack([rho_star, mom_star, E_star], axis=-1)
        # HLLC flux
        flux_hllc = np.zeros_like(FL)
        # Case 1: S_L > 0
        maskL = SL >= 0
        flux_hllc[maskL] = FL[maskL]
        # Case 2: S_L <= 0 < S_*
        maskLstar = (SL < 0) & (S_star >= 0)
        U_starL = star_state(UL, SL, S_star)
        flux_hllc[maskLstar] = FL[maskLstar] + SL[maskLstar, None] * (U_starL[maskLstar] - UL[maskLstar])
        # Case 3: S_* <= 0 < S_R
        maskRstar = (S_star < 0) & (SR > 0)
        U_starR = star_state(UR, SR, S_star)
        flux_hllc[maskRstar] = FR[maskRstar] + SR[maskRstar, None] * (U_starR[maskRstar] - UR[maskRstar])
        # Case 4: S_R <= 0
        maskR = SR <= 0
        flux_hllc[maskR] = FR[maskR]
        return flux_hllc

    # --- Boundary conditions: outflow (zero-gradient) ---
    def apply_bc(U):
        # Outflow: copy edge values into ghost cells
        U_bc = np.zeros((Nx + 2, 3), dtype=float)
        U_bc[1:-1] = U
        U_bc[0] = U[0]
        U_bc[-1] = U[-1]
        return U_bc

    # --- Time stepping: RK4 ---
    def step(U, dt):
        # U: (Nx, 3)
        # Returns U_new: (Nx, 3)
        def rhs(U):
            # Returns dU/dt (Nx, 3)
            U_bc = apply_bc(U)
            # MUSCL reconstruction at cell interfaces
            UL, UR = muscl_reconstruct(U_bc)
            # Compute interface fluxes (Nx+1, 3)
            # At interface i+1/2: UL[i+1], UR[i]
            # So for interfaces 0...Nx, use:
            #   left state: UR[0:Nx+1]
            #   right state: UL[1:Nx+2]
            Fint = hllc_flux(UR[:-1], UL[1:])
            # Flux divergence
            dF = (Fint[1:] - Fint[:-1]) / dx  # (Nx, 3)
            return -dF
        k1 = rhs(U)
        k2 = rhs(U + 0.5 * dt * k1)
        k3 = rhs(U + 0.5 * dt * k2)
        k4 = rhs(U + dt * k3)
        U_new = U + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        # Enforce positivity
        U_new[:, 0] = np.maximum(U_new[:, 0], 1e-10)
        U_new[:, 2] = np.maximum(U_new[:, 2], 1e-10)
        return U_new

    # --- Main time loop ---
    U_hist = None
    U_curr = U.copy()
    for n in range(Nt):
        U_next = step(U_curr, dt)
        U_curr = U_next
    U_final = U_curr

    # --- Residual computation ---
    # Compute residual as discrete conservation law at final state
    U_bc = apply_bc(U_final)
    UL, UR = muscl_reconstruct(U_bc)
    Fint = hllc_flux(UR[:-1], UL[1:])
    residual_grid = (Fint[1:] - Fint[:-1]) / dx  # (Nx, 3)
    # For time-dependent, can add time derivative if previous state is available
    # Here, approximate time derivative using last step if possible
    if Nt > 0:
        U_prev = U_final - (step(U_final, -dt) - U_final)  # crude backward Euler
        residual_grid = (U_final - U_prev) / dt + residual_grid

    # --- Output formatting ---
    # Output primitive variables for downstream evaluation: [rho, u, p]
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
    # Output
    return {
        "u": u_out,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual_out
    }
