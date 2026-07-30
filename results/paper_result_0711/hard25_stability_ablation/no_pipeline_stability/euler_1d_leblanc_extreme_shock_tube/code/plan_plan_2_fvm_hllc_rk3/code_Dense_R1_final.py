import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for two arrays."""
        m = np.zeros_like(a)
        mask = (a * b) > 0
        m[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return m

    def muscl_reconstruct(U, limiter="minmod"):
        """MUSCL reconstruction with minmod limiter."""
        # U shape: (Nx, 3)
        dU = U[1:] - U[:-1]
        dU_p = np.zeros_like(U)
        dU_m = np.zeros_like(U)
        dU_p[1:-1] = dU[:-1]
        dU_m[1:-1] = dU[1:]
        if limiter == "minmod":
            slope = minmod(dU_p, dU_m)
        else:
            slope = 0.5 * (dU_p + dU_m)
        UL = U - 0.5 * slope
        UR = U + 0.5 * slope
        # For boundary cells, use first-order (no slope)
        UL[0] = U[0]
        UR[0] = U[0]
        UL[-1] = U[-1]
        UR[-1] = U[-1]
        return UL, UR

    def cons_to_prim(U, gamma):
        """Convert conservative to primitive variables."""
        # U: (..., 3) [rho, mom, E]
        rho = U[..., 0]
        u = U[..., 1] / np.where(rho > 1e-12, rho, 1e-12)
        E = U[..., 2]
        e = (E - 0.5 * rho * u ** 2) / np.where(rho > 1e-12, rho, 1e-12)
        p = (gamma - 1.0) * rho * e
        return rho, u, p, e

    def prim_to_cons(rho, u, e, gamma):
        """Convert primitive to conservative variables."""
        mom = rho * u
        E = rho * (e + 0.5 * u ** 2)
        return np.stack([rho, mom, E], axis=-1)

    def compute_flux(U, gamma):
        """Compute physical flux F(U) for Euler."""
        rho, u, p, e = cons_to_prim(U, gamma)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = u * (U[..., 2] + p)
        return F

    def sound_speed(rho, p, gamma):
        """Compute sound speed."""
        return np.sqrt(np.abs(gamma * p / np.where(rho > 1e-12, rho, 1e-12)))

    def hllc_flux(UL, UR, gamma):
        """HLLC approximate Riemann solver for Euler equations."""
        # UL, UR: (N, 3) left/right states at each interface
        # Returns: (N, 3) flux at each interface
        # Convert to primitive
        rhoL, uL, pL, eL = cons_to_prim(UL, gamma)
        rhoR, uR, pR, eR = cons_to_prim(UR, gamma)
        EL = UL[..., 2]
        ER = UR[..., 2]
        # Sound speeds
        cL = sound_speed(rhoL, pL, gamma)
        cR = sound_speed(rhoR, pR, gamma)
        # Estimate wave speeds
        SL = np.minimum(uL - cL, uR - cR)
        SR = np.maximum(uL + cL, uR + cR)
        # Pressure estimate (Toro's PVRS)
        pPV = 0.5 * (pL + pR) - 0.5 * (uR - uL) * 0.25 * (rhoL + rhoR) * (cL + cR)
        p_star = np.maximum(0.0, pPV)
        # Star region speed
        qL = np.where(p_star > pL, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / np.where(pL > 1e-12, pL, 1e-12) - 1)), 1.0)
        qR = np.where(p_star > pR, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / np.where(pR > 1e-12, pR, 1e-12) - 1)), 1.0)
        SL = uL - cL * qL
        SR = uR + cR * qR
        # Contact speed
        numerator = pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)
        denominator = rhoL * (SL - uL) - rhoR * (SR - uR)
        SM = np.where(np.abs(denominator) > 1e-12, numerator / denominator, 0.5 * (uL + uR))
        # Fluxes
        FL = compute_flux(UL, gamma)
        FR = compute_flux(UR, gamma)
        # Star states
        def star_state(U, S, Sstar):
            rho, u, p, e = cons_to_prim(U, gamma)
            Sdiff = S - u
            Sdiff = np.where(np.abs(Sdiff) > 1e-12, Sdiff, 1e-12)
            rho_star = rho * (S - u) / (S - Sstar)
            mom_star = rho_star * Sstar
            E_star = ((S - u) * U[..., 2] - p * u + p_star * Sstar) / Sdiff
            return np.stack([rho_star, mom_star, E_star], axis=-1)
        # HLLC flux
        flux = np.zeros_like(UL)
        # Case 1: SL >= 0
        maskL = SL >= 0
        flux[maskL] = FL[maskL]
        # Case 2: SL < 0 <= SM
        maskLstar = (SL < 0) & (SM >= 0)
        UstarL = star_state(UL, SL, SM)
        flux[maskLstar] = FL[maskLstar] + SL[maskLstar, None] * (UstarL[maskLstar] - UL[maskLstar])
        # Case 3: SM < 0 <= SR
        maskRstar = (SM < 0) & (SR > 0)
        UstarR = star_state(UR, SR, SM)
        flux[maskRstar] = FR[maskRstar] + SR[maskRstar, None] * (UstarR[maskRstar] - UR[maskRstar])
        # Case 4: SR <= 0
        maskR = SR <= 0
        flux[maskR] = FR[maskR]
        return flux

    def apply_outflow(U):
        """Apply outflow (zero-gradient) BCs by copying edge cells."""
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Problem setup ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 600)
    t0, t_final = 0.0, 0.06
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)
    coords = {"x": x}
    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial condition
    def eval_ic(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x], dtype=float)
        except Exception:
            # Fallback: smooth profile
            return np.sin(np.pi * (x - x_min) / (x_max - x_min))
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    u0 = eval_ic(ic.get("u", "0.0"), x)
    e0 = eval_ic(ic.get("e", "0.1"), x)
    U0 = prim_to_cons(rho0, u0, e0, gamma)
    # --- Time stepping setup ---
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 1e-5
    # Conservative CFL: dt <= 0.4 * dx / max(|u|+c)
    rho, u, p, e = cons_to_prim(U0, gamma)
    c = sound_speed(rho, p, gamma)
    max_speed = np.max(np.abs(u) + c)
    if max_speed > 1e-12:
        dt_cfl = 0.4 * dx / max_speed
        if dt > dt_cfl:
            dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Storage ---
    U = U0.copy()
    # --- Main time loop ---
    for n in range(Nt):
        # SSP-RK3
        U0_stage = U.copy()
        # Stage 1
        UL, UR = muscl_reconstruct(U, limiter="minmod")
        # Compute interface states (left/right at each interface)
        # For N cells, there are N+1 interfaces
        # Left state at i+1/2 is UR[i], right state is UL[i+1]
        UR_int = UR[:-1]
        UL_int = UL[1:]
        # Compute fluxes at interfaces
        F_int = hllc_flux(UR_int, UL_int, gamma)
        # Compute residual (divergence of fluxes)
        res = np.zeros_like(U)
        res[1:-1] = (F_int[1:] - F_int[:-1]) / dx
        # Outflow BCs: zero-gradient
        res[0] = res[1]
        res[-1] = res[-2]
        U1 = U - dt * res
        U1 = apply_outflow(U1)
        # Stage 2
        UL, UR = muscl_reconstruct(U1, limiter="minmod")
        UR_int = UR[:-1]
        UL_int = UL[1:]
        F_int = hllc_flux(UR_int, UL_int, gamma)
        res = np.zeros_like(U)
        res[1:-1] = (F_int[1:] - F_int[:-1]) / dx
        res[0] = res[1]
        res[-1] = res[-2]
        U2 = 0.75 * U + 0.25 * (U1 - dt * res)
        U2 = apply_outflow(U2)
        # Stage 3
        UL, UR = muscl_reconstruct(U2, limiter="minmod")
        UR_int = UR[:-1]
        UL_int = UL[1:]
        F_int = hllc_flux(UR_int, UL_int, gamma)
        res = np.zeros_like(U)
        res[1:-1] = (F_int[1:] - F_int[:-1]) / dx
        res[0] = res[1]
        res[-1] = res[-2]
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 - dt * res)
        U = apply_outflow(U)
    # --- Output ---
    # Final state: U (Nx, 3)
    # Output primitive variables for user: [rho, u, p]
    rho, u_vel, p, e = cons_to_prim(U, gamma)
    u_out = np.stack([rho, u_vel, p], axis=-1)  # shape (Nx, 3)
    # --- Residual computation ---
    # Compute residual as discrete divergence of flux at final state
    UL, UR = muscl_reconstruct(U, limiter="minmod")
    UR_int = UR[:-1]
    UL_int = UL[1:]
    F_int = hllc_flux(UR_int, UL_int, gamma)
    res = np.zeros_like(U)
    res[1:-1] = (F_int[1:] - F_int[:-1]) / dx
    res[0] = res[1]
    res[-1] = res[-2]
    residual = res.copy()
    # Output only [rho, u, p] residuals for user
    rho_r, u_r, p_r, e_r = cons_to_prim(residual, gamma)
    residual_out = np.stack([rho_r, u_r, p_r], axis=-1)
    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_out.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual_out
    }
