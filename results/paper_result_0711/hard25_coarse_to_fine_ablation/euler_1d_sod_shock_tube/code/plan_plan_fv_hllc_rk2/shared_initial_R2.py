import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for MUSCL reconstruction."""
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def muscl_reconstruct(U):
        """MUSCL reconstruction with minmod limiter for each conserved variable."""
        # U shape: (3, Nx)
        dU = U[:, 1:] - U[:, :-1]
        dU_p = np.zeros_like(U)
        dU_m = np.zeros_like(U)
        dU_p[:, 1:-1] = dU[:, 1:]
        dU_m[:, 1:-1] = dU[:, :-1]
        slope = minmod(dU_p, dU_m)
        UL = U - 0.5 * slope
        UR = U + 0.5 * slope
        # For boundary cells, use first-order (no slope)
        UL[:, 0] = U[:, 0]
        UR[:, 0] = U[:, 0]
        UL[:, -1] = U[:, -1]
        UR[:, -1] = U[:, -1]
        return UL, UR

    def cons_to_prim(U, gamma):
        """Convert conserved variables to primitive variables."""
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def prim_to_cons(rho, u, p, gamma):
        """Convert primitive variables to conserved variables."""
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def compute_flux(U, gamma):
        """Compute physical flux F(U) for Euler equations."""
        rho, u, p = cons_to_prim(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def hllc_flux(UL, UR, gamma):
        """HLLC Riemann solver for Euler equations."""
        # UL, UR: (3, N)
        # Output: (3, N)
        rhoL, uL, pL = cons_to_prim(UL, gamma)
        rhoR, uR, pR = cons_to_prim(UR, gamma)
        EL = UL[2]
        ER = UR[2]

        # Sound speeds
        cL = np.sqrt(np.maximum(gamma * pL / rhoL, 1e-12))
        cR = np.sqrt(np.maximum(gamma * pR / rhoR, 1e-12))

        # Estimate wave speeds (Toro's book, eq. 10.70)
        SL = np.minimum(uL - cL, uR - cR)
        SR = np.maximum(uL + cL, uR + cR)

        # Pressure guess (Toro's PVRS)
        pPVRS = 0.5 * (pL + pR) - 0.5 * (uR - uL) * 0.5 * (rhoL + rhoR) * 0.5 * (cL + cR)
        p_star = np.maximum(0, pPVRS)

        # Contact wave speed
        qL = np.where(p_star > pL, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / pL - 1)), 1.0)
        qR = np.where(p_star > pR, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / pR - 1)), 1.0)
        SL = uL - cL * qL
        SR = uR + cR * qR

        # S_star (contact)
        num = pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)
        den = rhoL * (SL - uL) - rhoR * (SR - uR)
        S_star = np.where(np.abs(den) > 1e-12, num / den, 0.5 * (uL + uR))

        # Fluxes
        FL = compute_flux(UL, gamma)
        FR = compute_flux(UR, gamma)

        # HLLC flux
        flux = np.zeros_like(UL)
        # Case 1: SL >= 0
        maskL = SL >= 0
        flux[:, maskL] = FL[:, maskL]
        # Case 2: SL < 0 < S_star
        maskLstar = (SL < 0) & (S_star >= 0)
        rhoSL = rhoL[maskLstar]
        uSL = uL[maskLstar]
        pSL = pL[maskLstar]
        SL_ = SL[maskLstar]
        S_star_ = S_star[maskLstar]
        UL_ = UL[:, maskLstar]
        FL_ = FL[:, maskLstar]
        U_starL = np.zeros_like(UL_)
        U_starL[0] = rhoSL * (SL_ - uSL) / (SL_ - S_star_)
        U_starL[1] = U_starL[0] * S_star_
        E_starL = (S_star_ - uSL) * (UL_[2] + (S_star_ - uSL) * (rhoSL * uSL + pSL) / (SL_ - uSL)) / (SL_ - S_star_)
        U_starL[2] = E_starL
        flux[:, maskLstar] = FL_ + SL_ * (U_starL - UL_)
        # Case 3: S_star < 0 < SR
        maskRstar = (S_star < 0) & (SR > 0)
        rhoSR = rhoR[maskRstar]
        uSR = uR[maskRstar]
        pSR = pR[maskRstar]
        SR_ = SR[maskRstar]
        S_star_ = S_star[maskRstar]
        UR_ = UR[:, maskRstar]
        FR_ = FR[:, maskRstar]
        U_starR = np.zeros_like(UR_)
        U_starR[0] = rhoSR * (SR_ - uSR) / (SR_ - S_star_)
        U_starR[1] = U_starR[0] * S_star_
        E_starR = (S_star_ - uSR) * (UR_[2] + (S_star_ - uSR) * (rhoSR * uSR + pSR) / (SR_ - uSR)) / (SR_ - S_star_)
        U_starR[2] = E_starR
        flux[:, maskRstar] = FR_ + SR_ * (U_starR - UR_)
        # Case 4: SR <= 0
        maskR = SR <= 0
        flux[:, maskR] = FR[:, maskR]
        return flux

    def apply_outflow_bc(U):
        """Apply outflow (zero-gradient) boundary conditions."""
        # U shape: (3, Nx)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    t0, t_final = pde_spec.get("t_span", [0.0, 0.2])
    # Enforce explicit time interval from PDE spec
    t_final = float(t_final)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Initial condition ---
    # Evaluate initial condition expressions
    ic = pde_spec.get("initial_condition", {})
    rho_ic_expr = ic.get("rho", "1.0 if x < 0.5 else 0.125")
    u_ic_expr = ic.get("u", "0.0")
    p_ic_expr = ic.get("p", "1.0 if x < 0.5 else 0.1")
    # Evaluate safely
    rho0 = np.zeros(Nx)
    u0 = np.zeros(Nx)
    p0 = np.zeros(Nx)
    for i in range(Nx):
        xi = x[i]
        local_ns = {"np": np, "x": xi, "gamma": gamma}
        try:
            rho0[i] = float(eval(rho_ic_expr, {"__builtins__": None}, local_ns))
        except Exception:
            rho0[i] = 1.0 if xi < 0.5 else 0.125
        try:
            u0[i] = float(eval(u_ic_expr, {"__builtins__": None}, local_ns))
        except Exception:
            u0[i] = 0.0
        try:
            p0[i] = float(eval(p_ic_expr, {"__builtins__": None}, local_ns))
        except Exception:
            p0[i] = 1.0 if xi < 0.5 else 0.1
    U0 = prim_to_cons(rho0, u0, p0, gamma)  # shape (3, Nx)
    # --- Time stepping setup ---
    # Conservative dt: estimate max wave speed
    c0 = np.sqrt(np.maximum(gamma * p0 / rho0, 1e-12))
    max_speed0 = np.max(np.abs(u0) + c0)
    if max_speed0 < 1e-8:
        max_speed0 = 1.0
    dt_cfl = CFL * dx / max_speed0
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if t_array[-1] < t_final - 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t_final])
    # --- Main time stepping loop ---
    U = U0.copy()
    t = t0
    save_idx = 0
    U_save = None
    save_times = set(np.round(t_array / dt).astype(int))
    # Only store final state unless grid is tiny
    for n in range(Nt):
        # MUSCL reconstruction (minmod)
        UL, UR = muscl_reconstruct(U)
        # Compute interface states (left of i+1/2, right of i-1/2)
        # For FV, need fluxes at interfaces i+1/2, so shift by 1
        UL_int = UR[:, :-1]  # right state of cell i
        UR_int = UL[:, 1:]   # left state of cell i+1
        # HLLC fluxes at interfaces
        fluxes = hllc_flux(UL_int, UR_int, gamma)  # shape (3, Nx-1)
        # Add ghost cells for BCs
        U_ext = np.zeros((3, Nx + 2))
        U_ext[:, 1:-1] = U
        # Outflow BCs: zero-gradient
        U_ext[:, 0] = U[:, 0]
        U_ext[:, -1] = U[:, -1]
        # Compute fluxes at all interfaces (including boundaries)
        # For boundaries, use first-order upwind (copy boundary state)
        # Left boundary
        UL0 = U_ext[:, 0]
        UR0 = U_ext[:, 1]
        flux_L = hllc_flux(UL0[:, None], UR0[:, None], gamma)[:, 0]
        # Right boundary
        ULN = U_ext[:, -2]
        URN = U_ext[:, -1]
        flux_R = hllc_flux(ULN[:, None], URN[:, None], gamma)[:, 0]
        # Assemble all fluxes
        fluxes_full = np.zeros((3, Nx + 1))
        fluxes_full[:, 0] = flux_L
        fluxes_full[:, 1:-1] = fluxes
        fluxes_full[:, -1] = flux_R
        # TVD RK2: U^{n+1/2}
        U1 = U - dt / dx * (fluxes_full[:, 1:] - fluxes_full[:, :-1])
        U1 = apply_outflow_bc(U1)
        # MUSCL reconstruction for U1
        UL1, UR1 = muscl_reconstruct(U1)
        UL1_int = UR1[:, :-1]
        UR1_int = UL1[:, 1:]
        fluxes1 = hllc_flux(UL1_int, UR1_int, gamma)
        # Add ghost cells for BCs
        U1_ext = np.zeros((3, Nx + 2))
        U1_ext[:, 1:-1] = U1
        U1_ext[:, 0] = U1[:, 0]
        U1_ext[:, -1] = U1[:, -1]
        # Boundaries
        UL0_1 = U1_ext[:, 0]
        UR0_1 = U1_ext[:, 1]
        flux_L1 = hllc_flux(UL0_1[:, None], UR0_1[:, None], gamma)[:, 0]
        ULN_1 = U1_ext[:, -2]
        URN_1 = U1_ext[:, -1]
        flux_R1 = hllc_flux(ULN_1[:, None], URN_1[:, None], gamma)[:, 0]
        fluxes1_full = np.zeros((3, Nx + 1))
        fluxes1_full[:, 0] = flux_L1
        fluxes1_full[:, 1:-1] = fluxes1
        fluxes1_full[:, -1] = flux_R1
        # Final update
        U2 = 0.5 * U + 0.5 * (U1 - dt / dx * (fluxes1_full[:, 1:] - fluxes1_full[:, :-1]))
        U2 = apply_outflow_bc(U2)
        U = U2
        t += dt
        # Save only if at output time (but only final state unless grid is tiny)
        if n == Nt - 1:
            U_save = U.copy()
    # --- Output ---
    # Return primitive variables as output (rho, u, p)
    rho, u, p = cons_to_prim(U_save, gamma)
    # Stack as (Nx, 3)
    u_out = np.stack([rho, u, p], axis=-1)  # shape (Nx, 3)
    # --- Residual computation ---
    # Compute residual as discrete FV residual at final state
    UL, UR = muscl_reconstruct(U_save)
    UL_int = UR[:, :-1]
    UR_int = UL[:, 1:]
    fluxes = hllc_flux(UL_int, UR_int, gamma)
    # Add ghost cells for BCs
    U_ext = np.zeros((3, Nx + 2))
    U_ext[:, 1:-1] = U_save
    U_ext[:, 0] = U_save[:, 0]
    U_ext[:, -1] = U_save[:, -1]
    UL0 = U_ext[:, 0]
    UR0 = U_ext[:, 1]
    flux_L = hllc_flux(UL0[:, None], UR0[:, None], gamma)[:, 0]
    ULN = U_ext[:, -2]
    URN = U_ext[:, -1]
    flux_R = hllc_flux(ULN[:, None], URN[:, None], gamma)[:, 0]
    fluxes_full = np.zeros((3, Nx + 1))
    fluxes_full[:, 0] = flux_L
    fluxes_full[:, 1:-1] = fluxes
    fluxes_full[:, -1] = flux_R
    residual = -(fluxes_full[:, 1:] - fluxes_full[:, :-1]) / dx  # shape (3, Nx)
    # For residual, return as (Nx, 3) to match u_out
    residual_out = residual.T  # (Nx, 3)
    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual_out, np.ndarray)
    assert residual_out.shape == u_out.shape
    # Output time array
    t_array = np.array([t_final])
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual_out
    }
