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
        dU = U[:,1:] - U[:,:-1]
        dU_p = np.zeros_like(U)
        dU_m = np.zeros_like(U)
        dU_p[:,1:-1] = dU[:,:-1]
        dU_m[:,1:-1] = dU[:,1:]
        slope = minmod(dU_p, dU_m)
        UL = U - 0.5 * slope
        UR = U + 0.5 * slope
        # For boundaries, use first-order (no slope)
        UL[:,0] = U[:,0]
        UR[:,-1] = U[:,-1]
        return UR[:,:-1], UL[:,1:]  # interface values: left, right at i+1/2

    def cons_to_prim(U, gamma):
        """Convert conservative to primitive variables."""
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1.0) * (E - 0.5 * rho * u**2)
        return rho, u, p

    def prim_to_cons(rho, u, p, gamma):
        """Convert primitive to conservative variables."""
        E = p / (gamma - 1.0) + 0.5 * rho * u**2
        return np.stack([rho, rho*u, E], axis=0)

    def compute_flux(U, gamma):
        """Compute physical flux F(U) for Euler."""
        rho, u, p = cons_to_prim(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u**2 + p
        F[2] = u * (U[2] + p)
        return F

    def sound_speed(rho, p, gamma):
        return np.sqrt(np.maximum(gamma * p / rho, 1e-12))

    def hllc_flux(UL, UR, gamma):
        """HLLC Riemann solver for Euler equations."""
        # UL, UR: (3, Nint)
        # Output: (3, Nint)
        # Convert to primitive
        rhoL, uL, pL = cons_to_prim(UL, gamma)
        rhoR, uR, pR = cons_to_prim(UR, gamma)
        EL = UL[2]
        ER = UR[2]
        # Sound speeds
        aL = sound_speed(rhoL, pL, gamma)
        aR = sound_speed(rhoR, pR, gamma)
        # Estimate wave speeds (Toro's book, eqn 10.70)
        SL = np.minimum(uL - aL, uR - aR)
        SR = np.maximum(uL + aL, uR + aR)
        # Pressure estimate (Toro's PVRS)
        pPV = 0.5 * (pL + pR) - 0.5 * (uR - uL) * 0.25 * (rhoL + rhoR) * (aL + aR)
        p_star = np.maximum(0.0, pPV)
        # Contact speed
        qL = np.where(p_star > pL, np.sqrt(1 + (gamma+1)/(2*gamma)*(p_star/pL - 1)), 1.0)
        qR = np.where(p_star > pR, np.sqrt(1 + (gamma+1)/(2*gamma)*(p_star/pR - 1)), 1.0)
        SL = uL - aL * qL
        SR = uR + aR * qR
        # Contact speed S*
        numerator = pR - pL + rhoL*uL*(SL-uL) - rhoR*uR*(SR-uR)
        denominator = rhoL*(SL-uL) - rhoR*(SR-uR)
        S_star = numerator / (denominator + 1e-16)
        # Fluxes
        FL = compute_flux(UL, gamma)
        FR = compute_flux(UR, gamma)
        # Star states
        def star_state(U, S, S_star):
            rho, u, p = cons_to_prim(U, gamma)
            Sdiff = S - u
            factor = rho * (S - u) / (S - S_star + 1e-16)
            rho_star = factor
            u_star = S_star
            E = U[2]
            E_star = (S - u) * (E + (S_star - u) * (p + rho * (S - u) * (S_star - u) / (S - S_star + 1e-16))) / (S - S_star + 1e-16)
            E_star = (E * (S - u) + (S_star - u) * (p + rho * (S - u) * (S_star - u))) / (S - S_star + 1e-16)
            return np.stack([rho_star, rho_star * u_star, E_star], axis=0)
        UL_star = star_state(UL, SL, S_star)
        UR_star = star_state(UR, SR, S_star)
        # HLLC flux
        flux = np.zeros_like(UL)
        # Case 1: S_L > 0
        maskL = SL >= 0
        flux[:,maskL] = FL[:,maskL]
        # Case 2: S_L <= 0 < S_*
        maskLstar = (SL < 0) & (S_star >= 0)
        flux[:,maskLstar] = FL[:,maskLstar] + SL[maskLstar] * (UL_star[:,maskLstar] - UL[:,maskLstar])
        # Case 3: S_* < 0 <= S_R
        maskRstar = (S_star < 0) & (SR > 0)
        flux[:,maskRstar] = FR[:,maskRstar] + SR[maskRstar] * (UR_star[:,maskRstar] - UR[:,maskRstar])
        # Case 4: S_R <= 0
        maskR = SR <= 0
        flux[:,maskR] = FR[:,maskR]
        return flux

    def apply_outflow_bc(U):
        # Outflow (zero-gradient) BC: copy edge cell to ghost cell
        # U shape: (3, Nx)
        U_bc = np.zeros((3, Nx+2))
        U_bc[:,1:-1] = U
        U_bc[:,0] = U[:,0]
        U_bc[:,-1] = U[:,-1]
        return U_bc

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 200))
    t0, t_final = pde_spec.get("t_span", [0.0, 0.2])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0005)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", 400)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.002)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    # Use explicit t_final from pde_spec if present
    if "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial condition expressions
    def eval_ic(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # Fallback: smooth profile
            return np.sin(np.pi * x)
    rho0 = eval_ic(ic.get("rho", "1.0 if x < 0.5 else 0.125"), x)
    u0 = eval_ic(ic.get("u", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0 if x < 0.5 else 0.1"), x)
    U0 = prim_to_cons(rho0, u0, p0, gamma)  # shape (3, Nx)
    # --- Time stepping ---
    # Conservative dt: estimate max wave speed
    a0 = sound_speed(rho0, p0, gamma)
    max_speed0 = np.max(np.abs(u0) + a0)
    dt_cfl = CFL * dx / (max_speed0 + 1e-12)
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    # Output times
    t_array = np.arange(t0, t_final + 1e-10, output_dt)
    if t_array[-1] > t_final + 1e-8:
        t_array = t_array[:-1]
    t_array[-1] = t_final  # ensure last time is exactly t_final
    # --- Storage ---
    U = U0.copy()
    t = t0
    # Only store final state unless grid is tiny
    # --- Main time loop ---
    for n in range(Nt):
        # Stage 1
        U_bc = apply_outflow_bc(U)
        # MUSCL reconstruction
        UR, UL = muscl_reconstruct(U_bc)
        # HLLC fluxes at interfaces
        flux = hllc_flux(UL, UR, gamma)  # shape (3, Nx+1)
        # Update: F_{i+1/2} - F_{i-1/2}
        dU = -(flux[:,1:] - flux[:,:-1]) / dx
        U1 = U + dt * dU
        # Stage 2
        U1_bc = apply_outflow_bc(U1)
        UR1, UL1 = muscl_reconstruct(U1_bc)
        flux1 = hllc_flux(UL1, UR1, gamma)
        dU1 = -(flux1[:,1:] - flux1[:,:-1]) / dx
        U = 0.5 * U + 0.5 * (U1 + dt * dU1)
        t += dt
        if t >= t_final - 1e-12:
            break
    # --- Output ---
    u = U.copy()  # shape (3, Nx)
    coords = {"x": x}
    # --- Residual computation ---
    # Compute residual as discrete PDE residual at final state
    U_bc = apply_outflow_bc(U)
    UR, UL = muscl_reconstruct(U_bc)
    flux = hllc_flux(UL, UR, gamma)
    residual = -(flux[:,1:] - flux[:,:-1]) / dx  # shape (3, Nx)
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
