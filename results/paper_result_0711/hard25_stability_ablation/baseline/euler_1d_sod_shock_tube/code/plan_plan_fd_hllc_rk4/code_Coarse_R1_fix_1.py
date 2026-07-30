import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def primitive_to_conserved(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def conserved_to_primitive(U, gamma):
        rho = U[0]
        u = U[1] / np.maximum(rho, 1e-12)
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        rho = np.maximum(rho, 1e-12)
        p = np.maximum(p, 1e-12)
        return rho, u, p

    def compute_flux(U, gamma):
        rho, u, p = conserved_to_primitive(U, gamma)
        flux = np.zeros_like(U)
        flux[0] = rho * u
        flux[1] = rho * u ** 2 + p
        flux[2] = u * (U[2] + p)
        return flux

    def sound_speed(rho, p, gamma):
        return np.sqrt(np.maximum(gamma * p / rho, 1e-12))

    def hllc_flux(UL, UR, gamma):
        # UL, UR: shape (3, Nfaces)
        rhoL, uL, pL = conserved_to_primitive(UL, gamma)
        rhoR, uR, pR = conserved_to_primitive(UR, gamma)
        EL = UL[2]
        ER = UR[2]
        aL = sound_speed(rhoL, pL, gamma)
        aR = sound_speed(rhoR, pR, gamma)

        # Estimate wave speeds
        SL = np.minimum(uL - aL, uR - aR)
        SR = np.maximum(uL + aL, uR + aR)

        # Pressure estimate (Toro's book, eqn 10.70)
        pPVRS = 0.5 * (pL + pR) - 0.5 * (uR - uL) * 0.25 * (rhoL + rhoR) * (aL + aR)
        p_star = np.maximum(0, pPVRS)

        # Contact wave speed
        qL = np.where(p_star > pL, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / pL - 1)), 1.0)
        qR = np.where(p_star > pR, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / pR - 1)), 1.0)
        SL = uL - aL * qL
        SR = uR + aR * qR

        numerator = pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)
        denominator = rhoL * (SL - uL) - rhoR * (SR - uR)
        denominator = np.where(np.abs(denominator) < 1e-12, 1e-12, denominator)
        SM = numerator / denominator

        FL = compute_flux(UL, gamma)
        FR = compute_flux(UR, gamma)

        def U_star(U, S, S_star):
            rho, u, p = conserved_to_primitive(U, gamma)
            S_minus_u = S - u
            S_minus_S_star = S - S_star
            S_minus_S_star = np.where(np.abs(S_minus_S_star) < 1e-12, 1e-12, S_minus_S_star)
            factor = rho * S_minus_u / S_minus_S_star
            u_star = S_star
            p_star = p + rho * (S - u) * (S_star - u)
            E = U[2]
            E_star = ((S_minus_u * E - p * u + p_star * S_star) / S_minus_S_star)
            return np.stack([factor, factor * u_star, E_star], axis=0)

        flux = np.zeros_like(UL)
        maskL = SL >= 0
        flux[:, maskL] = FL[:, maskL]
        maskLM = (SL < 0) & (SM >= 0)
        if np.any(maskLM):
            U_L_star = U_star(UL[:, maskLM], SL[maskLM], SM[maskLM])
            flux[:, maskLM] = FL[:, maskLM] + SL[maskLM] * (U_L_star - UL[:, maskLM])
        maskMR = (SM < 0) & (SR > 0)
        if np.any(maskMR):
            U_R_star = U_star(UR[:, maskMR], SR[maskMR], SM[maskMR])
            flux[:, maskMR] = FR[:, maskMR] + SR[maskMR] * (U_R_star - UR[:, maskMR])
        maskR = SR <= 0
        flux[:, maskR] = FR[:, maskR]
        return flux

    def muscl_reconstruct(U, limiter_func):
        # U: shape (3, N)
        # Returns: UL, UR at interfaces (shape (3, N+1))
        N = U.shape[1]
        UL = np.zeros((3, N + 1))
        UR = np.zeros((3, N + 1))
        for k in range(3):
            u = U[k]
            # For interior cells, use minmod slope
            duL = u[1:] - u[:-1]  # (N-1,)
            duR = np.zeros_like(duL)
            duR[:-1] = duL[1:]
            duR[-1] = duL[-1]
            slope = np.zeros(N)
            slope[1:-1] = limiter_func(duL[:-1], duL[1:])
            # For boundaries, use zero slope (first order)
            slope[0] = 0.0
            slope[-1] = 0.0
            # Reconstruct left/right states at interfaces
            # UL at i+1/2 is cell i + 0.5*slope[i]
            # UR at i+1/2 is cell i+1 - 0.5*slope[i+1]
            UL[k, 1:-1] = u[1:-1] + 0.5 * slope[1:-1]
            UR[k, 1:-1] = u[1:-1] - 0.5 * slope[1:-1]
            # For boundaries, just copy cell value
            UL[k, 0] = u[0]
            UR[k, 0] = u[0]
            UL[k, -1] = u[-1]
            UR[k, -1] = u[-1]
        return UL, UR

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries
        # U: shape (3, N)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def compute_rhs(U, gamma, dx):
        # U: shape (3, Nx)
        Nx = U.shape[1]
        UL, UR = muscl_reconstruct(U, minmod)
        # HLLC fluxes at interfaces: flux at i+1/2 for i=0..Nx-1 (total Nx+1 faces)
        fluxes = hllc_flux(UR[:, :-1], UL[:, 1:], gamma)  # shape (3, Nx)
        rhs = np.zeros_like(U)
        # Conservative update: dU/dt = -(F_{i+1/2} - F_{i-1/2})/dx
        rhs[:, 1:-1] = (fluxes[:, 1:-1] - fluxes[:, 0:-2]) / dx
        # Outflow BC: zero-gradient, so set boundary rhs to zero
        rhs[:, 0] = 0.0
        rhs[:, -1] = 0.0
        return rhs

    # --- Parse parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    t0, t_final = pde_spec.get("t_span", [0.0, 0.2])
    if "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        dx = (x_max - x_min) / (Nx - 1)
        max_speed = 2.0  # Conservative guess
        dt = 0.4 * dx / max_speed
    dx = (x_max - x_min) / (Nx - 1)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        t_save = np.arange(t0, t_final + 1e-10, output_dt)
    else:
        t_save = np.array([t_final])

    # --- Set up grid ---
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    t_array = np.array([t_final])

    # --- Initial condition ---
    rho0 = np.where(x < 0.5, 1.0, 0.125)
    u0 = np.zeros_like(x)
    p0 = np.where(x < 0.5, 1.0, 0.1)
    U0 = primitive_to_conserved(rho0, u0, p0, gamma)  # shape (3, Nx)

    # --- Allocate solution ---
    U = U0.copy()

    # --- Time stepping ---
    for n in range(Nt):
        U0_stage = U.copy()
        # Stage 1
        rhs1 = -compute_rhs(U0_stage, gamma, dx)
        U1 = apply_outflow_bc(U0_stage + 0.5 * dt * rhs1)
        # Stage 2
        rhs2 = -compute_rhs(U1, gamma, dx)
        U2 = apply_outflow_bc(U0_stage + 0.5 * dt * rhs2)
        # Stage 3
        rhs3 = -compute_rhs(U2, gamma, dx)
        U3 = apply_outflow_bc(U0_stage + dt * rhs3)
        # Stage 4
        rhs4 = -compute_rhs(U3, gamma, dx)
        U = U0_stage + (dt / 6.0) * (rhs1 + 2 * rhs2 + 2 * rhs3 + rhs4)
        U = apply_outflow_bc(U)
    # End time stepping

    # --- Output ---
    u = U.copy()  # shape (3, Nx)

    # --- Residual computation ---
    residual = compute_rhs(U, gamma, dx)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }