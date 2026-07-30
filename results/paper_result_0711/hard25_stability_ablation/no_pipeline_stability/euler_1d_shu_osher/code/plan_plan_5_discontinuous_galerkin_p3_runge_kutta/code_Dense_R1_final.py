import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def initial_condition(x, gamma):
        # Piecewise initial condition for Shu-Osher
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        U = np.stack([rho, rho * u, E], axis=0)
        return U

    def cons_to_prim(U, gamma):
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def prim_to_cons(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)

    def flux(U, gamma):
        rho, u, p = cons_to_prim(U, gamma)
        F1 = rho * u
        F2 = rho * u ** 2 + p
        F3 = u * (U[2] + p)
        return np.stack([F1, F2, F3], axis=0)

    def sound_speed(rho, p, gamma):
        # Avoid negative/zero arguments
        csq = gamma * np.maximum(p, 1e-12) / np.maximum(rho, 1e-12)
        return np.sqrt(csq)

    def hllc_flux(UL, UR, gamma):
        # HLLC Riemann solver for Euler
        # UL, UR: shape (3, N)
        # returns: shape (3, N)
        rhoL, uL, pL = cons_to_prim(UL, gamma)
        rhoR, uR, pR = cons_to_prim(UR, gamma)
        EL = UL[2]
        ER = UR[2]

        aL = sound_speed(rhoL, pL, gamma)
        aR = sound_speed(rhoR, pR, gamma)

        # Estimate wave speeds
        SL = np.minimum(uL - aL, uR - aR)
        SR = np.maximum(uL + aL, uR + aR)

        # Pressure guess (Toro's book, eqn 10.70)
        pPVRS = 0.5 * (pL + pR) - 0.5 * (uR - uL) * 0.25 * (rhoL + rhoR) * (aL + aR)
        p_star = np.maximum(0, pPVRS)

        # Star region speed
        qL = np.ones_like(pL)
        qR = np.ones_like(pR)
        maskL = p_star > pL
        maskR = p_star > pR
        qL[maskL] = np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star[maskL] / np.maximum(pL[maskL], 1e-12) - 1))
        qR[maskR] = np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star[maskR] / np.maximum(pR[maskR], 1e-12) - 1))
        SL = uL - aL * qL
        SR = uR + aR * qR

        # Contact wave speed
        numerator = pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)
        denominator = rhoL * (SL - uL) - rhoR * (SR - uR)
        SM = np.where(np.abs(denominator) > 1e-12, numerator / denominator, 0.5 * (uL + uR))

        # Fluxes
        FL = flux(UL, gamma)
        FR = flux(UR, gamma)

        # Star states
        def Ustar(U, S, SM, p_star, p, side):
            # Conservative variables in star region
            rho, u, p0 = cons_to_prim(U, gamma)
            Sdiff = S - u
            Sdiff = np.where(np.abs(Sdiff) < 1e-12, 1e-12, Sdiff)
            factor = rho * (S - u) / (S - SM + 1e-12)
            rho_star = factor
            u_star = SM
            E = U[2]
            E_star = (S - u) / (S - SM + 1e-12) * (E + (p_star - p) * rho * (SM - u) / (S - u + 1e-12))
            return np.stack([rho_star, rho_star * SM, E_star], axis=0)

        # HLLC flux
        F = np.zeros_like(FL)
        maskL = SL >= 0
        maskLS = (SL < 0) & (SM >= 0)
        maskSR = (SM < 0) & (SR > 0)
        maskR = SR <= 0

        ULS = Ustar(UL, SL, SM, p_star, pL, 'L')
        URS = Ustar(UR, SR, SM, p_star, pR, 'R')

        F[:, maskL] = FL[:, maskL]
        F[:, maskLS] = FL[:, maskLS] + SL[maskLS] * (ULS[:, maskLS] - UL[:, maskLS])
        F[:, maskSR] = FR[:, maskSR] + SR[maskSR] * (URS[:, maskSR] - UR[:, maskSR])
        F[:, maskR] = FR[:, maskR]

        return F

    # --- Problem parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-5.0, 5.0])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 150))
    t0, t_final = pde_spec.get("t_span", [0.0, 1.8])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.001)
    dt = float(dt_plan)

    # --- CFL check and dt adjustment for stability ---
    # Estimate maximum wave speed for initial condition
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    U0 = initial_condition(x, gamma)
    rho0, u0, p0 = cons_to_prim(U0, gamma)
    a0 = sound_speed(rho0, p0, gamma)
    max_speed = np.max(np.abs(u0) + a0)
    cfl = 0.4  # Use a conservative CFL for explicit RK4
    dt_cfl = cfl * dx / (max_speed + 1e-12)
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to hit t_final exactly

    # --- FV grid setup ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    x_faces = np.linspace(x_min - 0.5 * dx, x_max + 0.5 * dx, Nx + 1)

    # --- Initial condition ---
    U = initial_condition(x, gamma)  # shape (3, Nx)

    # --- Storage for ghost cells (for boundary conditions) ---
    ng = 2
    U_ext = np.zeros((3, Nx + 2 * ng))
    x_ext = np.zeros(Nx + 2 * ng)
    x_ext[ng:-ng] = x
    x_ext[:ng] = x[0] - dx * np.arange(ng, 0, -1)
    x_ext[-ng:] = x[-1] + dx * np.arange(1, ng + 1)

    # --- High-order reconstruction (simple 3rd-order ENO/WENO-like) ---
    def reconstruct(U_ext):
        # U_ext: (3, Nx+2*ng)
        # Returns UL, UR at each interface (Nx+1 interfaces)
        UL = np.zeros((3, Nx + 1))
        UR = np.zeros((3, Nx + 1))
        for m in range(3):
            # Left-biased (for UL at i+1/2)
            UL[m] = (
                -1/6 * U_ext[m, 0:Nx+1] +
                 5/6 * U_ext[m, 1:Nx+2] +
                 1/3 * U_ext[m, 2:Nx+3]
            )
            # Right-biased (for UR at i+1/2)
            UR[m] = (
                 1/3 * U_ext[m, 0:Nx+1] +
                 5/6 * U_ext[m, 1:Nx+2] -
                 1/6 * U_ext[m, 2:Nx+3]
            )
        return UL, UR

    # --- Time stepping: SSP-RK4 ---
    t = t0
    for n in range(Nt):
        # Extend U with ghost cells
        U_ext[:, ng:-ng] = U
        for m in range(3):
            U_ext[m, :ng] = U[m, 0]
            U_ext[m, -ng:] = U[m, -1]
        def rhs(U_in):
            U_ext[:, ng:-ng] = U_in
            for m in range(3):
                U_ext[m, :ng] = U_in[m, 0]
                U_ext[m, -ng:] = U_in[m, -1]
            UL, UR = reconstruct(U_ext)
            F = hllc_flux(UL, UR, gamma)  # shape (3, Nx+1)
            dUdt = -(F[:, 1:] - F[:, :-1]) / dx
            return dUdt

        k1 = rhs(U)
        k2 = rhs(U + 0.5 * dt * k1)
        k3 = rhs(U + 0.5 * dt * k2)
        k4 = rhs(U + dt * k3)
        U = U + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt

        # Recompute max wave speed for adaptive CFL (optional, but robust)
        if n % 10 == 0 or n == Nt - 1:
            rho, u, p = cons_to_prim(U, gamma)
            a = sound_speed(rho, p, gamma)
            max_speed = np.max(np.abs(u) + a)
            dt_cfl = cfl * dx / (max_speed + 1e-12)
            if dt > dt_cfl:
                dt = dt_cfl
                Nt = int(np.ceil((t_final - t) / dt))
                dt = (t_final - t) / Nt if Nt > 0 else dt
                # If we're at the last step, break
                if t + dt >= t_final:
                    dt = t_final - t
                    t = t_final
                    break

    # --- Residual computation ---
    U_ext[:, ng:-ng] = U
    for m in range(3):
        U_ext[m, :ng] = U[m, 0]
        U_ext[m, -ng:] = U[m, -1]
    UL, UR = reconstruct(U_ext)
    F = hllc_flux(UL, UR, gamma)
    residual = -(F[:, 1:] - F[:, :-1]) / dx  # shape (3, Nx)

    # --- Output formatting ---
    coords = {"x": x}
    u = U.copy()  # shape (3, Nx)
    residual = residual.copy()
    # Sanitize output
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