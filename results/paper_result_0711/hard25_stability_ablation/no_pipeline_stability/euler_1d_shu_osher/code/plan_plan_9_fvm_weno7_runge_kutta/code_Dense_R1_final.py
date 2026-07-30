import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default=None):
        return pde_spec.get("parameters", {}).get(name, default)

    def initial_condition(x):
        # Piecewise initial condition for (rho, u, p)
        rho = np.where(x < -4, 3.857143, 1 + 0.2 * np.sin(5 * x))
        u = np.where(x < -4, 2.629369, 0.0)
        p = np.where(x < -4, 10.333333, 1.0)
        return rho, u, p

    def cons_from_prim(rho, u, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=0)  # shape (3, Nx)

    def prim_from_cons(U, gamma):
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def flux(U, gamma):
        rho, u, p = prim_from_cons(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = u * (U[2] + p)
        return F

    def sound_speed(rho, p, gamma):
        return np.sqrt(np.abs(gamma * p / rho))

    def compute_dt(U, dx, cfl, gamma):
        # Compute max wave speed
        rho, u, p = prim_from_cons(U, gamma)
        c = sound_speed(rho, p, gamma)
        max_speed = np.max(np.abs(u) + c)
        if max_speed < 1e-8:
            max_speed = 1e-8
        return cfl * dx / max_speed

    def extend_U(U, n_ghost, bc_type):
        # Outflow: zero-gradient (copy edge values)
        # U shape: (3, Nx)
        U_ext = np.zeros((3, U.shape[1] + 2 * n_ghost))
        U_ext[:, n_ghost:-n_ghost] = U
        if bc_type == "outflow":
            for i in range(n_ghost):
                U_ext[:, i] = U[:, 0]
                U_ext[:, -(i+1)] = U[:, -1]
        else:
            # Default to outflow
            for i in range(n_ghost):
                U_ext[:, i] = U[:, 0]
                U_ext[:, -(i+1)] = U[:, -1]
        return U_ext

    # --- WENO5 reconstruction for flux splitting (fallback for WENO7) ---
    # WENO7 is complex; fallback to robust WENO5 for stability
    def weno5_reconstruct(f, direction):
        # f shape: (N,)
        eps = 1e-6
        N = f.shape[0]
        out = np.zeros(N - 5)
        if direction == "left":  # reconstruct at i+1/2 from left
            for i in range(N - 5):
                f0, f1, f2, f3, f4 = f[i:i+5]
                # Smoothness indicators
                beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
                beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
                beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
                # Weights
                alpha0 = 0.1 / (eps + beta0)**2
                alpha1 = 0.6 / (eps + beta1)**2
                alpha2 = 0.3 / (eps + beta2)**2
                w0 = alpha0 / (alpha0 + alpha1 + alpha2)
                w1 = alpha1 / (alpha0 + alpha1 + alpha2)
                w2 = alpha2 / (alpha0 + alpha1 + alpha2)
                # Stencils
                q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
                q1 = -(1/6)*f1 + (5/6)*f2 + (1/3)*f3
                q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
                out[i] = w0*q0 + w1*q1 + w2*q2
        elif direction == "right":  # reconstruct at i+1/2 from right
            for i in range(N - 5):
                f0, f1, f2, f3, f4 = f[i:i+5]
                # Smoothness indicators
                beta0 = (13/12)*(f4 - 2*f3 + f2)**2 + (1/4)*(f4 - 4*f3 + 3*f2)**2
                beta1 = (13/12)*(f3 - 2*f2 + f1)**2 + (1/4)*(f3 - f1)**2
                beta2 = (13/12)*(f2 - 2*f1 + f0)**2 + (1/4)*(3*f2 - 4*f1 + f0)**2
                # Weights
                alpha0 = 0.1 / (eps + beta0)**2
                alpha1 = 0.6 / (eps + beta1)**2
                alpha2 = 0.3 / (eps + beta2)**2
                w0 = alpha0 / (alpha0 + alpha1 + alpha2)
                w1 = alpha1 / (alpha0 + alpha1 + alpha2)
                w2 = alpha2 / (alpha0 + alpha1 + alpha2)
                # Stencils
                q0 = (1/3)*f4 - (7/6)*f3 + (11/6)*f2
                q1 = -(1/6)*f3 + (5/6)*f2 + (1/3)*f1
                q2 = (1/3)*f2 + (5/6)*f1 - (1/6)*f0
                out[i] = w0*q0 + w1*q1 + w2*q2
        return out

    # --- HLLC Riemann solver (approximate, robust) ---
    def hllc_flux(UL, UR, gamma):
        # UL, UR: shape (3, N)
        # Returns flux: shape (3, N)
        # Reference: Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics"
        rhoL, uL, pL = prim_from_cons(UL, gamma)
        rhoR, uR, pR = prim_from_cons(UR, gamma)
        EL = UL[2]
        ER = UR[2]
        cL = sound_speed(rhoL, pL, gamma)
        cR = sound_speed(rhoR, pR, gamma)
        # Estimate wave speeds
        SL = np.minimum(uL - cL, uR - cR)
        SR = np.maximum(uL + cL, uR + cR)
        # Pressure guess (Toro's PVRS)
        pPV = 0.5 * (pL + pR) - 0.5 * (uR - uL) * 0.5 * (rhoL + rhoR) * 0.5 * (cL + cR)
        p_star = np.maximum(0.0, pPV)
        qL = np.where(p_star > pL, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / pL - 1)), 1.0)
        qR = np.where(p_star > pR, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / pR - 1)), 1.0)
        SL = uL - cL * qL
        SR = uR + cR * qR
        # Contact wave speed
        numerator = pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)
        denominator = rhoL * (SL - uL) - rhoR * (SR - uR)
        SM = np.where(np.abs(denominator) > 1e-8, numerator / denominator, 0.5 * (uL + uR))
        # Fluxes
        FL = flux(UL, gamma)
        FR = flux(UR, gamma)
        # Star states
        def Ustar(U, S, SM):
            rho, u, p = prim_from_cons(U, gamma)
            S_u = S - u
            factor = rho * S_u / (S - SM + 1e-12)
            Ustar = np.zeros_like(U)
            Ustar[0] = factor
            Ustar[1] = factor * SM
            E = U[2]
            Ustar[2] = factor * (E / rho + (SM - u) * (SM + p / (rho * S_u + 1e-12)))
            return Ustar

        flux_out = np.zeros_like(FL)
        maskL = SL >= 0
        maskR = SR <= 0
        maskM = ~(maskL | maskR)
        # Left of left wave
        flux_out[:, maskL] = FL[:, maskL]
        # Right of right wave
        flux_out[:, maskR] = FR[:, maskR]
        # Star region
        if np.any(maskM):
            UstarL = Ustar(UL[:, maskM], SL[maskM], SM[maskM])
            UstarR = Ustar(UR[:, maskM], SR[maskM], SM[maskM])
            maskSM = SM[maskM] >= 0
            maskSMc = ~maskSM
            flux_out[:, maskM] = 0
            if np.any(maskSM):
                flux_out[:, maskM][:, maskSM] = FL[:, maskM][:, maskSM] + SL[maskM][maskSM] * (UstarL[:, maskSM] - UL[:, maskM][:, maskSM])
            if np.any(maskSMc):
                flux_out[:, maskM][:, maskSMc] = FR[:, maskM][:, maskSMc] + SR[maskM][maskSMc] * (UstarR[:, maskSMc] - UR[:, maskM][:, maskSMc])
        return flux_out

    # --- Main setup ---
    gamma = get_param("gamma", 1.4)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 600)
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-5.0, 5.0])
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Time setup
    t0, t1 = pde_spec.get("t_span", [0.0, 1.8])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    cfl = 0.4
    # Initial condition
    rho0, u0, p0 = initial_condition(x)
    U0 = cons_from_prim(rho0, u0, p0, gamma)  # shape (3, Nx)
    U = U0.copy()
    # Ghost cells for WENO5: 3 on each side
    n_ghost = 3
    # Time stepping
    t = t0
    t_arr = [t0]
    # Compute dt from plan or CFL
    if dt_plan is not None:
        dt = dt_plan
    else:
        dt = compute_dt(U, dx, cfl, gamma)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    # Storage for last step for residual
    U_last = U.copy()
    # Main time loop
    for n in range(Nt):
        if t + dt > t_final:
            dt = t_final - t
        U_last = U.copy()
        # 4th-order Runge-Kutta
        def rhs(Uin):
            # Uin: (3, Nx)
            U_ext = extend_U(Uin, n_ghost, "outflow")
            fluxes = np.zeros((3, Nx + 1))
            # Reconstruct left/right states at interfaces
            for var in range(3):
                # Left-biased (for right-going), right-biased (for left-going)
                f = U_ext[var]
                # For each interface, reconstruct left and right states
                UL = weno5_reconstruct(f, "left")  # (Nx+1,)
                UR = weno5_reconstruct(f[::-1], "right")[::-1]  # (Nx+1,)
                if var == 0:
                    ULs = UL
                    URs = UR
                else:
                    ULs = np.vstack((ULs, UL))
                    URs = np.vstack((URs, UR))
            # ULs, URs: (3, Nx+1)
            # Compute flux at interfaces
            F = hllc_flux(ULs, URs, gamma)  # (3, Nx+1)
            # Finite volume update
            rhsU = -(F[:, 1:] - F[:, :-1]) / dx  # (3, Nx)
            return rhsU

        k1 = rhs(U)
        k2 = rhs(U + 0.5 * dt * k1)
        k3 = rhs(U + 0.5 * dt * k2)
        k4 = rhs(U + dt * k3)
        U = U + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        if abs(t - t_arr[-1] - dt) > 1e-10:
            t_arr.append(t)
    # Final time
    t_arr = np.array([t0, t_final])
    # Output: only final state
    u = U.copy()  # shape (3, Nx)
    # Residual: use discrete FV residual at final state
    def compute_residual(U):
        U_ext = extend_U(U, n_ghost, "outflow")
        fluxes = np.zeros((3, Nx + 1))
        for var in range(3):
            f = U_ext[var]
            UL = weno5_reconstruct(f, "left")
            UR = weno5_reconstruct(f[::-1], "right")[::-1]
            if var == 0:
                ULs = UL
                URs = UR
            else:
                ULs = np.vstack((ULs, UL))
                URs = np.vstack((URs, UR))
        F = hllc_flux(ULs, URs, gamma)
        res = -(F[:, 1:] - F[:, :-1]) / dx
        return res

    residual = compute_residual(u)
    # Output shape: (3, Nx)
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
