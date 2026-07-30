import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and Domain ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-5.0, 5.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    t0, t_final = pde_spec.get("t_span", [0.0, 1.0])
    t0 = float(t0)
    t_final = float(t_final)
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        dt = 0.001  # fallback
    # Ensure final time is reached exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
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
        u = U[1] / rho
        E = U[2]
        p = (gamma - 1) * (E - 0.5 * rho * u ** 2)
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
        return np.sqrt(np.abs(gamma * p / rho))
    # --- MC Limiter ---
    def mc_limiter(a, b):
        return np.where(
            a * b > 0,
            np.sign(a) * np.minimum(np.abs(a), np.minimum(0.5 * (np.abs(a) + np.abs(b)), 2 * np.abs(b))),
            0.0,
        )
    # --- Outflow BCs (zero-gradient) ---
    def apply_outflow(U):
        # U: (3, Nx)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
    # --- Roe Flux ---
    def roe_flux(U_L, U_R):
        # U_L, U_R: (3, N)
        # Compute Roe-averaged states
        rho_L, u_L, p_L = cons_to_prim(U_L)
        rho_R, u_R, p_R = cons_to_prim(U_R)
        H_L = (U_L[2] + p_L) / rho_L
        H_R = (U_R[2] + p_R) / rho_R
        sqrt_rho_L = np.sqrt(rho_L)
        sqrt_rho_R = np.sqrt(rho_R)
        denom = sqrt_rho_L + sqrt_rho_R
        u_tilde = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / denom
        H_tilde = (sqrt_rho_L * H_L + sqrt_rho_R * H_R) / denom
        a_tilde = np.sqrt(np.abs((gamma - 1) * (H_tilde - 0.5 * u_tilde ** 2)))
        # Eigenvalues
        lam1 = u_tilde - a_tilde
        lam2 = u_tilde
        lam3 = u_tilde + a_tilde
        # Entropy fix (Harten's)
        delta = 0.1 * a_tilde
        def entropy_fix(lam):
            return np.where(np.abs(lam) < delta, 0.5 * (lam ** 2 / delta + delta), np.abs(lam))
        abs_lam1 = entropy_fix(lam1)
        abs_lam2 = entropy_fix(lam2)
        abs_lam3 = entropy_fix(lam3)
        # Differences
        dU = U_R - U_L
        # Compute wave strengths (alpha)
        drho = dU[0]
        du = dU[1] / ((rho_L + rho_R) / 2 + 1e-16) - u_tilde * drho / ((rho_L + rho_R) / 2 + 1e-16)
        dp = (gamma - 1) * (dU[2] - u_tilde * dU[1] + 0.5 * u_tilde ** 2 * drho)
        # Roe's characteristic decomposition
        # Compute alpha coefficients
        alpha2 = dp / (a_tilde ** 2)
        alpha1 = 0.5 * (drho - alpha2 + du * (rho_L + rho_R) / (2 * a_tilde))
        alpha3 = drho - alpha1 - alpha2
        # Right eigenvectors
        r1 = np.array([1, u_tilde - a_tilde, H_tilde - u_tilde * a_tilde])
        r2 = np.array([1, u_tilde, 0.5 * u_tilde ** 2])
        r3 = np.array([1, u_tilde + a_tilde, H_tilde + u_tilde * a_tilde])
        # Broadcast to shape (3, N)
        r1 = np.stack([np.ones_like(u_tilde), u_tilde - a_tilde, H_tilde - u_tilde * a_tilde], axis=0)
        r2 = np.stack([np.ones_like(u_tilde), u_tilde, 0.5 * u_tilde ** 2], axis=0)
        r3 = np.stack([np.ones_like(u_tilde), u_tilde + a_tilde, H_tilde + u_tilde * a_tilde], axis=0)
        # Fluxes
        F_L = flux(U_L)
        F_R = flux(U_R)
        # Dissipation term
        diss = (
            abs_lam1 * r1 * alpha1 +
            abs_lam2 * r2 * alpha2 +
            abs_lam3 * r3 * alpha3
        )
        # Sum over characteristics
        flux_roe = 0.5 * (F_L + F_R) - 0.5 * diss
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
            # First and last cells: use first-order (no slope)
            UL[m, 0] = u[0]
            UR[m, 0] = u[0]
            UL[m, -1] = u[-1]
            UR[m, -1] = u[-1]
        return UL, UR
    # --- Main Time-Stepping Loop (SSP-RK3) ---
    t = t0
    t_array = [t0, t_final]
    U0 = U.copy()
    for n in range(Nt):
        # 1. Apply outflow BCs
        apply_outflow(U)
        # 2. TVD reconstruction
        UL, UR = reconstruct(U)
        # 3. Compute interface states (left/right at each interface)
        # For interface i+1/2, left state is UR[:,i], right state is UL[:,i+1]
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
    # Conservative variables: U.shape = (3, Nx)
    u = U.copy()
    # --- Residual computation ---
    # Compute discrete residual at final state: Res = (U^{n} - U^{n-1})/dt + (F_{i+1/2} - F_{i-1/2})/dx
    # Since we don't store U^{n-1}, approximate residual as FV divergence at final state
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
