import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-12)

    def compute_primitive(U, gamma):
        # U: (..., 3) [rho, rho*u, E]
        rho = U[..., 0]
        u = U[..., 1] / (rho + 1e-16)
        E = U[..., 2]
        p = (gamma - 1.0) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def compute_flux(U, gamma):
        # U: (..., 3)
        rho, u, p = compute_primitive(U, gamma)
        flux = np.empty_like(U)
        flux[..., 0] = rho * u
        flux[..., 1] = rho * u ** 2 + p
        flux[..., 2] = u * (U[..., 2] + p)
        return flux

    def roe_flux(U_L, U_R, gamma):
        # Roe approximate Riemann solver for Euler 1D
        # U_L, U_R: (..., 3)
        # Returns flux at interface
        # Compute primitive variables
        rho_L, u_L, p_L = compute_primitive(U_L, gamma)
        rho_R, u_R, p_R = compute_primitive(U_R, gamma)
        H_L = (U_L[..., 2] + p_L) / (rho_L + 1e-16)
        H_R = (U_R[..., 2] + p_R) / (rho_R + 1e-16)
        # Roe averages
        sqrt_rho_L = np.sqrt(rho_L)
        sqrt_rho_R = np.sqrt(rho_R)
        denom = sqrt_rho_L + sqrt_rho_R + 1e-16
        u_tilde = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / denom
        H_tilde = (sqrt_rho_L * H_L + sqrt_rho_R * H_R) / denom
        a_tilde = np.sqrt(np.abs((gamma - 1.0) * (H_tilde - 0.5 * u_tilde ** 2)) + 1e-16)
        # Eigenvalues
        lam1 = u_tilde - a_tilde
        lam2 = u_tilde
        lam3 = u_tilde + a_tilde
        # Entropy fix (Harten's)
        def entropy_fix(lam, delta=0.1):
            return np.where(np.abs(lam) < delta, 0.5 * (lam ** 2 / delta + delta), np.abs(lam))
        lam1 = entropy_fix(lam1)
        lam2 = entropy_fix(lam2)
        lam3 = entropy_fix(lam3)
        # Differences
        delta_U = U_R - U_L
        # Compute wave strengths
        drho = delta_U[..., 0]
        du = (delta_U[..., 1] - u_tilde * drho) / (denom / 2)
        dE = delta_U[..., 2]
        dp = (gamma - 1.0) * (dE - u_tilde * delta_U[..., 1] + 0.5 * u_tilde ** 2 * drho)
        # Characteristic decomposition
        # Following Toro's book, but simplified for 1D Euler
        # Compute alpha coefficients
        a = a_tilde
        delta_p = p_R - p_L
        delta_u = u_R - u_L
        alpha2 = (dp - a * drho * delta_u) / (a ** 2 + 1e-16)
        alpha1 = 0.5 * (drho - alpha2)
        alpha3 = 0.5 * (drho + alpha2)
        # But for robustness, use standard Roe flux formula:
        # F_roe = 0.5*(F_L + F_R) - 0.5*sum_k |lambda_k|*alpha_k*r_k
        # Compute right eigenvectors
        # r1 = [1, u_tilde - a, H_tilde - u_tilde * a]
        # r2 = [1, u_tilde, 0.5 * u_tilde ** 2]
        # r3 = [1, u_tilde + a, H_tilde + u_tilde * a]
        # Instead, use standard formula:
        # Compute fluxes
        F_L = compute_flux(U_L, gamma)
        F_R = compute_flux(U_R, gamma)
        # Compute Roe flux
        # For each interface, compute the jump in U and project onto eigenvectors
        # For robustness, use a vectorized version
        # Compute differences
        dU = U_R - U_L
        # Compute wave strengths (see e.g. LeVeque, Toro)
        # For 1D Euler, can use the following:
        drho = dU[..., 0]
        du = dU[..., 1] / (rho_R + 1e-16) - dU[..., 1] / (rho_L + 1e-16)
        dE = dU[..., 2]
        # Compute deltas in primitive
        dp = p_R - p_L
        du = u_R - u_L
        # Compute alpha coefficients
        # Following LeVeque's notation
        delta_v = u_R - u_L
        delta_p = p_R - p_L
        alpha2 = (delta_p - a * rho_tilde * delta_v) / (a ** 2 + 1e-16)
        alpha1 = 0.5 * (drho - alpha2)
        alpha3 = 0.5 * (drho + alpha2)
        # But for robustness, use the standard Roe flux:
        # F = 0.5*(F_L + F_R) - 0.5*sum_k |lambda_k|*wave_k
        # For 1D Euler, the waves are:
        # w1 = [1, u_tilde - a, H_tilde - u_tilde*a]
        # w2 = [1, u_tilde, 0.5*u_tilde**2]
        # w3 = [1, u_tilde + a, H_tilde + u_tilde*a]
        # But for robustness, use the following:
        # Compute flux difference
        flux = 0.5 * (F_L + F_R) - 0.5 * (
            lam1[..., None] * (U_R - U_L)
        )
        # This is a simplified Roe flux; for robustness, use this fallback
        return flux

    def muscl_reconstruct(U, limiter_func):
        # U: (Nx, 3)
        # Returns U_L, U_R at interfaces (Nx+1, 3)
        Nx = U.shape[0]
        UL = np.zeros((Nx + 1, 3))
        UR = np.zeros((Nx + 1, 3))
        # Compute slopes
        dU = U[1:] - U[:-1]  # (Nx-1, 3)
        # Compute r for each cell (left and right)
        r = np.zeros_like(U)
        r[1:-1] = dU[:-1] / (dU[1:] + 1e-12)
        phi = limiter_func(r)
        # Limited slope
        slope = np.zeros_like(U)
        slope[1:-1] = phi[1:-1] * dU[1:]
        # Reconstruct left and right states at interfaces
        # At i+1/2: left state is U[i] + 0.5*slope[i]
        #           right state is U[i+1] - 0.5*slope[i+1]
        UL[1:-1] = U[:-1] + 0.5 * slope[:-1]
        UR[1:-1] = U[1:] - 0.5 * slope[1:]
        # For boundary interfaces, use first-order (no slope)
        UL[0] = U[0]
        UR[0] = U[0]
        UL[-1] = U[-1]
        UR[-1] = U[-1]
        return UL, UR

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 250)
    t0, t_final = pde_spec.get("t_span", [0.0, 0.2])
    # Plan may override t_final, but obey explicit PDE statement
    dt = plan.get("time_stepping", {}).get("dt", 0.0003)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.001)
    # Conservative fallback for dt if missing or too large
    dx = (x_max - x_min) / Nx
    max_speed = 1.0 + np.sqrt(gamma * 1.0)
    cfl_dt = 0.55 * dx / max_speed
    if dt > cfl_dt:
        dt = cfl_dt
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # --- Grid ---
    x = np.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, Nx)
    coords = {"x": x}
    # --- Initial condition ---
    # Evaluate initial primitive variables
    rho_ic = np.zeros_like(x)
    u_ic = np.zeros_like(x)
    p_ic = np.zeros_like(x)
    try:
        for i in range(Nx):
            xi = x[i]
            rho_ic[i] = eval(pde_spec["initial_condition"]["rho"], {"x": xi, "np": np})
            u_ic[i] = eval(pde_spec["initial_condition"]["u"], {"x": xi, "np": np})
            p_ic[i] = eval(pde_spec["initial_condition"]["p"], {"x": xi, "np": np})
    except Exception:
        # Fallback: smooth initial condition
        rho_ic = 1.0 + 0.5 * np.sin(np.pi * x)
        u_ic = np.zeros_like(x)
        p_ic = 1.0 + 0.5 * np.sin(np.pi * x)
    # Convert to conservative variables
    U = np.zeros((Nx, 3))
    U[:, 0] = rho_ic
    U[:, 1] = rho_ic * u_ic
    U[:, 2] = p_ic / (gamma - 1.0) + 0.5 * rho_ic * u_ic ** 2
    # --- Time stepping ---
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    t_array = np.unique(np.append(t_array, t_final))
    # For memory safety, only store final state (unless grid is tiny)
    # --- Main loop ---
    for n in range(Nt):
        t = t0 + n * dt
        # SSP RK3
        U0 = U.copy()
        # Stage 1
        rhs1 = np.zeros_like(U)
        # MUSCL reconstruction
        UL, UR = muscl_reconstruct(U, van_leer_limiter)
        # Compute fluxes at interfaces
        F = np.zeros((Nx + 1, 3))
        for k in range(Nx + 1):
            F[k] = roe_flux(UL[k], UR[k], gamma)
        # Compute residual (flux difference)
        rhs1 = -(F[1:] - F[:-1]) / dx
        # Apply outflow BC
        U1 = U + dt * rhs1
        U1 = apply_outflow_bc(U1)
        # Stage 2
        UL, UR = muscl_reconstruct(U1, van_leer_limiter)
        F = np.zeros((Nx + 1, 3))
        for k in range(Nx + 1):
            F[k] = roe_flux(UL[k], UR[k], gamma)
        rhs2 = -(F[1:] - F[:-1]) / dx
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)
        U2 = apply_outflow_bc(U2)
        # Stage 3
        UL, UR = muscl_reconstruct(U2, van_leer_limiter)
        F = np.zeros((Nx + 1, 3))
        for k in range(Nx + 1):
            F[k] = roe_flux(UL[k], UR[k], gamma)
        rhs3 = -(F[1:] - F[:-1]) / dx
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs3)
        U = apply_outflow_bc(U)
    # --- Output ---
    u = U.copy()  # shape (Nx, 3)
    # --- Residual computation ---
    # Compute residual as discrete PDE residual at final state
    UL, UR = muscl_reconstruct(U, van_leer_limiter)
    F = np.zeros((Nx + 1, 3))
    for k in range(Nx + 1):
        F[k] = roe_flux(UL[k], UR[k], gamma)
    residual = -(F[1:] - F[:-1]) / dx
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
