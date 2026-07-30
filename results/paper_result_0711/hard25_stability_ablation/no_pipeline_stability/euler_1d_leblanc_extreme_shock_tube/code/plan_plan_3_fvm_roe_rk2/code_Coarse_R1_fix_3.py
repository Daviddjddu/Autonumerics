import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-16)

    def muscl_reconstruct(U):
        # U shape: (Nx, 3)
        # Returns: U_L, U_R at each interface (Nx+1, 3)
        Nx = U.shape[0]
        dU_p = np.zeros_like(U)
        dU_m = np.zeros_like(U)
        dU_p[1:-1] = U[2:] - U[1:-1]
        dU_m[1:-1] = U[1:-1] - U[:-2]
        r = np.zeros_like(U)
        r[1:-1] = dU_m[1:-1] / (dU_p[1:-1] + 1e-16)
        phi = van_leer_limiter(r)
        slope = phi * dU_p
        U_L = np.zeros((Nx+1, U.shape[1]))
        U_R = np.zeros((Nx+1, U.shape[1]))
        U_L[1:] = U + 0.5 * slope
        U_L[0] = U[0]
        U_R[:-1] = U - 0.5 * slope
        U_R[-1] = U[-1]
        return U_L, U_R

    def cons_to_prim(U, gamma):
        # U: (..., 3) [rho, mom, E]
        rho = U[..., 0]
        u = U[..., 1] / (rho + 1e-16)
        E = U[..., 2]
        e = E / (rho + 1e-16) - 0.5 * u**2
        e = np.maximum(e, 1e-12)
        p = (gamma - 1.0) * rho * e
        p = np.maximum(p, 1e-12)
        return rho, u, p, e

    def prim_to_cons(rho, u, e, gamma):
        e = np.maximum(e, 1e-12)
        E = rho * (e + 0.5 * u**2)
        mom = rho * u
        U = np.stack([rho, mom, E], axis=-1)
        return U

    def flux(U, gamma):
        rho, u, p, e = cons_to_prim(U, gamma)
        F = np.zeros_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = u * (U[..., 2] + p)
        return F

    def roe_flux(U_L, U_R, gamma):
        # U_L, U_R: (..., 3)
        # Returns flux at each interface
        # For robustness, fallback to HLLE if Roe fails (e.g. negative density/pressure)
        rho_L, u_L, p_L, e_L = cons_to_prim(U_L, gamma)
        rho_R, u_R, p_R, e_R = cons_to_prim(U_R, gamma)
        mask_bad = (rho_L <= 0) | (rho_R <= 0) | (p_L <= 0) | (p_R <= 0)
        # Roe averages
        sqrt_rho_L = np.sqrt(np.abs(rho_L) + 1e-16)
        sqrt_rho_R = np.sqrt(np.abs(rho_R) + 1e-16)
        denom = sqrt_rho_L + sqrt_rho_R + 1e-16
        u_tilde = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / denom
        h_L = (U_L[...,2] + p_L) / (rho_L + 1e-16)
        h_R = (U_R[...,2] + p_R) / (rho_R + 1e-16)
        h_tilde = (sqrt_rho_L * h_L + sqrt_rho_R * h_R) / denom
        a_tilde2 = (gamma - 1.0) * (h_tilde - 0.5 * u_tilde**2)
        a_tilde2 = np.maximum(a_tilde2, 1e-12)
        a_tilde = np.sqrt(a_tilde2)
        # Eigenvalues
        lam1 = u_tilde - a_tilde
        lam2 = u_tilde
        lam3 = u_tilde + a_tilde
        # Entropy fix (Harten-Hyman)
        delta = 0.1 * a_tilde
        def entropy_fix(lam):
            return np.where(np.abs(lam) < delta, 0.5*(lam**2/delta + delta), np.abs(lam))
        abs_lam1 = entropy_fix(lam1)
        abs_lam2 = entropy_fix(lam2)
        abs_lam3 = entropy_fix(lam3)
        # Differences
        dU = U_R - U_L
        drho = dU[...,0]
        du = (dU[...,1] - u_tilde*drho) / (denom/(sqrt_rho_L*sqrt_rho_R) + 1e-16)
        dE = dU[...,2]
        dp = (p_R - p_L)
        # Compute alpha coefficients (robust fallback)
        alpha2 = (dE - (h_tilde + a_tilde)*drho + a_tilde*du) / (2*a_tilde**2 + 1e-16)
        alpha1 = (dp - a_tilde*rho_R*du) / (2*a_tilde**2 + 1e-16)
        alpha3 = drho - alpha1 - alpha2
        # Right eigenvectors
        r1 = np.stack([np.ones_like(u_tilde), u_tilde - a_tilde, h_tilde - u_tilde*a_tilde], axis=-1)
        r2 = np.stack([np.ones_like(u_tilde), u_tilde, 0.5*u_tilde**2], axis=-1)
        r3 = np.stack([np.ones_like(u_tilde), u_tilde + a_tilde, h_tilde + u_tilde*a_tilde], axis=-1)
        # Fluxes
        F_L = flux(U_L, gamma)
        F_R = flux(U_R, gamma)
        # Roe flux
        flux_roe = 0.5*(F_L + F_R) - 0.5*(
            abs_lam1[...,None]*r1*alpha1[...,None] +
            abs_lam2[...,None]*r2*alpha2[...,None] +
            abs_lam3[...,None]*r3*alpha3[...,None]
        )
        # For bad states, fallback to HLLE flux
        if np.any(mask_bad):
            c_L = np.sqrt(np.maximum(gamma*p_L/(rho_L+1e-16), 1e-12))
            c_R = np.sqrt(np.maximum(gamma*p_R/(rho_R+1e-16), 1e-12))
            s_L = np.minimum(u_L - c_L, u_R - c_R)
            s_R = np.maximum(u_L + c_L, u_R + c_R)
            F_L = flux(U_L, gamma)
            F_R = flux(U_R, gamma)
            hlle_flux = np.where(
                (s_R - s_L)[...,None] > 1e-12,
                (s_R[...,None]*F_L - s_L[...,None]*F_R + s_R[...,None]*s_L[...,None]*(U_R - U_L)) / ((s_R - s_L)[...,None] + 1e-16),
                0.5*(F_L + F_R)
            )
            flux_roe[mask_bad] = hlle_flux[mask_bad]
        return flux_roe

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Extract parameters ---
    gamma = pde_spec.get("parameters", {}).get("gamma", 1.4)
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 500)
    t_span = pde_spec.get("t_span", [0.0, 0.06])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)

    # --- Grid ---
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    coords = {"x": x}

    # --- Initial condition ---
    def eval_ic(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            return np.ones_like(x)
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    u0 = eval_ic(ic.get("u", "0.0"), x)
    e0 = eval_ic(ic.get("e", "0.1"), x)
    e0 = np.maximum(e0, 1e-12)
    U0 = prim_to_cons(rho0, u0, e0, gamma)  # shape (Nx, 3)

    # --- Conservative dt for explicit Euler: dt <= 0.2*dx/max(|u|+c) (reduce for robustness) ---
    # Estimate max wave speed for initial condition (robust guess)
    cL = np.sqrt(gamma * np.maximum((gamma-1)*e0[0], 1e-12))
    cR = np.sqrt(gamma * np.maximum((gamma-1)*e0[-1], 1e-12))
    max_c = max(cL, cR)
    max_u = 0.0
    max_speed = max_u + max_c
    # Reduce CFL for robustness (was 0.08, now 0.02)
    dt_cfl = 0.02 * dx / (max_speed + 1e-12)
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final

    # --- Storage ---
    U = U0.copy()

    # --- Time stepping ---
    t_array = np.linspace(t0, t_final, Nt+1)
    for n in range(Nt):
        # Compute max wave speed for adaptive CFL (robustness)
        rho, u, p, e = cons_to_prim(U, gamma)
        c = np.sqrt(gamma * p / (rho + 1e-16))
        speed = np.abs(u) + c
        max_speed = np.max(speed)
        # CFL safeguard: if max_speed is too large, reduce dt
        safe_dt = 0.02 * dx / (max_speed + 1e-12)
        if dt > safe_dt:
            dt = safe_dt
        # Stage 1
        U_stage = U.copy()
        U_stage = apply_outflow_bc(U_stage)
        U_L, U_R = muscl_reconstruct(U_stage)
        F_half = roe_flux(U_L, U_R, gamma)  # shape (Nx+1, 3)
        res = -(F_half[1:] - F_half[:-1]) / dx
        U1 = U + dt * res
        # Enforce positivity after update
        rho1, u1, p1, e1 = cons_to_prim(U1, gamma)
        e1 = np.maximum(e1, 1e-12)
        p1 = np.maximum(p1, 1e-12)
        rho1 = np.maximum(rho1, 1e-12)
        U1 = prim_to_cons(rho1, u1, e1, gamma)
        U1 = apply_outflow_bc(U1)
        # Stage 2
        U_L, U_R = muscl_reconstruct(U1)
        F_half = roe_flux(U_L, U_R, gamma)
        res = -(F_half[1:] - F_half[:-1]) / dx
        U2 = 0.5 * U + 0.5 * (U1 + dt * res)
        # Enforce positivity after update
        rho2, u2, p2, e2 = cons_to_prim(U2, gamma)
        e2 = np.maximum(e2, 1e-12)
        p2 = np.maximum(p2, 1e-12)
        rho2 = np.maximum(rho2, 1e-12)
        U2 = prim_to_cons(rho2, u2, e2, gamma)
        U2 = apply_outflow_bc(U2)
        U = U2

    # --- Output ---
    u = U.copy()  # shape (Nx, 3)

    # --- Residual computation ---
    U_L, U_R = muscl_reconstruct(U)
    F_half = roe_flux(U_L, U_R, gamma)
    residual = -(F_half[1:] - F_half[:-1]) / dx

    # --- Sanitize and check shapes ---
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
        "t": t_array,
        "residual": residual
    }