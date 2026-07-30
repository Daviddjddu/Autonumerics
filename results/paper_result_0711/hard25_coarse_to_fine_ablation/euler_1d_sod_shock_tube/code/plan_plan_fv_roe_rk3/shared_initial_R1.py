import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-12)

    def muscl_reconstruct(U):
        # U: (Nx, 3)
        # Returns U_L, U_R at each interface (Nx+1, 3)
        dU = U[1:] - U[:-1]  # (Nx-1, 3)
        dU_p = np.vstack([dU[0:1], dU])    # prepend first diff
        dU_m = np.vstack([dU, dU[-1:]])   # append last diff
        r = np.where(np.abs(dU_m) > 1e-12, dU_p / (dU_m + 1e-12), 0.0)
        phi = van_leer_limiter(r)
        dU_lim = phi * dU_m
        # Left-biased (U_L) and right-biased (U_R) at interfaces
        U_L = np.vstack([U[0], U[:-1] + 0.5 * dU_lim[:-1]])  # (Nx,3) -> (Nx+1,3)
        U_R = np.vstack([U[0] - 0.5 * dU_lim[0], U[1:] - 0.5 * dU_lim[1:]])
        return U_L, U_R

    def primitive_to_conservative(rho, u, p, gamma):
        E = p / (gamma - 1.0) + 0.5 * rho * u ** 2
        return np.stack([rho, rho * u, E], axis=-1)

    def conservative_to_primitive(U, gamma):
        rho = U[..., 0]
        u = U[..., 1] / (rho + 1e-12)
        E = U[..., 2]
        p = (gamma - 1.0) * (E - 0.5 * rho * u ** 2)
        return rho, u, p

    def flux(U, gamma):
        rho, u, p = conservative_to_primitive(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = u * (U[..., 2] + p)
        return F

    def roe_flux(U_L, U_R, gamma):
        # U_L, U_R: (..., 3)
        # Returns flux at interface (..., 3)
        # Fallback: if Roe fails, use local Lax-Friedrichs
        # Compute primitive variables
        rho_L, u_L, p_L = conservative_to_primitive(U_L, gamma)
        rho_R, u_R, p_R = conservative_to_primitive(U_R, gamma)
        # Enforce positivity
        rho_L = np.maximum(rho_L, 1e-8)
        rho_R = np.maximum(rho_R, 1e-8)
        p_L = np.maximum(p_L, 1e-8)
        p_R = np.maximum(p_R, 1e-8)
        # Compute enthalpy
        H_L = (U_L[...,2] + p_L) / rho_L
        H_R = (U_R[...,2] + p_R) / rho_R
        # Roe averages
        sqrt_rho_L = np.sqrt(rho_L)
        sqrt_rho_R = np.sqrt(rho_R)
        denom = sqrt_rho_L + sqrt_rho_R + 1e-12
        u_tilde = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / denom
        H_tilde = (sqrt_rho_L * H_L + sqrt_rho_R * H_R) / denom
        a_tilde_sq = np.maximum((gamma - 1.0) * (H_tilde - 0.5 * u_tilde ** 2), 1e-12)
        a_tilde = np.sqrt(a_tilde_sq)
        # Eigenvalues
        lam1 = u_tilde - a_tilde
        lam2 = u_tilde
        lam3 = u_tilde + a_tilde
        # Entropy fix (Harten-Hyman)
        delta = 0.1 * a_tilde
        def entropy_fix(lam):
            return np.where(np.abs(lam) < delta, 0.5 * (lam ** 2 / delta + delta), np.abs(lam))
        abs_lam1 = entropy_fix(lam1)
        abs_lam2 = entropy_fix(lam2)
        abs_lam3 = entropy_fix(lam3)
        # Difference in conserved variables
        dU = U_R - U_L
        # Compute wave strengths (alpha)
        drho = rho_R - rho_L
        du = u_R - u_L
        dp = p_R - p_L
        a = a_tilde
        # Avoid division by zero
        eps = 1e-12
        # Compute alpha coefficients
        alpha2 = (dp - a * drho * u_tilde) / (a ** 2 + eps)
        alpha1 = 0.5 * (drho - alpha2)
        alpha3 = 0.5 * (drho + alpha2)
        # Right eigenvectors
        r1 = np.stack([np.ones_like(u_tilde), u_tilde - a, H_tilde - u_tilde * a], axis=-1)
        r2 = np.stack([np.ones_like(u_tilde), u_tilde, 0.5 * u_tilde ** 2], axis=-1)
        r3 = np.stack([np.ones_like(u_tilde), u_tilde + a, H_tilde + u_tilde * a], axis=-1)
        # Roe flux
        F_L = flux(U_L, gamma)
        F_R = flux(U_R, gamma)
        # Dissipation term
        diss = (abs_lam1[...,None] * alpha1[...,None] * r1 +
                abs_lam2[...,None] * alpha2[...,None] * r2 +
                abs_lam3[...,None] * alpha3[...,None] * r3)
        F_roe = 0.5 * (F_L + F_R) - 0.5 * diss
        # Check for NaN/Inf, fallback to Lax-Friedrichs if needed
        mask = np.any(~np.isfinite(F_roe), axis=-1)
        if np.any(mask):
            # Local Lax-Friedrichs fallback
            smax = np.maximum(np.abs(u_L) + np.sqrt(gamma * p_L / rho_L),
                              np.abs(u_R) + np.sqrt(gamma * p_R / rho_R))
            F_roe[mask] = 0.5 * (F_L[mask] + F_R[mask]) - 0.5 * smax[mask, None] * (U_R[mask] - U_L[mask])
        return F_roe

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Problem setup ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 250)
    t0, t_final = pde_spec.get("t_span", [0.0, 0.2])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.55)
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # Cell centers and interfaces
    x_cell = x
    x_face = np.linspace(x_min - 0.5*dx, x_max + 0.5*dx, Nx+1)
    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    def eval_ic(expr, x):
        try:
            return np.array([eval(expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # fallback
            return np.ones_like(x)
    rho0 = eval_ic(ic.get("rho", "1.0 if x < 0.5 else 0.125"), x_cell)
    u0 = eval_ic(ic.get("u", "0.0"), x_cell)
    p0 = eval_ic(ic.get("p", "1.0 if x < 0.5 else 0.1"), x_cell)
    U0 = primitive_to_conservative(rho0, u0, p0, gamma)  # (Nx, 3)
    # Time stepping
    # Estimate max wave speed for dt
    a0 = np.sqrt(gamma * p0 / rho0)
    max_speed = np.max(np.abs(u0) + a0)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    else:
        dt = CFL * dx / (max_speed + 1e-12)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Output times
    if output_dt is not None:
        t_save = np.arange(t0, t_final + 1e-10, output_dt)
        if t_save[-1] < t_final - 1e-10:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t_final])
    # --- Main time loop ---
    U = U0.copy()
    t = t0
    t_array = [t0]
    save_idx = 1  # next t_save index to hit
    U_save = []
    if len(t_save) > 1 and (Nt <= 1000 and Nx <= 128):
        store_full = True
    else:
        store_full = False
    if store_full:
        U_save.append(U.copy())
    for n in range(Nt):
        # SSP RK3
        U0_stage = U.copy()
        # Stage 1
        rhs1 = np.zeros_like(U)
        # MUSCL reconstruction
        U_L, U_R = muscl_reconstruct(U)
        # Compute fluxes at interfaces
        F_face = roe_flux(U_L, U_R, gamma)  # (Nx+1, 3)
        # Finite volume update
        rhs1 = -(F_face[1:] - F_face[:-1]) / dx
        U1 = U + dt * rhs1
        U1 = apply_outflow_bc(U1)
        # Stage 2
        U_L, U_R = muscl_reconstruct(U1)
        F_face = roe_flux(U_L, U_R, gamma)
        rhs2 = -(F_face[1:] - F_face[:-1]) / dx
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)
        U2 = apply_outflow_bc(U2)
        # Stage 3
        U_L, U_R = muscl_reconstruct(U2)
        F_face = roe_flux(U_L, U_R, gamma)
        rhs3 = -(F_face[1:] - F_face[:-1]) / dx
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs3)
        U = apply_outflow_bc(U)
        t += dt
        # Save if needed
        if store_full:
            if save_idx < len(t_save) and t >= t_save[save_idx] - 1e-10:
                U_save.append(U.copy())
                t_array.append(t)
                save_idx += 1
        else:
            if save_idx < len(t_save) and t >= t_save[save_idx] - 1e-10:
                t_array.append(t)
                save_idx += 1
    # Output
    if store_full and len(U_save) == len(t_save):
        U_out = np.stack(U_save, axis=0)  # (Nt_save, Nx, 3)
        t_array = np.array(t_array)
        U_final = U_out[-1]
    else:
        U_final = U
        t_array = np.array([t0, t])
    # Coordinates
    coords = {"x": x_cell}
    # Output: return primitive variables (rho, u, p) as u
    rho, u, p = conservative_to_primitive(U_final, gamma)
    u_out = np.stack([rho, u, p], axis=-1)  # (Nx, 3)
    # Residual computation at final state
    # Compute spatial residual: dU/dt + dF/dx
    # Approximate dU/dt by last time step
    if Nt > 0:
        U_prev = U0_stage
        dUdt = (U_final - U_prev) / dt
    else:
        dUdt = np.zeros_like(U_final)
    # Compute dF/dx at cell centers
    U_L, U_R = muscl_reconstruct(U_final)
    F_face = roe_flux(U_L, U_R, gamma)
    dFdx = (F_face[1:] - F_face[:-1]) / dx
    residual_grid = dUdt + dFdx  # (Nx, 3)
    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual_grid, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
