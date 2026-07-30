import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def cons_to_prim(U, gamma):
        # U: (..., 4) [rho, rho*u, rho*v, E]
        rho = U[..., 0]
        u = U[..., 1] / rho
        v = U[..., 2] / rho
        E = U[..., 3]
        p = (gamma - 1.0) * (E - 0.5 * rho * (u ** 2 + v ** 2))
        return rho, u, v, p

    def prim_to_cons(rho, u, v, p, gamma):
        E = p / (gamma - 1.0) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.stack([rho, rho * u, rho * v, E], axis=-1)
        return U

    def flux_x(U, gamma):
        # F(U): (..., 4)
        rho, u, v, p = cons_to_prim(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = (U[..., 3] + p) * u
        return F

    def flux_y(U, gamma):
        # G(U): (..., 4)
        rho, u, v, p = cons_to_prim(U, gamma)
        G = np.empty_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v ** 2 + p
        G[..., 3] = (U[..., 3] + p) * v
        return G

    def sound_speed(rho, p, gamma):
        return np.sqrt(np.abs(gamma * p / rho))

    def minmod(a, b):
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def muscl_reconstruct(U, axis, limiter="mc"):
        # MUSCL reconstruction with MC limiter (default)
        # U: (Nx, Ny, 4)
        # axis: 0 for x, 1 for y
        # Returns: U_L, U_R at each interface (shape: (Nx+1, Ny, 4) or (Nx, Ny+1, 4))
        if axis == 0:
            # x-direction
            dU = U[1:] - U[:-1]
            dU_p = np.zeros_like(U)
            dU_p[1:-1] = U[2:] - U[1:-1]
            dU_m = np.zeros_like(U)
            dU_m[1:-1] = U[1:-1] - U[:-2]
            # MC limiter
            slope = minmod(0.5 * (dU_p + dU_m), 2.0 * dU_m)
            slope = minmod(slope, 2.0 * dU_p)
            slope = np.where(np.isnan(slope), 0.0, slope)
            # Left state at interface i+1/2 is U[i] + 0.5*slope[i]
            # Right state at interface i+1/2 is U[i+1] - 0.5*slope[i+1]
            U_L = np.empty((U.shape[0] + 1, U.shape[1], U.shape[2]))
            U_R = np.empty_like(U_L)
            U_L[1:-1] = U[:-1] + 0.5 * slope[:-1]
            U_R[1:-1] = U[1:] - 0.5 * slope[1:]
            # For boundaries, use first-order (no slope)
            U_L[0] = U[0]
            U_R[0] = U[0]
            U_L[-1] = U[-1]
            U_R[-1] = U[-1]
            return U_L, U_R
        elif axis == 1:
            # y-direction
            dU = U[:, 1:] - U[:, :-1]
            dU_p = np.zeros_like(U)
            dU_p[:, 1:-1] = U[:, 2:] - U[:, 1:-1]
            dU_m = np.zeros_like(U)
            dU_m[:, 1:-1] = U[:, 1:-1] - U[:, :-2]
            slope = minmod(0.5 * (dU_p + dU_m), 2.0 * dU_m)
            slope = minmod(slope, 2.0 * dU_p)
            slope = np.where(np.isnan(slope), 0.0, slope)
            U_L = np.empty((U.shape[0], U.shape[1] + 1, U.shape[2]))
            U_R = np.empty_like(U_L)
            U_L[:, 1:-1] = U[:, :-1] + 0.5 * slope[:, :-1]
            U_R[:, 1:-1] = U[:, 1:] - 0.5 * slope[:, 1:]
            U_L[:, 0] = U[:, 0]
            U_R[:, 0] = U[:, 0]
            U_L[:, -1] = U[:, -1]
            U_R[:, -1] = U[:, -1]
            return U_L, U_R
        else:
            raise ValueError("axis must be 0 (x) or 1 (y)")

    def hllc_flux(U_L, U_R, axis, gamma):
        # U_L, U_R: (N+1, Ny, 4) or (Nx, N+1, 4)
        # axis: 0 for x, 1 for y
        # Returns: flux at each interface (same shape as U_L/U_R)
        # Follows Toro's book, but simplified for 2D Euler
        # For axis=0, use x-flux; for axis=1, use y-flux
        shape = U_L.shape
        flux = np.zeros_like(U_L)
        # Primitive variables
        rho_L, u_L, v_L, p_L = cons_to_prim(U_L, gamma)
        rho_R, u_R, v_R, p_R = cons_to_prim(U_R, gamma)
        # Normal velocity
        if axis == 0:
            un_L = u_L
            un_R = u_R
            vt_L = v_L
            vt_R = v_R
            F_L = flux_x(U_L, gamma)
            F_R = flux_x(U_R, gamma)
        else:
            un_L = v_L
            un_R = v_R
            vt_L = u_L
            vt_R = u_R
            F_L = flux_y(U_L, gamma)
            F_R = flux_y(U_R, gamma)
        # Total enthalpy
        E_L = U_L[..., 3]
        E_R = U_R[..., 3]
        H_L = (E_L + p_L) / rho_L
        H_R = (E_R + p_R) / rho_R
        # Sound speeds
        c_L = sound_speed(rho_L, p_L, gamma)
        c_R = sound_speed(rho_R, p_R, gamma)
        # Estimate wave speeds (Toro's book, eqn 10.70)
        S_L = np.minimum(un_L - c_L, un_R - c_R)
        S_R = np.maximum(un_L + c_L, un_R + c_R)
        # Contact wave speed
        num = p_R - p_L + rho_L * un_L * (S_L - un_L) - rho_R * un_R * (S_R - un_R)
        den = rho_L * (S_L - un_L) - rho_R * (S_R - un_R)
        S_M = np.where(den != 0, (p_R - p_L + rho_L * un_L * (S_L - un_L) - rho_R * un_R * (S_R - un_R)) / den, 0.5 * (S_L + S_R))
        # Star states
        def U_star(U, S, S_star, un, vt, p, rho):
            factor = rho * (S - un) / (S - S_star + 1e-14)
            U_s = np.empty_like(U)
            U_s[..., 0] = factor
            if axis == 0:
                U_s[..., 1] = factor * S_star
                U_s[..., 2] = factor * vt
            else:
                U_s[..., 1] = factor * vt
                U_s[..., 2] = factor * S_star
            E = U[..., 3]
            U_s[..., 3] = factor * (E / rho + (S_star - un) * (S_star + p / (rho * (S - un) + 1e-14)))
            return U_s

        # HLLC flux
        for i in range(4):
            # Left of S_L
            mask_L = S_L >= 0
            flux[..., i] = np.where(mask_L, F_L[..., i], flux[..., i])
            # Right of S_R
            mask_R = S_R <= 0
            flux[..., i] = np.where(mask_R, F_R[..., i], flux[..., i])
            # Between S_L and S_M (star left)
            mask_star_L = (S_L < 0) & (S_M >= 0)
            U_sL = U_star(U_L, S_L, S_M, un_L, vt_L, p_L, rho_L)
            flux_sL = F_L[..., i] + S_L * (U_sL[..., i] - U_L[..., i])
            flux[..., i] = np.where(mask_star_L, flux_sL, flux[..., i])
            # Between S_M and S_R (star right)
            mask_star_R = (S_M < 0) & (S_R > 0)
            U_sR = U_star(U_R, S_R, S_M, un_R, vt_R, p_R, rho_R)
            flux_sR = F_R[..., i] + S_R * (U_sR[..., i] - U_R[..., i])
            flux[..., i] = np.where(mask_star_R, flux_sR, flux[..., i])
        return flux

    def apply_boundary_conditions(U, gamma, x, y, t):
        # U: (Nx, Ny, 4)
        # Left: inflow (post-shock state)
        # Right: outflow (zero-gradient)
        # Bottom: reflective wall for x > 1/6, post-shock inflow for x <= 1/6
        # Top: time-dependent continuation of incident shock (approximate as pre-shock state)
        Nx, Ny = U.shape[0], U.shape[1]
        # Left boundary (x=0): inflow (post-shock)
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi / 6)
        v_in = -8.25 * np.sin(np.pi / 6)
        p_in = 116.5
        U_in = prim_to_cons(rho_in, u_in, v_in, p_in, gamma)
        U[0, :, :] = U_in
        # Right boundary (x=Lx): outflow (zero-gradient)
        U[-1, :, :] = U[-2, :, :]
        # Bottom boundary (y=0): reflective wall for x > 1/6, post-shock inflow for x <= 1/6
        x_grid = x
        for i in range(Nx):
            if x_grid[i] <= 1.0 / 6.0:
                # Inflow (post-shock)
                U[i, 0, :] = U_in
            else:
                # Reflective wall: mirror v
                U[i, 0, 0] = U[i, 1, 0]  # rho
                U[i, 0, 1] = U[i, 1, 1]  # rho*u
                U[i, 0, 2] = -U[i, 1, 2]  # -rho*v
                U[i, 0, 3] = U[i, 1, 3]  # E
        # Top boundary (y=Ly): approximate as pre-shock state (since true time-dependent BC is complex)
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        U_pre = prim_to_cons(rho_pre, u_pre, v_pre, p_pre, gamma)
        U[:, -1, :] = U_pre
        return U

    # --- Problem parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    y_min, y_max = pde_spec["domain"]["bounds"]["y"]
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 500))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 125))
    t0, t_final = pde_spec.get("t_span", [0.0, 0.2])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0002)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Initial condition ---
    # For x < 1/6 + y/np.sqrt(3): post-shock; else pre-shock
    shock_line = 1.0 / 6.0 + Y / np.sqrt(3)
    mask_post = X < shock_line
    mask_pre = ~mask_post
    rho = np.where(mask_post, 8.0, 1.4)
    u = np.where(mask_post, 8.25 * np.cos(np.pi / 6), 0.0)
    v = np.where(mask_post, -8.25 * np.sin(np.pi / 6), 0.0)
    p = np.where(mask_post, 116.5, 1.0)
    U = prim_to_cons(rho, u, v, p, gamma)
    # --- Time stepping ---
    # Conservative dt for explicit Euler: dt <= CFL * min(dx, dy) / max(|u|+c)
    # But plan gives dt=0.0002, so check stability
    max_u = np.max(np.abs(u))
    max_v = np.max(np.abs(v))
    max_p = np.max(np.abs(p))
    max_rho = np.max(np.abs(rho))
    max_c = np.sqrt(gamma * max_p / max_rho)
    max_speed = max(max_u + max_c, max_v + max_c)
    dt_cfl = CFL * min(dx, dy) / (max_speed + 1e-12)
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Main time loop ---
    U = U.copy()
    for n in range(Nt):
        t = t_array[n]
        # Stage 1: compute fluxes
        # X-direction
        U_L_x, U_R_x = muscl_reconstruct(U, axis=0, limiter="mc")
        flux_x_faces = hllc_flux(U_L_x, U_R_x, axis=0, gamma=gamma)
        # Y-direction
        U_L_y, U_R_y = muscl_reconstruct(U, axis=1, limiter="mc")
        flux_y_faces = hllc_flux(U_L_y, U_R_y, axis=1, gamma=gamma)
        # Compute divergence of fluxes
        # dF/dx
        dFdx = (flux_x_faces[1:, :, :] - flux_x_faces[:-1, :, :]) / dx
        # dG/dy
        dGdy = (flux_y_faces[:, 1:, :] - flux_y_faces[:, :-1, :]) / dy
        # Update (Heun's method, RK2)
        U1 = U - dt * (dFdx + dGdy)
        U1 = apply_boundary_conditions(U1, gamma, x, y, t + dt)
        # Stage 2: compute fluxes at U1
        U_L_x1, U_R_x1 = muscl_reconstruct(U1, axis=0, limiter="mc")
        flux_x_faces1 = hllc_flux(U_L_x1, U_R_x1, axis=0, gamma=gamma)
        U_L_y1, U_R_y1 = muscl_reconstruct(U1, axis=1, limiter="mc")
        flux_y_faces1 = hllc_flux(U_L_y1, U_R_y1, axis=1, gamma=gamma)
        dFdx1 = (flux_x_faces1[1:, :, :] - flux_x_faces1[:-1, :, :]) / dx
        dGdy1 = (flux_y_faces1[:, 1:, :] - flux_y_faces1[:, :-1, :]) / dy
        U2 = U - dt * (dFdx1 + dGdy1)
        U2 = apply_boundary_conditions(U2, gamma, x, y, t + dt)
        # Heun's method: average
        U = 0.5 * (U + U2)
        U = apply_boundary_conditions(U, gamma, x, y, t + dt)
    # --- Output ---
    # Only final state
    u_final = U.copy()
    # --- Residual computation ---
    # Compute residual as discrete divergence of fluxes at final state
    U_L_x, U_R_x = muscl_reconstruct(u_final, axis=0, limiter="mc")
    flux_x_faces = hllc_flux(U_L_x