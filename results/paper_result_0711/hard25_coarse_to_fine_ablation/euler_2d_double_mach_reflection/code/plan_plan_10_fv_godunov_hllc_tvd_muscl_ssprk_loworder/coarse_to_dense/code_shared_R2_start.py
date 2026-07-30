import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for MUSCL."""
        result = np.zeros_like(a)
        mask = (a * b) > 0
        result[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return result

    def cons_to_prim(U, gamma):
        """Convert conservative to primitive variables."""
        rho = U[..., 0]
        u = U[..., 1] / rho
        v = U[..., 2] / rho
        E = U[..., 3]
        p = (gamma - 1) * (E - 0.5 * rho * (u ** 2 + v ** 2))
        return rho, u, v, p

    def prim_to_cons(rho, u, v, p, gamma):
        """Convert primitive to conservative variables."""
        E = p / (gamma - 1) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.stack([rho, rho * u, rho * v, E], axis=-1)
        return U

    def compute_flux_x(U, gamma):
        """Compute F(U) in x-direction."""
        rho, u, v, p = cons_to_prim(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = u * (U[..., 3] + p)
        return F

    def compute_flux_y(U, gamma):
        """Compute G(U) in y-direction."""
        rho, u, v, p = cons_to_prim(U, gamma)
        G = np.empty_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v ** 2 + p
        G[..., 3] = v * (U[..., 3] + p)
        return G

    def sound_speed(rho, p, gamma):
        return np.sqrt(np.maximum(gamma * p / rho, 1e-12))

    def hllc_flux(U_L, U_R, gamma, direction='x'):
        """HLLC Riemann solver for Euler equations."""
        # U_L, U_R: (..., 4)
        # direction: 'x' or 'y'
        # Returns: (..., 4)
        # Convert to primitive
        rho_L, u_L, v_L, p_L = cons_to_prim(U_L, gamma)
        rho_R, u_R, v_R, p_R = cons_to_prim(U_R, gamma)
        if direction == 'x':
            vn_L = u_L
            vn_R = u_R
            vt_L = v_L
            vt_R = v_R
        else:
            vn_L = v_L
            vn_R = v_R
            vt_L = u_L
            vt_R = u_R
        E_L = U_L[..., 3]
        E_R = U_R[..., 3]
        # Compute sound speeds
        c_L = sound_speed(rho_L, p_L, gamma)
        c_R = sound_speed(rho_R, p_R, gamma)
        # Estimate wave speeds (Toro's book, eqn 10.70)
        S_L = np.minimum(vn_L - c_L, vn_R - c_R)
        S_R = np.maximum(vn_L + c_L, vn_R + c_R)
        # Pressure guess (Toro's PVRS)
        p_pvrs = 0.5 * (p_L + p_R) - 0.5 * (vn_R - vn_L) * 0.5 * (rho_L + rho_R) * 0.5 * (c_L + c_R)
        p_star = np.maximum(0.0, p_pvrs)
        # Star region speed
        q_L = np.where(p_star > p_L, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / p_L - 1)), 1.0)
        q_R = np.where(p_star > p_R, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / p_R - 1)), 1.0)
        S_L = vn_L - c_L * q_L
        S_R = vn_R + c_R * q_R
        # Contact wave speed S_M
        num = (p_R - p_L + rho_L * vn_L * (S_L - vn_L) - rho_R * vn_R * (S_R - vn_R))
        den = (rho_L * (S_L - vn_L) - rho_R * (S_R - vn_R))
        S_M = np.where(np.abs(den) > 1e-12, (num / den), 0.5 * (vn_L + vn_R))
        # Fluxes
        if direction == 'x':
            F_L = compute_flux_x(U_L, gamma)
            F_R = compute_flux_x(U_R, gamma)
        else:
            F_L = compute_flux_y(U_L, gamma)
            F_R = compute_flux_y(U_R, gamma)
        # Star states
        def star_state(U, p, vn, S, S_M):
            rho = U[..., 0]
            factor = rho * (S - vn) / (S - S_M + 1e-14)
            U_star = np.empty_like(U)
            U_star[..., 0] = factor
            if direction == 'x':
                U_star[..., 1] = factor * S_M
                U_star[..., 2] = factor * vt_L
            else:
                U_star[..., 1] = factor * vt_L
                U_star[..., 2] = factor * S_M
            E = U[..., 3]
            U_star[..., 3] = (S_M * (E + p) - vn * (E + p) + p * (S_M - vn)) / (S - S_M + 1e-14)
            return U_star

        # HLLC flux
        flux = np.zeros_like(U_L)
        # S_L > 0: flux = F_L
        mask_L = S_L >= 0
        flux[mask_L] = F_L[mask_L]
        # S_L <= 0 < S_M: flux = F_L + S_L*(U*_L - U_L)
        mask_star_L = (S_L < 0) & (S_M >= 0)
        U_star_L = star_state(U_L, p_L, vn_L, S_L, S_M)
        flux[mask_star_L] = F_L[mask_star_L] + S_L[mask_star_L, None] * (U_star_L[mask_star_L] - U_L[mask_star_L])
        # S_M <= 0 < S_R: flux = F_R + S_R*(U*_R - U_R)
        mask_star_R = (S_M < 0) & (S_R > 0)
        U_star_R = star_state(U_R, p_R, vn_R, S_R, S_M)
        flux[mask_star_R] = F_R[mask_star_R] + S_R[mask_star_R, None] * (U_star_R[mask_star_R] - U_R[mask_star_R])
        # S_R <= 0: flux = F_R
        mask_R = S_R <= 0
        flux[mask_R] = F_R[mask_R]
        return flux

    def apply_boundary(U, gamma, x, y, dx, dy, t):
        """Apply boundary conditions in-place to ghost cells."""
        # U: (Nx+4, Ny+4, 4)
        Nx, Ny = U.shape[0] - 4, U.shape[1] - 4
        # Left boundary (inflow, post-shock)
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi / 6)
        v_in = -8.25 * np.sin(np.pi / 6)
        p_in = 116.5
        U_in = prim_to_cons(rho_in, u_in, v_in, p_in, gamma)
        for j in range(Ny):
            U[0, j+2] = U_in
            U[1, j+2] = U_in
        # Right boundary (outflow: zero-gradient)
        U[-2, 2:-2] = U[-3, 2:-2]
        U[-1, 2:-2] = U[-3, 2:-2]
        # Bottom boundary: reflective wall for x > 1/6, post-shock inflow for x <= 1/6
        xg = x
        for i in range(Nx):
            if xg[i] <= 1.0/6.0:
                U[i+2, 0] = U_in
                U[i+2, 1] = U_in
            else:
                # Reflective wall: v = 0, other conserved unchanged
                U[i+2, 0] = U[i+2, 2]
                U[i+2, 1] = U[i+2, 2]
                U[i+2, 0, 2] *= -1  # reverse v
                U[i+2, 1, 2] *= -1
        # Top boundary: time-dependent continuation of incident shock
        # For simplicity, use pre-shock state everywhere
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        U_pre = prim_to_cons(rho_pre, u_pre, v_pre, p_pre, gamma)
        for i in range(Nx):
            U[i+2, -2] = U_pre
            U[i+2, -1] = U_pre
        # Corners: copy from adjacent
        U[0, 0] = U[2, 2]
        U[0, -1] = U[2, -3]
        U[-1, 0] = U[-3, 2]
        U[-1, -1] = U[-3, -3]
        U[0, 1] = U[2, 2]
        U[1, 0] = U[2, 2]
        U[0, -2] = U[2, -3]
        U[1, -1] = U[2, -3]
        U[-2, 0] = U[-3, 2]
        U[-1, 1] = U[-3, 2]
        U[-2, -1] = U[-3, -3]
        U[-1, -2] = U[-3, -3]

    def muscl_reconstruct(U, axis):
        """MUSCL reconstruction with minmod limiter, returns left/right states at interfaces."""
        # U: (..., 4)
        # axis: 0 for x, 1 for y
        # Returns: U_L, U_R at interfaces (shape: (N+1, Ny, 4) or (Nx, N+1, 4))
        # Shifted arrays for slopes
        if axis == 0:
            dU_minus = U[2:-2, :, :] - U[1:-3, :, :]
            dU_plus = U[3:-1, :, :] - U[2:-2, :, :]
            slope = minmod(dU_minus, dU_plus)
            U_L = U[2:-2, :, :] + 0.5 * slope
            U_R = U[3:-1, :, :] - 0.5 * slope
            # At interfaces: left is U_L[i], right is U_R[i]
            # For interface i, left state is U_L[i-1], right state is U_R[i]
            U_L_int = np.empty_like(U[2:-2, :, :])
            U_R_int = np.empty_like(U[2:-2, :, :])
            U_L_int[1:, :, :] = U_L[:-1, :, :]
            U_L_int[0, :, :] = U[2:-2, :, :] [0, :, :]  # fallback to cell value
            U_R_int[:-1, :, :] = U_R[1:, :, :]
            U_R_int[-1, :, :] = U[3:-1, :, :] [-1, :, :]
            return U_L_int, U_R_int
        else:
            dU_minus = U[:, 2:-2, :] - U[:, 1:-3, :]
            dU_plus = U[:, 3:-1, :] - U[:, 2:-2, :]
            slope = minmod(dU_minus, dU_plus)
            U_L = U[:, 2:-2, :] + 0.5 * slope
            U_R = U[:, 3:-1, :] - 0.5 * slope
            U_L_int = np.empty_like(U[:, 2:-2, :])
            U_R_int = np.empty_like(U[:, 2:-2, :])
            U_L_int[:, 1:, :] = U_L[:, :-1, :]
            U_L_int[:, 0, :] = U[:, 2:-2, :] [:, 0, :]
            U_R_int[:, :-1, :] = U_R[:, 1:, :]
            U_R_int[:, -1, :] = U[:, 3:-1, :] [:, -1, :]
            return U_L_int, U_R_int

    # --- Problem parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 4.0])
    y_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    y_min, y_max = float(y_bounds[0]), float(y_bounds[1])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 300))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 75))
    t0, t_final = float(pde_spec.get("t_span", [0.0, 0.2])[0]), float(pde_spec.get("t_span", [0.0, 0.2])[1])
    dt = float(plan.get("time_stepping", {}).get("dt", 0.0003))
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    # Ghost cells: 2 on each side
    shapeU = (Nx + 4, Ny + 4, 4)
    # --- Initial condition ---
    U = np.zeros(shapeU)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Initial condition: double Mach reflection
    # For (x, y) such that x < 1/6 + y/np.sqrt(3): post-shock, else pre-shock
    mask = X < (1.0 / 6.0 + Y / np.sqrt(3))
    rho = np.where(mask, 8.0, 1.4)
    u = np.where(mask, 8.25 * np.cos(np.pi / 6), 0.0)
    v = np.where(mask, -8.25 * np.sin(np.pi / 6), 0.0)
    p = np.where(mask, 116.5, 1.0)
    E = p / (gamma - 1) + 0.5 * rho * (u ** 2 + v ** 2)
    U_init = np.stack([rho, rho * u, rho * v, E], axis=-1)
    # Insert into interior of U
    U[2:-2, 2:-2, :] = U_init
    # --- Time stepping ---
    U_new = np.empty_like(U)
    for n in range(Nt):
        t = t0 + n * dt
        # Apply boundary conditions
        apply_boundary(U, gamma, x, y, dx, dy, t)
        # MUSCL reconstruction in x
        U_Lx, U_Rx = muscl_reconstruct(U, axis=0)
        # Compute HLLC fluxes in x at interfaces
        flux_x = hllc_flux(U_Lx, U_Rx, gamma, direction='x')
        # MUSCL reconstruction in y
        U_Ly, U_Ry = muscl_reconstruct(U, axis=1)
        # Compute HLLC fluxes in y at interfaces
        flux_y = hllc_flux(U_Ly, U_Ry, gamma, direction='y')
        # Compute flux differences
        # x-direction
        dF = (flux_x[1:, :, :] - flux_x[:-1, :, :]) / dx
        # y-direction
        dG = (flux_y[:, 1:, :] - flux_y[:, :-1, :]) / dy
        # Interior update (SSP-RK2)
        U_in = U[2:-2, 2:-2, :]
        rhs = -dF[1:-1, 1:-1, :] - dG[1:-1, 1:-1, :]
        U1 = U_in + dt * rhs
        # Stage 2
        U_tmp = np.zeros_like(U)
        U_tmp[2:-2, 2:-2, :] = U1
        apply_boundary(U_tmp, gamma, x, y, dx, dy, t + dt)
        # MUSCL reconstruction for stage 2
        U_Lx2, U_Rx2 = muscl_reconstruct(U_tmp, axis=0)
        flux_x2 = hllc_flux(U_Lx2, U_Rx2, gamma, direction='x')
        U_Ly2, U_Ry2 = mus