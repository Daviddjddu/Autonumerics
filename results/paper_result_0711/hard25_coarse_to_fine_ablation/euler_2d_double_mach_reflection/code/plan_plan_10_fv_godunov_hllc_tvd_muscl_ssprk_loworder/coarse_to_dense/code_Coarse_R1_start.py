import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for MUSCL reconstruction."""
        m = np.zeros_like(a)
        mask = (a * b) > 0
        m[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return m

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
        """Compute F(U) for the Euler equations."""
        rho, u, v, p = cons_to_prim(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = u * (U[..., 3] + p)
        return F

    def compute_flux_y(U, gamma):
        """Compute G(U) for the Euler equations."""
        rho, u, v, p = cons_to_prim(U, gamma)
        G = np.empty_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v ** 2 + p
        G[..., 3] = v * (U[..., 3] + p)
        return G

    def sound_speed(rho, p, gamma):
        """Compute sound speed."""
        return np.sqrt(np.abs(gamma * p / rho))

    def hllc_flux(U_L, U_R, normal, gamma):
        """HLLC approximate Riemann solver for Euler equations.

        normal: (nx, ny) direction, e.g. (1,0) for x, (0,1) for y
        U_L, U_R: (..., 4)
        Returns: (..., 4)
        """
        # Convert to primitive
        rho_L, u_L, v_L, p_L = cons_to_prim(U_L, gamma)
        rho_R, u_R, v_R, p_R = cons_to_prim(U_R, gamma)

        # Project velocities onto normal
        un_L = u_L * normal[0] + v_L * normal[1]
        un_R = u_R * normal[0] + v_R * normal[1]

        # Total enthalpy
        H_L = (U_L[..., 3] + p_L) / rho_L
        H_R = (U_R[..., 3] + p_R) / rho_R

        # Sound speeds
        c_L = sound_speed(rho_L, p_L, gamma)
        c_R = sound_speed(rho_R, p_R, gamma)

        # Estimate wave speeds (Toro's book, eqn 10.70)
        S_L = np.minimum(un_L - c_L, un_R - c_R)
        S_R = np.maximum(un_L + c_L, un_R + c_R)

        # Pressure guess (Toro's PVRS)
        p_pvrs = 0.5 * (p_L + p_R) - 0.5 * (un_R - un_L) * 0.5 * (rho_L + rho_R) * 0.5 * (c_L + c_R)
        p_star = np.maximum(0.0, p_pvrs)

        # Star region speed
        q_L = np.where(p_star > p_L, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / p_L - 1)), 1.0)
        q_R = np.where(p_star > p_R, np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p_star / p_R - 1)), 1.0)
        S_L = un_L - c_L * q_L
        S_R = un_R + c_R * q_R

        # Contact wave speed
        S_M_num = (p_R - p_L + rho_L * un_L * (S_L - un_L) - rho_R * un_R * (S_R - un_R))
        S_M_den = (rho_L * (S_L - un_L) - rho_R * (S_R - un_R))
        S_M = np.where(S_M_den != 0, S_M_num / S_M_den, 0.0)

        # Fluxes
        if normal[0] == 1 and normal[1] == 0:
            F_L = compute_flux_x(U_L, gamma)
            F_R = compute_flux_x(U_R, gamma)
        else:
            F_L = compute_flux_y(U_L, gamma)
            F_R = compute_flux_y(U_R, gamma)

        # HLLC flux
        flux = np.zeros_like(U_L)
        # Case 1: S_L >= 0
        mask_L = S_L >= 0
        flux[mask_L] = F_L[mask_L]
        # Case 2: S_L < 0 < S_M
        mask_LM = (S_L < 0) & (S_M >= 0)
        U_star_L = np.zeros_like(U_L[mask_LM])
        S_Lm_un_L = S_L[mask_LM] - un_L[mask_LM]
        S_Lm_SM = S_L[mask_LM] - S_M[mask_LM]
        U_star_L[..., 0] = rho_L[mask_LM] * (S_Lm_un_L) / S_Lm_SM
        U_star_L[..., 1] = (U_L[mask_LM, 1] +
                            (S_M[mask_LM] - un_L[mask_LM]) * U_star_L[..., 0] * normal[0])
        U_star_L[..., 2] = (U_L[mask_LM, 2] +
                            (S_M[mask_LM] - un_L[mask_LM]) * U_star_L[..., 0] * normal[1])
        E_L = U_L[mask_LM, 3]
        E_star_L = ((S_L[mask_LM] - un_L[mask_LM]) * E_L -
                    p_L[mask_LM] * un_L[mask_LM] +
                    p_star[mask_LM] * S_M[mask_LM]) / S_Lm_SM
        U_star_L[..., 3] = E_star_L
        flux[mask_LM] = (F_L[mask_LM] +
                         S_L[mask_LM][..., None] * (U_star_L - U_L[mask_LM]))
        # Case 3: S_M < 0 < S_R
        mask_MR = (S_M < 0) & (S_R > 0)
        U_star_R = np.zeros_like(U_R[mask_MR])
        S_Rm_un_R = S_R[mask_MR] - un_R[mask_MR]
        S_Rm_SM = S_R[mask_MR] - S_M[mask_MR]
        U_star_R[..., 0] = rho_R[mask_MR] * (S_Rm_un_R) / S_Rm_SM
        U_star_R[..., 1] = (U_R[mask_MR, 1] +
                            (S_M[mask_MR] - un_R[mask_MR]) * U_star_R[..., 0] * normal[0])
        U_star_R[..., 2] = (U_R[mask_MR, 2] +
                            (S_M[mask_MR] - un_R[mask_MR]) * U_star_R[..., 0] * normal[1])
        E_R = U_R[mask_MR, 3]
        E_star_R = ((S_R[mask_MR] - un_R[mask_MR]) * E_R -
                    p_R[mask_MR] * un_R[mask_MR] +
                    p_star[mask_MR] * S_M[mask_MR]) / S_Rm_SM
        U_star_R[..., 3] = E_star_R
        flux[mask_MR] = (F_R[mask_MR] +
                         S_R[mask_MR][..., None] * (U_star_R - U_R[mask_MR]))
        # Case 4: S_R <= 0
        mask_R = S_R <= 0
        flux[mask_R] = F_R[mask_R]
        return flux

    def apply_boundary(U, x, y, gamma, t, dx, dy):
        """Apply boundary conditions in-place to U (with ghost cells)."""
        Nx, Ny = U.shape[0] - 2, U.shape[1] - 2
        # Left: inflow (post-shock state)
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi / 6)
        v_in = -8.25 * np.sin(np.pi / 6)
        p_in = 116.5
        U_in = prim_to_cons(rho_in, u_in, v_in, p_in, gamma)
        U[0, 1:-1, :] = U_in  # left ghost
        # Right: outflow (zero-gradient)
        U[-1, 1:-1, :] = U[-2, 1:-1, :]
        # Bottom: reflective wall for x > 1/6, inflow for x <= 1/6
        xg = x
        for i in range(Nx + 2):
            if xg[i] <= 1.0 / 6.0:
                U[i, 0, :] = U_in
            else:
                # Reflective: u, v = (u, -v)
                U[i, 0, 0] = U[i, 1, 0]  # rho
                U[i, 0, 1] = U[i, 1, 1]  # rho*u
                U[i, 0, 2] = -U[i, 1, 2]  # rho*v
                U[i, 0, 3] = U[i, 1, 3]  # E
        # Top: time-dependent continuation of incident shock
        # For simplicity, use pre-shock state everywhere at top
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        U_pre = prim_to_cons(rho_pre, u_pre, v_pre, p_pre, gamma)
        U[:, -1, :] = U_pre
        # Corners: fill by copying nearest valid cell
        U[0, 0, :] = U[1, 1, :]
        U[0, -1, :] = U[1, -2, :]
        U[-1, 0, :] = U[-2, 1, :]
        U[-1, -1, :] = U[-2, -2, :]

    # --- Parse parameters ---
    gamma = pde_spec.get('parameters', {}).get('gamma', 1.4)
    # Domain
    x0, x1 = pde_spec['domain']['bounds']['x']
    y0, y1 = pde_spec['domain']['bounds']['y']
    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 300)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 75)
    # Time
    t0, t1 = pde_spec.get('t_span', [0.0, 0.2])
    t_final = t1
    dt = plan.get('time_stepping', {}).get('dt', 0.0003)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Coordinates (cell centers)
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    # Ghost cells for FV
    xg = np.linspace(x0 - dx / 2, x1 + dx / 2, Nx + 2)
    yg = np.linspace(y0 - dy / 2, y1 + dy / 2, Ny + 2)
    # Meshgrid for initial condition
    X, Y = np.meshgrid(x, y, indexing='ij')
    Xg, Yg = np.meshgrid(xg, yg, indexing='ij')

    # --- Initial condition ---
    U0 = np.zeros((Nx, Ny, 4), dtype=float)
    # Parse initial condition
    # For (x, y) such that x < 1/6 + y/np.sqrt(3): post-shock; else: pre-shock
    mask = X < (1.0 / 6.0 + Y / np.sqrt(3))
    # Post-shock
    rho_post = 8.0
    u_post = 8.25 * np.cos(np.pi / 6)
    v_post = -8.25 * np.sin(np.pi / 6)
    p_post = 116.5
    E_post = p_post / (gamma - 1) + 0.5 * rho_post * (u_post ** 2 + v_post ** 2)
    # Pre-shock
    rho_pre = 1.4
    u_pre = 0.0
    v_pre = 0.0
    p_pre = 1.0
    E_pre = p_pre / (gamma - 1) + 0.5 * rho_pre * (u_pre ** 2 + v_pre ** 2)
    # Assign
    U0[..., 0] = np.where(mask, rho_post, rho_pre)
    U0[..., 1] = np.where(mask, rho_post * u_post, rho_pre * u_pre)
    U0[..., 2] = np.where(mask, rho_post * v_post, rho_pre * v_pre)
    U0[..., 3] = np.where(mask, E_post, E_pre)

    # --- Allocate solution with ghost cells ---
    U = np.zeros((Nx + 2, Ny + 2, 4), dtype=float)
    U[1:-1, 1:-1, :] = U0

    # --- Time stepping ---
    t = t0
    t_array = np.linspace(t0, t_final, Nt + 1)
    # For output, only store final state
    for n in range(Nt):
        # Apply boundary conditions
        apply_boundary(U, xg, yg, gamma, t, dx, dy)
        U0 = U.copy()
        # MUSCL reconstruction (minmod) in x
        UL_x = U[0:-2, 1:-1, :]
        UC_x = U[1:-1, 1:-1, :]
        UR_x = U[2:, 1:-1, :]
        dU_L_x = UC_x - UL_x
        dU_R_x = UR_x - UC_x
        slope_x = minmod(dU_L_x, dU_R_x)
        U_L_x = UC_x - 0.5 * slope_x
        U_R_x = UC_x + 0.5 * slope_x
        # MUSCL reconstruction (minmod) in y
        UL_y = U[1:-1, 0:-2, :]
        UC_y = U[1:-1, 1:-1, :]
        UR_y = U[1:-1, 2:, :]
        dU_L_y = UC_y - UL_y
        dU_R_y = UR_y - UC_y
        slope_y = minmod(dU_L_y, dU_R_y)
        U_L_y = UC_y - 0.5 * slope_y
        U_R_y = UC_y + 0.5 * slope_y
        # Compute interface fluxes (HLLC)
        # x-direction fluxes at i+1/2, j
        flux_x = np.zeros((Nx + 1, Ny, 4))
        for i in range(Nx + 1):
            UL = U_R_x[i - 1, :, :] if i > 0 else U[0, 1:-1, :]
            UR = U_L_x[i, :, :] if i < Nx else U[-1, 1:-1, :]
            flux_x[i, :, :] = hllc_flux(UL, UR, (1, 0), gamma)
        # y-direction fluxes at i, j+1/2
        flux_y = np.zeros((Nx, Ny + 1, 4))
        for j in range(Ny + 1):
            UL = U_R_y[:, j - 1, :] if j > 0 else U[1:-1, 0, :]
            UR = U_L_y[:, j, :] if j < Ny else U[1:-1, -1, :]
            flux_y[:, j, :] = hllc_flux(UL, UR, (0, 1), gamma)
        # Compute residual (RHS)
        rhs = np.zeros((Nx, Ny, 4))
        rhs += -(flux_x[1:, :, :] - flux_x[:-1, :, :]) / dx
        rhs += -(flux_y[:, 1:, :] - flux_y[:, :-1, :]) / dy
        # SSP-RK2
        U1 = U[1:-1, 1:-1, :] + dt * rhs
        U_tmp = np.zeros_like(U)
        U_tmp[1:-1, 1:-1, :] = U1
        apply_boundary(U_tmp, xg, yg, gamma, t + dt, dx, dy)
        # MUSCL and fluxes for stage 2
        UL_x = U_tmp[0:-2, 1:-1, :]
        UC_x = U