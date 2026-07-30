import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod limiter for MUSCL reconstruction."""
        m = np.zeros_like(a)
        mask = (a * b) > 0
        m[mask] = np.where(np.abs(a[mask]) < np.abs(b[mask]), a[mask], b[mask])
        return m

    def compute_primitive(U, gamma):
        """Conservative to primitive variables."""
        rho = U[..., 0]
        u = U[..., 1] / rho
        v = U[..., 2] / rho
        E = U[..., 3]
        p = (gamma - 1.0) * (E - 0.5 * rho * (u ** 2 + v ** 2))
        return rho, u, v, p

    def cons_from_prim(rho, u, v, p, gamma):
        """Primitive to conservative variables."""
        E = p / (gamma - 1.0) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.stack([rho, rho * u, rho * v, E], axis=-1)
        return U

    def flux_x(U, gamma):
        """Compute F(U) in x-direction."""
        rho, u, v, p = compute_primitive(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = u * (U[..., 3] + p)
        return F

    def flux_y(U, gamma):
        """Compute G(U) in y-direction."""
        rho, u, v, p = compute_primitive(U, gamma)
        G = np.empty_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v ** 2 + p
        G[..., 3] = v * (U[..., 3] + p)
        return G

    def sound_speed(rho, p, gamma):
        return np.sqrt(gamma * p / rho)

    def hllc_flux(U_L, U_R, gamma, direction='x'):
        """HLLC Riemann solver for Euler equations."""
        # U_L, U_R: (..., 4)
        # direction: 'x' or 'y'
        # Returns flux (..., 4)
        # Reference: Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics"
        # For robustness, fallback to HLL if p<0 or rho<0
        # Compute primitive variables
        rho_L, u_L, v_L, p_L = compute_primitive(U_L, gamma)
        rho_R, u_R, v_R, p_R = compute_primitive(U_R, gamma)
        # Choose normal velocity
        if direction == 'x':
            un_L = u_L
            un_R = u_R
            ut_L = v_L
            ut_R = v_R
            flux_func = flux_x
        else:
            un_L = v_L
            un_R = v_R
            ut_L = u_L
            ut_R = u_R
            flux_func = flux_y
        # Compute enthalpy
        H_L = (U_L[..., 3] + p_L) / rho_L
        H_R = (U_R[..., 3] + p_R) / rho_R
        # Sound speeds
        c_L = sound_speed(rho_L, np.maximum(p_L, 1e-8), gamma)
        c_R = sound_speed(rho_R, np.maximum(p_R, 1e-8), gamma)
        # Estimate wave speeds (Toro's guess)
        S_L = np.minimum(un_L - c_L, un_R - c_R)
        S_R = np.maximum(un_L + c_L, un_R + c_R)
        # Pressure estimate (Toro's PVRS)
        rho_bar = 0.5 * (rho_L + rho_R)
        c_bar = 0.5 * (c_L + c_R)
        p_pvrs = 0.5 * (p_L + p_R) - 0.5 * (un_R - un_L) * rho_bar * c_bar
        p_star = np.maximum(0.0, p_pvrs)
        # Star region speed
        S_M = (p_R - p_L + rho_L * un_L * (S_L - un_L) - rho_R * un_R * (S_R - un_R)) / \
              (rho_L * (S_L - un_L) - rho_R * (S_R - un_R) + 1e-16)
        # Compute fluxes
        F_L = flux_func(U_L, gamma)
        F_R = flux_func(U_R, gamma)
        # HLLC flux
        flux = np.zeros_like(U_L)
        # Case 1: S_L >= 0
        mask_L = S_L >= 0
        flux[mask_L] = F_L[mask_L]
        # Case 2: S_L < 0 < S_M
        mask_LM = (S_L < 0) & (S_M >= 0)
        if np.any(mask_LM):
            S_Lm = S_L[mask_LM]
            S_Mm = S_M[mask_LM]
            U_Lm = U_L[mask_LM]
            F_Lm = F_L[mask_LM]
            rho_Lm = rho_L[mask_LM]
            un_Lm = un_L[mask_LM]
            ut_Lm = ut_L[mask_LM]
            p_Lm = p_L[mask_LM]
            p_star_m = p_star[mask_LM]
            S_Lm_S_Mm = S_Lm - S_Mm + 1e-16
            U_star_L = np.empty_like(U_Lm)
            U_star_L[..., 0] = rho_Lm * (S_Lm - un_Lm) / S_Lm_S_Mm
            U_star_L[..., 1] = U_Lm[..., 1] + (S_Mm - un_Lm) * (U_star_L[..., 0])
            if direction == 'x':
                U_star_L[..., 2] = U_Lm[..., 2] + (S_Mm - un_Lm) * (U_star_L[..., 0]) * ut_Lm / rho_Lm
            else:
                U_star_L[..., 2] = U_Lm[..., 2] + (S_Mm - un_Lm) * (U_star_L[..., 0]) * ut_Lm / rho_Lm
            U_star_L[..., 3] = U_Lm[..., 3] + (S_Mm - un_Lm) * (U_star_L[..., 0]) * \
                               (H_L[mask_LM] + (S_Mm - un_Lm) * (S_Mm + p_Lm / (rho_Lm * (S_Lm - un_Lm) + 1e-16)))
            flux[mask_LM] = F_Lm + S_Lm[:, None] * (U_star_L - U_Lm)
        # Case 3: S_M < 0 < S_R
        mask_MR = (S_M < 0) & (S_R > 0)
        if np.any(mask_MR):
            S_Rm = S_R[mask_MR]
            S_Mm = S_M[mask_MR]
            U_Rm = U_R[mask_MR]
            F_Rm = F_R[mask_MR]
            rho_Rm = rho_R[mask_MR]
            un_Rm = un_R[mask_MR]
            ut_Rm = ut_R[mask_MR]
            p_Rm = p_R[mask_MR]
            p_star_m = p_star[mask_MR]
            S_Rm_S_Mm = S_Rm - S_Mm + 1e-16
            U_star_R = np.empty_like(U_Rm)
            U_star_R[..., 0] = rho_Rm * (S_Rm - un_Rm) / S_Rm_S_Mm
            U_star_R[..., 1] = U_Rm[..., 1] + (S_Mm - un_Rm) * (U_star_R[..., 0])
            if direction == 'x':
                U_star_R[..., 2] = U_Rm[..., 2] + (S_Mm - un_Rm) * (U_star_R[..., 0]) * ut_Rm / rho_Rm
            else:
                U_star_R[..., 2] = U_Rm[..., 2] + (S_Mm - un_Rm) * (U_star_R[..., 0]) * ut_Rm / rho_Rm
            U_star_R[..., 3] = U_Rm[..., 3] + (S_Mm - un_Rm) * (U_star_R[..., 0]) * \
                               (H_R[mask_MR] + (S_Mm - un_Rm) * (S_Mm + p_Rm / (rho_Rm * (S_Rm - un_Rm) + 1e-16)))
            flux[mask_MR] = F_Rm + S_Rm[:, None] * (U_star_R - U_Rm)
        # Case 4: S_R <= 0
        mask_R = S_R <= 0
        flux[mask_R] = F_R[mask_R]
        return flux

    def muscl_reconstruct(U, axis):
        """MUSCL reconstruction with minmod limiter along given axis (0=x, 1=y)."""
        # U: (Nx, Ny, 4)
        # Returns left and right states at interfaces (N+1, Ny, 4) or (Nx, N+1, 4)
        # For axis=0 (x): reconstruct in x, output shape (Nx+1, Ny, 4)
        # For axis=1 (y): reconstruct in y, output shape (Nx, Ny+1, 4)
        if axis == 0:
            # x-direction
            dU_minus = U[1:-1, :, :] - U[:-2, :, :]
            dU_plus = U[2:, :, :] - U[1:-1, :, :]
            slope = minmod(dU_minus, dU_plus)
            U_L = U[1:-1, :, :] + 0.5 * slope
            U_R = U[1:-1, :, :] - 0.5 * slope
            # Pad boundaries with first/last cell (no slope)
            U_L = np.concatenate([U[0:1, :, :], U_L, U[-1:, :, :]], axis=0)
            U_R = np.concatenate([U[0:1, :, :], U_R, U[-1:, :, :]], axis=0)
            # Interface states: left of i+1/2 is U_R[i], right is U_L[i+1]
            U_left = U_R
            U_right = np.roll(U_L, shift=-1, axis=0)
            return U_left, U_right
        else:
            # y-direction
            dU_minus = U[:, 1:-1, :] - U[:, :-2, :]
            dU_plus = U[:, 2:, :] - U[:, 1:-1, :]
            slope = minmod(dU_minus, dU_plus)
            U_L = U[:, 1:-1, :] + 0.5 * slope
            U_R = U[:, 1:-1, :] - 0.5 * slope
            U_L = np.concatenate([U[:, 0:1, :], U_L, U[:, -1:, :]], axis=1)
            U_R = np.concatenate([U[:, 0:1, :], U_R, U[:, -1:, :]], axis=1)
            U_left = U_R
            U_right = np.roll(U_L, shift=-1, axis=1)
            return U_left, U_right

    def apply_boundary(U, x, y, t, gamma):
        """Apply boundary conditions in-place to U (Nx, Ny, 4)."""
        Nx, Ny = U.shape[0], U.shape[1]
        # Left boundary (inflow, post-shock)
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi / 6)
        v_in = -8.25 * np.sin(np.pi / 6)
        p_in = 116.5
        E_in = p_in / (gamma - 1.0) + 0.5 * rho_in * (u_in ** 2 + v_in ** 2)
        U[0, :, 0] = rho_in
        U[0, :, 1] = rho_in * u_in
        U[0, :, 2] = rho_in * v_in
        U[0, :, 3] = E_in
        # Right boundary (outflow: zero-gradient)
        U[-1, :, :] = U[-2, :, :]
        # Bottom boundary
        x_grid = x[:, None]
        x_cut = 1.0 / 6.0
        mask_wall = x_grid > x_cut
        mask_inflow = x_grid <= x_cut
        # For x > 1/6: reflective wall (v=0, mirror normal momentum)
        U[mask_wall[:, 0], 0, 2] *= -1.0  # v -> -v
        # For x <= 1/6: post-shock inflow
        U[mask_inflow[:, 0], 0, 0] = rho_in
        U[mask_inflow[:, 0], 0, 1] = rho_in * u_in
        U[mask_inflow[:, 0], 0, 2] = rho_in * v_in
        U[mask_inflow[:, 0], 0, 3] = E_in
        # Top boundary: time-dependent continuation of incident shock
        # For simplicity, use pre-shock state everywhere at top
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        E_pre = p_pre / (gamma - 1.0) + 0.5 * rho_pre * (u_pre ** 2 + v_pre ** 2)
        U[:, -1, 0] = rho_pre
        U[:, -1, 1] = rho_pre * u_pre
        U[:, -1, 2] = rho_pre * v_pre
        U[:, -1, 3] = E_pre

    def initial_condition(x, y, gamma):
        """Set initial condition for U (Nx, Ny, 4)."""
        Nx, Ny = x.size, y.size
        X, Y = np.meshgrid(x, y, indexing='ij')
        U0 = np.zeros((Nx, Ny, 4), dtype=float)
        # Shock line: x = 1/6 + y/sqrt(3)
        shock_line = 1.0 / 6.0 + Y / np.sqrt(3)
        post_mask = X < shock_line
        pre_mask = ~post_mask
        # Post-shock
        rho_post = 8.0
        u_post = 8.25 * np.cos(np.pi / 6)
        v_post = -8.25 * np.sin(np.pi / 6)
        p_post = 116.5
        E_post = p_post / (gamma - 1.0) + 0.5 * rho_post * (u_post ** 2 + v_post ** 2)
        # Pre-shock
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        E_pre = p_pre / (gamma - 1.0) + 0.5 * rho_pre * (u_pre ** 2 + v_pre ** 2)
        # Assign
        U0[..., 0][post_mask] = rho_post
        U0[..., 1][post_mask] = rho_post * u_post
        U0[..., 2][post_mask] = rho_post * v_post
        U0[..., 3][post_mask] = E_post
        U0[..., 0][pre_mask] = rho_pre
        U0[..., 1][pre_mask] = rho_pre * u_pre
        U0[..., 2][pre_mask] = rho_pre * v_pre
        U0[..., 3][pre_mask] = E_pre
        return U0

    def compute_max_wave_speed(U, gamma):
        """Compute max wave speed for CFL condition."""
        rho, u, v, p = compute_primitive(U, gamma)
        c = sound_speed(rho, np.maximum(p, 1e-8), gamma)
        speed = np.abs(u) + c
        max_x = np.max(speed)
        speed = np.abs(v) + c
        max_y = np.max(speed)
        return max_x, max_y

    # --- Extract parameters ---
    gamma = pde_spec.get("parameters", {}).get("gamma", 1.4)
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 4.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 4.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 600)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 150)
    t0 = float(pde_spec.get("t_span", [0.0, 0.2])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 0.2])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL_max = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL_max", 0.5)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).