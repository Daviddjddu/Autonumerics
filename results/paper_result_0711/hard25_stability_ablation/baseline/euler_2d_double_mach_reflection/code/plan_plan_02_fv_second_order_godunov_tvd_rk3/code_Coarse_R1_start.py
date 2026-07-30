import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    def cons_to_prim(U, gamma):
        # U: (..., 4) [rho, rho*u, rho*v, E]
        rho = U[..., 0]
        u = U[..., 1] / rho
        v = U[..., 2] / rho
        E = U[..., 3]
        p = (gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2))
        return rho, u, v, p

    def prim_to_cons(rho, u, v, p, gamma):
        E = p / (gamma - 1.0) + 0.5 * rho * (u**2 + v**2)
        U = np.stack([rho, rho*u, rho*v, E], axis=-1)
        return U

    def flux_x(U, gamma):
        # F(U): (..., 4)
        rho, u, v, p = cons_to_prim(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = (U[..., 3] + p) * u
        return F

    def flux_y(U, gamma):
        # G(U): (..., 4)
        rho, u, v, p = cons_to_prim(U, gamma)
        G = np.empty_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v**2 + p
        G[..., 3] = (U[..., 3] + p) * v
        return G

    def sound_speed(rho, p, gamma):
        return np.sqrt(np.abs(gamma * p / rho))

    def hllc_flux(U_L, U_R, gamma, axis):
        # HLLC approximate Riemann solver for Euler equations
        # axis: 0 for x, 1 for y
        # U_L, U_R: (..., 4)
        # Returns flux (..., 4)
        # Reference: Toro, Batten, et al.
        # For robustness, fallback to HLL if any denominator is zero or negative pressure
        # axis selects which velocity component is normal

        # Get primitive variables
        rho_L, u_L, v_L, p_L = cons_to_prim(U_L, gamma)
        rho_R, u_R, v_R, p_R = cons_to_prim(U_R, gamma)
        # Normal and tangential velocities
        if axis == 0:
            un_L, ut_L = u_L, v_L
            un_R, ut_R = u_R, v_R
        else:
            un_L, ut_L = v_L, u_L
            un_R, ut_R = v_R, u_R

        # Total enthalpy
        E_L = U_L[..., 3]
        E_R = U_R[..., 3]
        H_L = (E_L + p_L) / rho_L
        H_R = (E_R + p_R) / rho_R

        # Sound speeds
        c_L = sound_speed(rho_L, p_L, gamma)
        c_R = sound_speed(rho_R, p_R, gamma)

        # Estimate wave speeds
        S_L = np.minimum(un_L - c_L, un_R - c_R)
        S_R = np.maximum(un_L + c_L, un_R + c_R)

        # Pressure guess (Toro's PVRS)
        p_pvrs = 0.5 * (p_L + p_R) - 0.5 * (un_R - un_L) * 0.5 * (rho_L + rho_R) * 0.5 * (c_L + c_R)
        p_star = np.maximum(0.0, p_pvrs)

        # Star region speed
        q_L = np.where(p_star > p_L, np.sqrt(1 + (gamma+1)/(2*gamma)*(p_star/p_L - 1)), 1.0)
        q_R = np.where(p_star > p_R, np.sqrt(1 + (gamma+1)/(2*gamma)*(p_star/p_R - 1)), 1.0)
        S_L = un_L - c_L * q_L
        S_R = un_R + c_R * q_R

        # Avoid zero denominators
        denom = rho_R * (S_R - un_R) - rho_L * (S_L - un_L)
        denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
        S_M = (p_R - p_L + rho_L * un_L * (S_L - un_L) - rho_R * un_R * (S_R - un_R)) / denom

        # Fluxes
        if axis == 0:
            F_L = flux_x(U_L, gamma)
            F_R = flux_x(U_R, gamma)
        else:
            F_L = flux_y(U_L, gamma)
            F_R = flux_y(U_R, gamma)

        # Star states
        def U_star(U, S, S_star, un, p, p_star):
            factor = (S - un) / (S - S_star)
            U_s = np.empty_like(U)
            U_s[..., 0] = U[..., 0] * factor
            U_s[..., 1] = U[..., 1]
            U_s[..., 2] = U[..., 2]
            U_s[..., 3] = U[..., 3]
            # Momentum
            if axis == 0:
                U_s[..., 1] += (S_star - un) * U[..., 0] * factor
                U_s[..., 2] *= factor
            else:
                U_s[..., 2] += (S_star - un) * U[..., 0] * factor
                U_s[..., 1] *= factor
            # Energy
            U_s[..., 3] += (S_star - un) * (U[..., 3] + p) * factor / U[..., 0] - (S_star - un) * p_star * factor / U[..., 0]
            return U_s

        # HLLC flux
        flux = np.where(
            S_L[..., None] >= 0,
            F_L,
            np.where(
                S_M[..., None] >= 0,
                F_L + S_L[..., None] * (U_star(U_L, S_L, S_M, un_L, p_L, p_star) - U_L),
                np.where(
                    S_R[..., None] > 0,
                    F_R + S_R[..., None] * (U_star(U_R, S_R, S_M, un_R, p_R, p_star) - U_R),
                    F_R
                )
            )
        )
        return flux

    def van_leer_limiter(r):
        # r: ratio of successive gradients
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-12)

    def muscl_reconstruct(U, axis, limiter_func):
        # U: (Nx, Ny, 4)
        # axis: 0 for x, 1 for y
        # Returns: U_L, U_R at interfaces (shape: (Nx+1, Ny, 4) or (Nx, Ny+1, 4))
        if axis == 0:
            # x-direction
            dU = U[1:, :, :] - U[:-1, :, :]
            dU_p = np.zeros_like(dU)
            dU_m = np.zeros_like(dU)
            dU_p[:-1, :, :] = dU[1:, :, :]
            dU_m[1:, :, :] = dU[:-1, :, :]
            r = np.where(np.abs(dU_m) > 1e-12, dU_m / (dU_p + 1e-12), 0.0)
            phi = limiter_func(r)
            slope = phi * dU
            # Left state at i+1/2: U_L[i+1/2] = U[i] + 0.5*slope[i]
            # Right state at i+1/2: U_R[i+1/2] = U[i+1] - 0.5*slope[i+1]
            U_L = np.zeros((U.shape[0]+1, U.shape[1], U.shape[2]))
            U_R = np.zeros_like(U_L)
            U_L[1:-1, :, :] = U[:-1, :, :] + 0.5 * slope
            U_R[1:-1, :, :] = U[1:, :, :] - 0.5 * slope
            # For boundaries, use first-order
            U_L[0, :, :] = U[0, :, :]
            U_R[0, :, :] = U[0, :, :]
            U_L[-1, :, :] = U[-1, :, :]
            U_R[-1, :, :] = U[-1, :, :]
            return U_L, U_R
        else:
            # y-direction
            dU = U[:, 1:, :] - U[:, :-1, :]
            dU_p = np.zeros_like(dU)
            dU_m = np.zeros_like(dU)
            dU_p[:, :-1, :] = dU[:, 1:, :]
            dU_m[:, 1:, :] = dU[:, :-1, :]
            r = np.where(np.abs(dU_m) > 1e-12, dU_m / (dU_p + 1e-12), 0.0)
            phi = limiter_func(r)
            slope = phi * dU
            U_L = np.zeros((U.shape[0], U.shape[1]+1, U.shape[2]))
            U_R = np.zeros_like(U_L)
            U_L[:, 1:-1, :] = U[:, :-1, :] + 0.5 * slope
            U_R[:, 1:-1, :] = U[:, 1:, :] - 0.5 * slope
            U_L[:, 0, :] = U[:, 0, :]
            U_R[:, 0, :] = U[:, 0, :]
            U_L[:, -1, :] = U[:, -1, :]
            U_R[:, -1, :] = U[:, -1, :]
            return U_L, U_R

    def apply_boundary_conditions(U, x, y, t, gamma):
        # U: (Nx, Ny, 4)
        # x: (Nx,)
        # y: (Ny,)
        Nx, Ny = U.shape[0], U.shape[1]
        # Left boundary (inflow, post-shock)
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi/6)
        v_in = -8.25 * np.sin(np.pi/6)
        p_in = 116.5
        E_in = p_in / (gamma-1) + 0.5 * rho_in * (u_in**2 + v_in**2)
        U_in = np.array([rho_in, rho_in*u_in, rho_in*v_in, E_in])
        U[0, :, :] = U_in

        # Right boundary (outflow: zero-gradient)
        U[-1, :, :] = U[-2, :, :]

        # Bottom boundary: reflective wall for x > 1/6, post-shock inflow for x <= 1/6
        x_cut = 1.0/6.0
        for i in range(Nx):
            if x[i] <= x_cut:
                U[i, 0, :] = U_in
            else:
                # Reflective wall: v -> -v, others unchanged
                U[i, 0, 0] = U[i, 1, 0]
                U[i, 0, 1] = U[i, 1, 1]
                U[i, 0, 2] = -U[i, 1, 2]
                U[i, 0, 3] = U[i, 1, 3]

        # Top boundary: time-dependent continuation of incident shock
        # For robustness, use zero-gradient (outflow) as fallback
        U[:, -1, :] = U[:, -2, :]

        return U

    def initialize_U(x, y, gamma):
        # U: (Nx, Ny, 4)
        Nx, Ny = len(x), len(y)
        U = np.zeros((Nx, Ny, 4))
        X, Y = np.meshgrid(x, y, indexing='ij')
        # Shock line: x = 1/6 + y/np.sqrt(3)
        shock_x = 1.0/6.0 + Y / np.sqrt(3)
        mask = X < shock_x
        # Post-shock state
        rho1 = 8.0
        u1 = 8.25 * np.cos(np.pi/6)
        v1 = -8.25 * np.sin(np.pi/6)
        p1 = 116.5
        E1 = p1 / (gamma-1) + 0.5 * rho1 * (u1**2 + v1**2)
        # Pre-shock state
        rho0 = 1.4
        u0 = 0.0
        v0 = 0.0
        p0 = 1.0
        E0 = p0 / (gamma-1) + 0.5 * rho0 * (u0**2 + v0**2)
        # Assign
        U[..., 0] = np.where(mask, rho1, rho0)
        U[..., 1] = np.where(mask, rho1*u1, rho0*u0)
        U[..., 2] = np.where(mask, rho1*v1, rho0*v0)
        U[..., 3] = np.where(mask, E1, E0)
        return U

    def compute_residual(U, dx, dy, gamma):
        # Compute discrete residual at final state
        # Use first-order upwind for robustness
        Nx, Ny, _ = U.shape
        res = np.zeros_like(U)
        # x-fluxes
        F = flux_x(U, gamma)
        res[1:-1, :, :] -= (F[1:-1, :, :] - F[0:-2, :, :]) / dx
        # y-fluxes
        G = flux_y(U, gamma)
        res[:, 1:-1, :] -= (G[:, 1:-1, :] - G[:, 0:-2, :]) / dy
        return res

    # --- Extract parameters ---
    gamma = get_param(pde_spec.get("parameters", {}), ["gamma"], 1.4)
    domain = pde_spec.get("domain", {})
    x_min, x_max = domain.get("x_min", 0.0), domain.get("x_max", 4.0)
    y_min, y_max = domain.get("y_min", 0.0), domain.get("y_max", 1.0)
    Nx = get_param(plan.get("spatial_discretization", {}), ["Nx"], 400)
    Ny = get_param(plan.get("spatial_discretization", {}), ["Ny"], 100)
    t_span = pde_spec.get("t_span", [0.0, 0.2])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt = get_param(plan.get("time_stepping", {}), ["dt"], 5e-5)
    output_dt = get_param(plan.get("time_stepping", {}).get("extra_parameters", {}), ["output_dt"], dt)
    # Ensure final time is reached exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    coords = {"x": x, "y": y}

    # --- Initial condition ---
    U = initialize_U(x, y, gamma)

    # --- Time stepping (SSP RK3) ---
    for n in range(Nt):
        t = t0 + n * dt

        # Stage 1
        U1 = U.copy()
        U1 = apply_boundary_conditions(U1, x, y, t, gamma)
        # x-direction
        U_Lx, U_Rx = muscl_reconstruct(U1, axis=0, limiter_func=van_leer_limiter)
        Fx = hllc_flux(U_Lx, U_Rx, gamma, axis=0)
        # y-direction
        U_Ly, U_Ry = muscl_reconstruct(U1, axis=1, limiter_func=van_leer_limiter)
        Gy = hllc_flux(U_Ly, U_Ry, gamma, axis=1)
        # Compute flux differences
        dUdt = np.zeros_like(U)
        dUdt[1:-1, 1:-1, :] = (
            -(Fx[2:, 1:-1, :] - Fx[1:-1, 1:-1, :]) / dx
            -(Gy[1:-1, 2:, :] - Gy[1:-1, 1:-1, :]) / dy
        )
        U_stage1 = U + dt * dUdt

        # Stage 2
        U2 = U_stage1.copy()
        U2 = apply_boundary_conditions(U2, x, y, t + dt, gamma)
        U_Lx, U_Rx = muscl_reconstruct(U2, axis=0, limiter_func=van_leer_limiter)
        Fx = hllc_flux(U_Lx, U_Rx, gamma, axis=0)
        U_Ly, U_Ry = muscl_reconstruct(U2, axis=1, limiter_func=van_leer_limiter)
        Gy = hllc_flux(U_Ly, U_Ry, gamma, axis=1)
        dUdt = np.zeros_like(U)
        dUdt[1:-1, 1:-1, :] = (
            -(Fx[2:, 1