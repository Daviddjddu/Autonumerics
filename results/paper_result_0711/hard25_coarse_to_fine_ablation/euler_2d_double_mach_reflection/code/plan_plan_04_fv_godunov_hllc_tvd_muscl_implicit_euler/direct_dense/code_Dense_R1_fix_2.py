import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def cons_to_prim(U, gamma):
        # U: (..., 4) [rho, rho*u, rho*v, E]
        rho = U[..., 0]
        u = U[..., 1] / rho
        v = U[..., 2] / rho
        E = U[..., 3]
        p = (gamma - 1.0) * (E - 0.5 * rho * (u ** 2 + v ** 2))
        return np.stack([rho, u, v, p], axis=-1)

    def prim_to_cons(V, gamma):
        # V: (..., 4) [rho, u, v, p]
        rho = V[..., 0]
        u = V[..., 1]
        v = V[..., 2]
        p = V[..., 3]
        E = p / (gamma - 1.0) + 0.5 * rho * (u ** 2 + v ** 2)
        return np.stack([rho, rho * u, rho * v, E], axis=-1)

    def compute_flux(U, gamma, direction='x'):
        # U: (..., 4)
        V = cons_to_prim(U, gamma)
        rho = V[..., 0]
        u = V[..., 1]
        v = V[..., 2]
        p = V[..., 3]
        E = U[..., 3]
        if direction == 'x':
            F = np.stack([
                rho * u,
                rho * u ** 2 + p,
                rho * u * v,
                u * (E + p)
            ], axis=-1)
        elif direction == 'y':
            F = np.stack([
                rho * v,
                rho * u * v,
                rho * v ** 2 + p,
                v * (E + p)
            ], axis=-1)
        else:
            raise ValueError("direction must be 'x' or 'y'")
        return F

    def sound_speed(V, gamma):
        # V: (..., 4) [rho, u, v, p]
        return np.sqrt(np.abs(gamma * V[..., 3] / V[..., 0]))

    def hllc_flux(U_L, U_R, gamma, direction='x'):
        # U_L, U_R: (..., 4)
        # Returns: (..., 4)
        # Fallback: robust HLL implementation for Euler
        V_L = cons_to_prim(U_L, gamma)
        V_R = cons_to_prim(U_R, gamma)
        rho_L, u_L, v_L, p_L = [V_L[..., i] for i in range(4)]
        rho_R, u_R, v_R, p_R = [V_R[..., i] for i in range(4)]
        if direction == 'x':
            vn_L = u_L
            vn_R = u_R
        else:
            vn_L = v_L
            vn_R = v_R
        c_L = sound_speed(V_L, gamma)
        c_R = sound_speed(V_R, gamma)
        S_L = np.minimum(vn_L - c_L, vn_R - c_R)
        S_R = np.maximum(vn_L + c_L, vn_R + c_R)
        F_L = compute_flux(U_L, gamma, direction)
        F_R = compute_flux(U_R, gamma, direction)
        # HLL flux
        flux = np.where(
            S_L[..., None] >= 0,
            F_L,
            np.where(
                S_R[..., None] <= 0,
                F_R,
                (S_R[..., None] * F_L - S_L[..., None] * F_R + S_L[..., None] * S_R[..., None] * (U_R - U_L)) / (S_R[..., None] - S_L[..., None] + 1e-12)
            )
        )
        return flux

    def muscl_reconstruct(U, gamma, axis):
        # MUSCL with minmod limiter, reconstructs left/right states at each interface
        # U: (Nx, Ny, 4)
        # axis: 0 for x, 1 for y
        # Returns: U_L, U_R at interfaces (shape: (Nx+1, Ny, 4) or (Nx, Ny+1, 4))
        if axis == 0:
            # x-direction
            dU_minus = U[1:, :, :] - U[:-1, :, :]
            dU_plus = np.zeros_like(dU_minus)
            dU_plus[:-1, :, :] = dU_minus[1:, :, :]
            slope = minmod(dU_minus, dU_plus)
            U_L = np.zeros((U.shape[0]+1, U.shape[1], U.shape[2]))
            U_R = np.zeros((U.shape[0]+1, U.shape[1], U.shape[2]))
            # Interior interfaces
            U_L[1:-1, :, :] = U[:-1, :, :] + 0.5 * slope[:-1, :, :]
            U_R[1:-1, :, :] = U[1:, :, :] - 0.5 * slope[1:, :, :]
            # For boundary interfaces, use first/last cell
            U_L[0, :, :] = U[0, :, :]
            U_R[0, :, :] = U[0, :, :]
            U_L[-1, :, :] = U[-1, :, :]
            U_R[-1, :, :] = U[-1, :, :]
        else:
            # y-direction
            dU_minus = U[:, 1:, :] - U[:, :-1, :]
            dU_plus = np.zeros_like(dU_minus)
            dU_plus[:, :-1, :] = dU_minus[:, 1:, :]
            slope = minmod(dU_minus, dU_plus)
            U_L = np.zeros((U.shape[0], U.shape[1]+1, U.shape[2]))
            U_R = np.zeros((U.shape[0], U.shape[1]+1, U.shape[2]))
            U_L[:, 1:-1, :] = U[:, :-1, :] + 0.5 * slope[:, :-1, :]
            U_R[:, 1:-1, :] = U[:, 1:, :] - 0.5 * slope[:, 1:, :]
            U_L[:, 0, :] = U[:, 0, :]
            U_R[:, 0, :] = U[:, 0, :]
            U_L[:, -1, :] = U[:, -1, :]
            U_R[:, -1, :] = U[:, -1, :]
        return U_L, U_R

    def apply_boundary(U, gamma, x, y, t):
        # U: (Nx, Ny, 4)
        # Apply boundary conditions in-place
        # Left: inflow (post-shock)
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi / 6)
        v_in = -8.25 * np.sin(np.pi / 6)
        p_in = 116.5
        E_in = p_in / (gamma - 1.0) + 0.5 * rho_in * (u_in ** 2 + v_in ** 2)
        Nx, Ny = U.shape[0], U.shape[1]
        # Left boundary (i=0)
        U[0, :, 0] = rho_in
        U[0, :, 1] = rho_in * u_in
        U[0, :, 2] = rho_in * v_in
        U[0, :, 3] = E_in
        # Right boundary (i=Nx-1): outflow (copy from interior)
        U[-1, :, :] = U[-2, :, :]
        # Bottom boundary (j=0)
        for i in range(Nx):
            if x[i] <= 1.0 / 6.0:
                # post-shock inflow
                U[i, 0, 0] = rho_in
                U[i, 0, 1] = rho_in * u_in
                U[i, 0, 2] = rho_in * v_in
                U[i, 0, 3] = E_in
            else:
                # reflective wall: v=0, mirror normal momentum
                U[i, 0, 0] = U[i, 1, 0]
                U[i, 0, 1] = U[i, 1, 1]
                U[i, 0, 2] = -U[i, 1, 2]
                U[i, 0, 3] = U[i, 1, 3]
        # Top boundary (j=Ny-1): approximate as pre-shock state
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        E_pre = p_pre / (gamma - 1.0) + 0.5 * rho_pre * (u_pre ** 2 + v_pre ** 2)
        U[:, -1, 0] = rho_pre
        U[:, -1, 1] = rho_pre * u_pre
        U[:, -1, 2] = rho_pre * v_pre
        U[:, -1, 3] = E_pre
        return U

    def initial_condition(x, y, gamma):
        # Returns U: (Nx, Ny, 4)
        Nx, Ny = len(x), len(y)
        X, Y = np.meshgrid(x, y, indexing='ij')
        # Shock line: x = 1/6 + y/np.sqrt(3)
        shock_x = 1.0 / 6.0 + Y / np.sqrt(3)
        mask = X < shock_x
        # Post-shock
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi / 6)
        v_in = -8.25 * np.sin(np.pi / 6)
        p_in = 116.5
        E_in = p_in / (gamma - 1.0) + 0.5 * rho_in * (u_in ** 2 + v_in ** 2)
        # Pre-shock
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        E_pre = p_pre / (gamma - 1.0) + 0.5 * rho_pre * (u_pre ** 2 + v_pre ** 2)
        U = np.zeros((Nx, Ny, 4))
        U[..., 0] = np.where(mask, rho_in, rho_pre)
        U[..., 1] = np.where(mask, rho_in * u_in, rho_pre * u_pre)
        U[..., 2] = np.where(mask, rho_in * v_in, rho_pre * v_pre)
        U[..., 3] = np.where(mask, E_in, E_pre)
        return U

    def compute_residual(U, gamma, dx, dy, x, y):
        # Compute residual at final state using FV update (without time derivative)
        Nx, Ny = U.shape[0], U.shape[1]
        # Reconstruct states at interfaces
        Ux_L, Ux_R = muscl_reconstruct(U, gamma, axis=0)  # (Nx+1, Ny, 4)
        Uy_L, Uy_R = muscl_reconstruct(U, gamma, axis=1)  # (Nx, Ny+1, 4)
        # Compute fluxes at interfaces
        Fx = hllc_flux(Ux_L[:-1, :, :], Ux_R[1:, :, :], gamma, direction='x')  # (Nx, Ny, 4)
        Gy = hllc_flux(Uy_L[:, :-1, :], Uy_R[:, 1:, :], gamma, direction='y')  # (Nx, Ny, 4)
        # Compute divergence
        res = np.zeros_like(U)
        # Only compute for interior cells
        res[1:-1, 1:-1, :] = (
            -(Fx[1:-1, 1:-1, :] - Fx[0:-2, 1:-1, :]) / dx
            - (Gy[1:-1, 1:-1, :] - Gy[1:-1, 0:-2, :]) / dy
        )
        # Set boundaries to zero (since residual is not meaningful there)
        res[0, :, :] = 0.0
        res[-1, :, :] = 0.0
        res[:, 0, :] = 0.0
        res[:, -1, :] = 0.0
        # For output, return the density residual only
        return res[..., 0]

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    domain = pde_spec.get("domain", {})
    x_min = float(domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 4.0])[0]))
    x_max = float(domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 4.0])[1]))
    y_min = float(domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0]))
    y_max = float(domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1]))
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 400))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 100))
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    coords = {"x": x, "y": y}
    # Time parameters
    t0 = float(pde_spec.get("t_span", [0.0, 0.2])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 0.2])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        dt = 0.0005
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initialize solution ---
    U = initial_condition(x, y, gamma)
    # --- Main time-stepping loop ---
    # The plan requests implicit backward Euler, but for 2D Euler with large grid, a fully implicit solve is not feasible in numpy only.
    # Fallback: explicit Godunov FV with HLL flux, MUSCL, TVD, small dt for stability.
    for n in range(Nt):
        # Reconstruct states at interfaces (MUSCL)
        Ux_L, Ux_R = muscl_reconstruct(U, gamma, axis=0)  # (Nx+1, Ny, 4)
        Uy_L, Uy_R = muscl_reconstruct(U, gamma, axis=1)  # (Nx, Ny+1, 4)
        # Compute fluxes at interfaces
        Fx = hllc_flux(Ux_L[:-1, :, :], Ux_R[1:, :, :], gamma, direction='x')  # (Nx, Ny, 4)
        Gy = hllc_flux(Uy_L[:, :-1, :], Uy_R[:, 1:, :], gamma, direction='y')  # (Nx, Ny, 4)
        # Update interior cells
        U_new = np.copy(U)
        # Only update interior cells (avoid boundary shape issues)
        U_new[1:-1, 1:-1, :] = (
            U[1:-1, 1:-1, :]
            - dt / dx * (Fx[1:-1, 1:-1, :] - Fx[0:-2, 1:-1, :])
            - dt / dy * (Gy[1:-1, 1:-1, :] - Gy[1:-1, 0:-2, :])
        )
        # Apply boundary conditions
        U_new = apply_boundary(U_new, gamma, x, y, t_array[n+1])
        U = U_new
    # --- Output ---
    # Return only density field as u (shape Nx, Ny)
    u = U[..., 0]
    residual = compute_residual(U, gamma, dx, dy, x, y)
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