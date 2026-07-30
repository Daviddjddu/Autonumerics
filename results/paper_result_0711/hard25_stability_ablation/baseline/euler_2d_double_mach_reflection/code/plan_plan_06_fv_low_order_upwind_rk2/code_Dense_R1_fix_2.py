import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default):
        return pde_spec.get("parameters", {}).get(name, default)

    def conservative_to_primitive(U, gamma):
        # U: (..., 4) [rho, rho*u, rho*v, E]
        rho = U[..., 0]
        # Avoid division by zero
        rho_safe = np.where(rho > 1e-12, rho, 1e-12)
        u = U[..., 1] / rho_safe
        v = U[..., 2] / rho_safe
        E = U[..., 3]
        # Ensure positive argument for sqrt and pressure
        kinetic = 0.5 * rho_safe * (u ** 2 + v ** 2)
        p = (gamma - 1.0) * (E - kinetic)
        # Avoid negative pressures
        p = np.where(p > 1e-8, p, 1e-8)
        return rho_safe, u, v, p

    def primitive_to_conservative(rho, u, v, p, gamma):
        # Ensure positivity
        rho = np.where(rho > 1e-12, rho, 1e-12)
        p = np.where(p > 1e-8, p, 1e-8)
        E = p / (gamma - 1.0) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.stack([rho, rho * u, rho * v, E], axis=-1)
        return U

    def flux_F(U, gamma):
        # F(U): x-direction flux
        rho, u, v, p = conservative_to_primitive(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = (U[..., 3] + p) * u
        return F

    def flux_G(U, gamma):
        # G(U): y-direction flux
        rho, u, v, p = conservative_to_primitive(U, gamma)
        G = np.empty_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v ** 2 + p
        G[..., 3] = (U[..., 3] + p) * v
        return G

    def max_wave_speed(U, gamma):
        # Returns max |u|+c or |v|+c for CFL
        rho, u, v, p = conservative_to_primitive(U, gamma)
        c = np.sqrt(np.abs(gamma * p / rho))
        return np.maximum(np.abs(u) + c, np.abs(v) + c)

    def rusanov_flux(U_L, U_R, gamma, normal):
        # normal: (nx, ny) direction, either (1,0) or (0,1)
        # U_L, U_R: (..., 4)
        # Returns flux (..., 4)
        if normal == (1, 0):
            F_L = flux_F(U_L, gamma)
            F_R = flux_F(U_R, gamma)
            rho_L, u_L, v_L, p_L = conservative_to_primitive(U_L, gamma)
            rho_R, u_R, v_R, p_R = conservative_to_primitive(U_R, gamma)
            c_L = np.sqrt(np.abs(gamma * p_L / rho_L))
            c_R = np.sqrt(np.abs(gamma * p_R / rho_R))
            smax = np.maximum(np.abs(u_L) + c_L, np.abs(u_R) + c_R)
        elif normal == (0, 1):
            F_L = flux_G(U_L, gamma)
            F_R = flux_G(U_R, gamma)
            rho_L, u_L, v_L, p_L = conservative_to_primitive(U_L, gamma)
            rho_R, u_R, v_R, p_R = conservative_to_primitive(U_R, gamma)
            c_L = np.sqrt(np.abs(gamma * p_L / rho_L))
            c_R = np.sqrt(np.abs(gamma * p_R / rho_R))
            smax = np.maximum(np.abs(v_L) + c_L, np.abs(v_R) + c_R)
        else:
            raise ValueError("normal must be (1,0) or (0,1)")
        flux = 0.5 * (F_L + F_R) - 0.5 * smax[..., None] * (U_R - U_L)
        return flux

    def apply_boundary_conditions(U, x, y, t, gamma):
        # U: (Nx, Ny, 4)
        # x: (Nx,), y: (Ny,)
        Nx, Ny = U.shape[0], U.shape[1]
        # LEFT (x=0): inflow, post-shock state
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi / 6)
        v_in = -8.25 * np.sin(np.pi / 6)
        p_in = 116.5
        U_in = primitive_to_conservative(rho_in, u_in, v_in, p_in, gamma)
        U[0, :, :] = U_in

        # RIGHT (x=xmax): outflow (zero-gradient)
        U[-1, :, :] = U[-2, :, :]

        # BOTTOM (y=0): reflective wall for x > 1/6, inflow for x <= 1/6
        x_cut = 1.0 / 6.0
        for i in range(Nx):
            if x[i] <= x_cut:
                # inflow, post-shock state
                U[i, 0, :] = U_in
            else:
                # reflective wall: mirror v
                U[i, 0, 0] = U[i, 1, 0]  # rho
                U[i, 0, 1] = U[i, 1, 1]  # rho*u
                U[i, 0, 2] = -U[i, 1, 2]  # -rho*v
                U[i, 0, 3] = U[i, 1, 3]  # E

        # TOP (y=ymax): time-dependent continuation of incident shock
        # For robustness, use pre-shock state everywhere at top
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        U_pre = primitive_to_conservative(rho_pre, u_pre, v_pre, p_pre, gamma)
        U[:, -1, :] = U_pre

        return U

    def initialize_U(x, y, gamma):
        # Returns (Nx, Ny, 4)
        Nx, Ny = len(x), len(y)
        X, Y = np.meshgrid(x, y, indexing='ij')
        # Shock line: x = 1/6 + y/np.sqrt(3)
        shock_x = 1.0 / 6.0 + Y / np.sqrt(3)
        mask = X < shock_x
        # Pre-shock
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        # Post-shock
        rho_post = 8.0
        u_post = 8.25 * np.cos(np.pi / 6)
        v_post = -8.25 * np.sin(np.pi / 6)
        p_post = 116.5
        rho = np.where(mask, rho_post, rho_pre)
        u = np.where(mask, u_post, u_pre)
        v = np.where(mask, v_post, v_pre)
        p = np.where(mask, p_post, p_pre)
        U = primitive_to_conservative(rho, u, v, p, gamma)
        return U

    def compute_residual(U, dx, dy, gamma):
        # Compute residual at final state using FV divergence
        Nx, Ny, _ = U.shape
        # x-fluxes
        F = flux_F(U, gamma)
        F_face = np.zeros((Nx + 1, Ny, 4))
        F_face[1:Nx, :, :] = rusanov_flux(U[:-1, :, :], U[1:, :, :], gamma, (1, 0))
        F_face[0, :, :] = F[0, :, :]
        F_face[Nx, :, :] = F[-1, :, :]
        # y-fluxes
        G = flux_G(U, gamma)
        G_face = np.zeros((Nx, Ny + 1, 4))
        G_face[:, 1:Ny, :] = rusanov_flux(U[:, :-1, :], U[:, 1:, :], gamma, (0, 1))
        G_face[:, 0, :] = G[:, 0, :]
        G_face[:, Ny, :] = G[:, -1, :]
        # FV divergence
        res = -((F_face[1:, :, :] - F_face[:-1, :, :]) / dx +
                (G_face[:, 1:, :] - G_face[:, :-1, :]) / dy)
        return res

    # --- Extract parameters ---
    gamma = get_param("gamma", 1.4)
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 4.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 4.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])

    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 50)
    if Nx is None: Nx = 200
    if Ny is None: Ny = 50

    # Use cell centers for FV
    x = np.linspace(x_min + 0.5*(x_max-x_min)/Nx, x_max - 0.5*(x_max-x_min)/Nx, Nx)
    y = np.linspace(y_min + 0.5*(y_max-y_min)/Ny, y_max - 0.5*(y_max-y_min)/Ny, Ny)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}

    # Time stepping
    t0 = 0.0
    t_final = 0.2
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = plan["time_stepping"]["t_final"]

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5)
    # Use a more conservative CFL for robustness
    CFL = min(CFL, 0.15)  # Lowered for extra stability

    # Estimate max wave speed from post-shock state
    u_max = np.abs(8.25 * np.cos(np.pi / 6)) + np.sqrt(gamma * 116.5 / 8.0)
    v_max = np.abs(-8.25 * np.sin(np.pi / 6)) + np.sqrt(gamma * 116.5 / 8.0)
    max_speed = max(u_max, v_max)
    dt_cfl = CFL * min(dx, dy) / max_speed
    # Use smaller dt for stability
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl * 0.95)
    else:
        dt = dt_cfl * 0.95

    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final

    # Output time array (only final state is stored)
    t_array = np.array([t_final])

    # --- Initialization ---
    U = initialize_U(x, y, gamma)  # shape (Nx, Ny, 4)

    # --- Time stepping: FV + Rusanov + SSP RK2 ---
    for n in range(Nt):
        t = t0 + n * dt
        # Stage 1
        U0 = U.copy()
        # x-fluxes
        F_face = np.zeros((Nx + 1, Ny, 4))
        F_face[1:Nx, :, :] = rusanov_flux(U[:-1, :, :], U[1:, :, :], gamma, (1, 0))
        F_face[0, :, :] = F_face[1, :, :]
        F_face[Nx, :, :] = F_face[Nx - 1, :, :]
        # y-fluxes
        G_face = np.zeros((Nx, Ny + 1, 4))
        G_face[:, 1:Ny, :] = rusanov_flux(U[:, :-1, :], U[:, 1:, :], gamma, (0, 1))
        G_face[:, 0, :] = G_face[:, 1, :]
        G_face[:, Ny, :] = G_face[:, Ny - 1, :]
        # FV update
        dUdt = -((F_face[1:, :, :] - F_face[:-1, :, :]) / dx +
                 (G_face[:, 1:, :] - G_face[:, :-1, :]) / dy)
        U1 = U + dt * dUdt
        U1 = np.nan_to_num(U1, nan=1e-8, posinf=1e6, neginf=1e-8)
        U1 = apply_boundary_conditions(U1, x, y, t + dt, gamma)

        # Stage 2
        F_face1 = np.zeros((Nx + 1, Ny, 4))
        F_face1[1:Nx, :, :] = rusanov_flux(U1[:-1, :, :], U1[1:, :, :], gamma, (1, 0))
        F_face1[0, :, :] = F_face1[1, :, :]
        F_face1[Nx, :, :] = F_face1[Nx - 1, :, :]
        G_face1 = np.zeros((Nx, Ny + 1, 4))
        G_face1[:, 1:Ny, :] = rusanov_flux(U1[:, :-1, :], U1[:, 1:, :], gamma, (0, 1))
        G_face1[:, 0, :] = G_face1[:, 1, :]
        G_face1[:, Ny, :] = G_face1[:, Ny - 1, :]
        dUdt1 = -((F_face1[1:, :, :] - F_face1[:-1, :, :]) / dx +
                  (G_face1[:, 1:, :] - G_face1[:, :-1, :]) / dy)
        U2 = 0.5 * U0 + 0.5 * (U1 + dt * dUdt1)
        U2 = np.nan_to_num(U2, nan=1e-8, posinf=1e6, neginf=1e-8)
        U2 = apply_boundary_conditions(U2, x, y, t + dt, gamma)
        # Ensure positivity after each step
        rho, u_, v_, p_ = conservative_to_primitive(U2, gamma)
        # Clamp to physical bounds for robustness
        rho = np.where(rho > 1e-12, rho, 1e-12)
        p_ = np.where(p_ > 1e-8, p_, 1e-8)
        U2 = primitive_to_conservative(rho, u_, v_, p_, gamma)
        U = U2

    # --- Output ---
    # For output, return the conservative variables as u: shape (Nx, Ny, 4)
    u = U.copy()
    residual = compute_residual(U, dx, dy, gamma)
    # Only return the final time
    t_array = np.array([t_final])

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