import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def cons_to_prim(U, gamma):
        # U: (..., 4) [rho, rho*u, rho*v, E]
        rho = U[..., 0]
        # Avoid division by zero
        u = np.where(rho > 1e-12, U[..., 1] / rho, 0.0)
        v = np.where(rho > 1e-12, U[..., 2] / rho, 0.0)
        E = U[..., 3]
        p = (gamma - 1.0) * (E - 0.5 * rho * (u ** 2 + v ** 2))
        # Avoid negative/zero pressure
        p = np.where(p > 1e-8, p, 1e-8)
        return rho, u, v, p

    def prim_to_cons(rho, u, v, p, gamma):
        E = p / (gamma - 1.0) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.stack([rho, rho * u, rho * v, E], axis=-1)
        return U

    def flux_F(U, gamma):
        rho, u, v, p = cons_to_prim(U, gamma)
        E = U[..., 3]
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = (E + p) * u
        return F

    def flux_G(U, gamma):
        rho, u, v, p = cons_to_prim(U, gamma)
        E = U[..., 3]
        G = np.empty_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v ** 2 + p
        G[..., 3] = (E + p) * v
        return G

    def sound_speed(rho, p, gamma):
        # Avoid negative/zero p or rho
        p = np.where(p > 1e-8, p, 1e-8)
        rho = np.where(rho > 1e-12, rho, 1e-12)
        return np.sqrt(gamma * p / rho)

    def max_wave_speed(U, gamma):
        rho, u, v, p = cons_to_prim(U, gamma)
        c = sound_speed(rho, p, gamma)
        return np.maximum(np.abs(u) + c, np.abs(v) + c).max()

    def rusanov_flux(U_L, U_R, dir, gamma):
        # U_L, U_R: (..., 4)
        if dir == 'x':
            F_L = flux_F(U_L, gamma)
            F_R = flux_F(U_R, gamma)
            rho_L, u_L, v_L, p_L = cons_to_prim(U_L, gamma)
            rho_R, u_R, v_R, p_R = cons_to_prim(U_R, gamma)
            c_L = sound_speed(rho_L, p_L, gamma)
            c_R = sound_speed(rho_R, p_R, gamma)
            smax = np.maximum(np.abs(u_L) + c_L, np.abs(u_R) + c_R)
        elif dir == 'y':
            F_L = flux_G(U_L, gamma)
            F_R = flux_G(U_R, gamma)
            rho_L, u_L, v_L, p_L = cons_to_prim(U_L, gamma)
            rho_R, u_R, v_R, p_R = cons_to_prim(U_R, gamma)
            c_L = sound_speed(rho_L, p_L, gamma)
            c_R = sound_speed(rho_R, p_R, gamma)
            smax = np.maximum(np.abs(v_L) + c_L, np.abs(v_R) + c_R)
        else:
            raise ValueError("dir must be 'x' or 'y'")
        flux = 0.5 * (F_L + F_R) - 0.5 * smax[..., None] * (U_R - U_L)
        return flux

    def apply_boundary(U, x, y, t, gamma):
        # U: (Nx, Ny, 4)
        Nx, Ny = U.shape[0], U.shape[1]
        # Left boundary (inflow, post-shock)
        rho_ps = 8.0
        u_ps = 8.25 * np.cos(np.pi / 6)
        v_ps = -8.25 * np.sin(np.pi / 6)
        p_ps = 116.5
        U_ps = prim_to_cons(rho_ps, u_ps, v_ps, p_ps, gamma)
        # Pre-shock state
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        U_pre = prim_to_cons(rho_pre, u_pre, v_pre, p_pre, gamma)

        # Left boundary (i=0)
        U[0, :, :] = U_ps

        # Right boundary (i=Nx-1): outflow (zero-gradient)
        U[-1, :, :] = U[-2, :, :]

        # Bottom boundary (j=0)
        for i in range(Nx):
            if x[i] <= 1.0 / 6.0:
                U[i, 0, :] = U_ps
            else:
                # Reflective wall: u->u, v->-v
                U[i, 0, 0] = U[i, 1, 0]  # rho
                U[i, 0, 1] = U[i, 1, 1]  # rho*u
                U[i, 0, 2] = -U[i, 1, 2]  # rho*v
                U[i, 0, 3] = U[i, 1, 3]  # E

        # Top boundary (j=Ny-1): approximate as pre-shock state
        U[:, -1, :] = U_pre

        return U

    def initial_condition(x, y, gamma):
        Nx, Ny = len(x), len(y)
        X, Y = np.meshgrid(x, y, indexing='ij')
        shock_x = 1.0 / 6.0 + Y / np.sqrt(3)
        mask = X < shock_x
        # Pre-shock
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        # Post-shock
        rho_ps = 8.0
        u_ps = 8.25 * np.cos(np.pi / 6)
        v_ps = -8.25 * np.sin(np.pi / 6)
        p_ps = 116.5

        rho = np.where(mask, rho_ps, rho_pre)
        u = np.where(mask, u_ps, u_pre)
        v = np.where(mask, v_ps, v_pre)
        p = np.where(mask, p_ps, p_pre)
        E = p / (gamma - 1.0) + 0.5 * rho * (u ** 2 + v ** 2)
        U0 = np.stack([rho, rho * u, rho * v, E], axis=-1)
        return U0

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    domain = pde_spec.get("domain", {})
    x_min = float(domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 4.0])[0]))
    x_max = float(domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 4.0])[1]))
    y_min = float(domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0]))
    y_max = float(domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1]))

    # Grid sizes
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 400))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 100))
    # Coordinates (cell centers)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # Time stepping
    t0 = float(pde_spec.get("t_span", [0.0, 0.2])[0])
    t_final = float(pde_spec.get("t_span", [0.0, 0.2])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL = float(plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.5))
    dt = float(dt_plan) if dt_plan is not None else 1e-4

    # --- CFL check and dt reduction for stability ---
    U0 = initial_condition(x, y, gamma)
    max_speed = max_wave_speed(U0, gamma)
    dt_cfl = CFL * min(dx, dy) / (max_speed + 1e-12)
    # Use a safety factor to avoid instability
    dt = min(dt, 0.5 * dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initialize solution ---
    U = U0.copy()  # shape (Nx, Ny, 4)

    # --- Main time-stepping loop (SSP RK3) ---
    for n in range(Nt):
        t = t_array[n]

        # Stage 1
        rhs1 = rhs(U, dx, dy, gamma, x, y, t)
        U1 = U + dt * rhs1
        U1 = apply_boundary(U1, x, y, t + dt, gamma)

        # Stage 2
        rhs2 = rhs(U1, dx, dy, gamma, x, y, t + dt)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)
        U2 = apply_boundary(U2, x, y, t + 0.5 * dt, gamma)

        # Stage 3
        rhs3 = rhs(U2, dx, dy, gamma, x, y, t + 0.5 * dt)
        U_new = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs3)
        U_new = apply_boundary(U_new, x, y, t + dt, gamma)

        # Prevent negative densities/pressures (robustness)
        rho, u_, v_, p_ = cons_to_prim(U_new, gamma)
        rho = np.where(rho > 1e-8, rho, 1e-8)
        p_ = np.where(p_ > 1e-8, p_, 1e-8)
        U_new = prim_to_cons(rho, u_, v_, p_, gamma)

        U = U_new

    # --- Output: final state ---
    u = U.copy()  # shape (Nx, Ny, 4)
    coords = {"x": x, "y": y}
    t_out = np.array([t_final])

    # --- Residual computation ---
    residual = compute_residual(U, dx, dy, gamma, x, y, t_final)

    # --- Sanitize and check ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }

# --- Helper functions for time stepping and residual ---

def rhs(U, dx, dy, gamma, x, y, t):
    Nx, Ny = U.shape[0], U.shape[1]
    flux_x = np.zeros_like(U)
    flux_y = np.zeros_like(U)
    # x-direction fluxes
    U_L = U[:-1, :, :]
    U_R = U[1:, :, :]
    flux_x_faces = rusanov_flux(U_L, U_R, 'x', gamma)  # (Nx-1, Ny, 4)
    # y-direction fluxes
    U_D = U[:, :-1, :]
    U_U = U[:, 1:, :]
    flux_y_faces = rusanov_flux(U_D, U_U, 'y', gamma)  # (Nx, Ny-1, 4)

    # Compute divergence
    # x-direction
    flux_x[1:-1, :, :] = (flux_x_faces[1:, :, :] - flux_x_faces[:-1, :, :]) / dx
    flux_x[0, :, :] = 0.0
    flux_x[-1, :, :] = 0.0
    # y-direction
    flux_y[:, 1:-1, :] = (flux_y_faces[:, 1:, :] - flux_y_faces[:, :-1, :]) / dy
    flux_y[:, 0, :] = 0.0
    flux_y[:, -1, :] = 0.0

    rhs_val = - (flux_x + flux_y)
    return rhs_val

def compute_residual(U, dx, dy, gamma, x, y, t):
    Nx, Ny = U.shape[0], U.shape[1]
    flux_x = np.zeros_like(U)
    flux_y = np.zeros_like(U)
    # x-direction fluxes
    U_L = U[:-1, :, :]
    U_R = U[1:, :, :]
    flux_x_faces = rusanov_flux(U_L, U_R, 'x', gamma)  # (Nx-1, Ny, 4)
    # y-direction fluxes
    U_D = U[:, :-1, :]
    U_U = U[:, 1:, :]
    flux_y_faces = rusanov_flux(U_D, U_U, 'y', gamma)  # (Nx, Ny-1, 4)

    # Compute divergence
    # x-direction
    flux_x[1:-1, :, :] = (flux_x_faces[1:, :, :] - flux_x_faces[:-1, :, :]) / dx
    flux_x[0, :, :] = 0.0
    flux_x[-1, :, :] = 0.0
    # y-direction
    flux_y[:, 1:-1, :] = (flux_y_faces[:, 1:, :] - flux_y_faces[:, :-1, :]) / dy
    flux_y[:, 0, :] = 0.0
    flux_y[:, -1, :] = 0.0

    residual = flux_x + flux_y
    return residual

def cons_to_prim(U, gamma):
    rho = U[..., 0]
    u = np.where(rho > 1e-12, U[..., 1] / rho, 0.0)
    v = np.where(rho > 1e-12, U[..., 2] / rho, 0.0)
    E = U[..., 3]
    p = (gamma - 1.0) * (E - 0.5 * rho * (u ** 2 + v ** 2))
    p = np.where(p > 1e-8, p, 1e-8)
    return rho, u, v, p

def prim_to_cons(rho, u, v, p, gamma):
    E = p / (gamma - 1.0) + 0.5 * rho * (u ** 2 + v ** 2)
    U = np.stack([rho, rho * u, rho * v, E], axis=-1)
    return U

def flux_F(U, gamma):
    rho, u, v, p = cons_to_prim(U, gamma)
    E = U[..., 3]
    F = np.empty_like(U)
    F[..., 0] = rho * u
    F[..., 1] = rho * u ** 2 + p
    F[..., 2] = rho * u * v
    F[..., 3] = (E + p) * u
    return F

def flux_G(U, gamma):
    rho, u, v, p = cons_to_prim(U, gamma)
    E = U[..., 3]
    G = np.empty_like(U)
    G[..., 0] = rho * v
    G[..., 1] = rho * u * v
    G[..., 2] = rho * v ** 2 + p
    G[..., 3] = (E + p) * v
    return G

def sound_speed(rho, p, gamma):
    p = np.where(p > 1e-8, p, 1e-8)
    rho = np.where(rho > 1e-12, rho, 1e-12)
    return np.sqrt(gamma * p / rho)

def rusanov_flux(U_L, U_R, dir, gamma):
    if dir == 'x':
        F_L = flux_F(U_L, gamma)
        F_R = flux_F(U_R, gamma)
        rho_L, u_L, v_L, p_L = cons_to_prim(U_L, gamma)
        rho_R, u_R, v_R, p_R = cons_to_prim(U_R, gamma)
        c_L = sound_speed(rho_L, p_L, gamma)
        c_R = sound_speed(rho_R, p_R, gamma)
        smax = np.maximum(np.abs(u_L) + c_L, np.abs(u_R) + c_R)
    elif dir == 'y':
        F_L = flux_G(U_L, gamma)
        F_R = flux_G(U_R, gamma)
        rho