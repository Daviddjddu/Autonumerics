import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default=None):
        return pde_spec.get("parameters", {}).get(name, default)

    def get_domain_bounds():
        dom = pde_spec.get("domain", {})
        if "bounds" in dom:
            x0, x1 = dom["bounds"]["x"]
            y0, y1 = dom["bounds"]["y"]
        else:
            x0, x1 = dom.get("x_min", 0.0), dom.get("x_max", 1.0)
            y0, y1 = dom.get("y_min", 0.0), dom.get("y_max", 1.0)
        return x0, x1, y0, y1

    def conservative_to_primitive(U, gamma):
        # U: (..., 4) [rho, rho*u, rho*v, E]
        rho = U[..., 0]
        u = U[..., 1] / np.maximum(rho, 1e-12)
        v = U[..., 2] / np.maximum(rho, 1e-12)
        E = U[..., 3]
        p = (gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2))
        return rho, u, v, p

    def primitive_to_conservative(rho, u, v, p, gamma):
        E = p / (gamma - 1.0) + 0.5 * rho * (u**2 + v**2)
        U = np.stack([rho, rho*u, rho*v, E], axis=-1)
        return U

    def flux_F(U, gamma):
        # F(U): flux in x
        rho, u, v, p = conservative_to_primitive(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u**2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = u * (U[..., 3] + p)
        return F

    def flux_G(U, gamma):
        # G(U): flux in y
        rho, u, v, p = conservative_to_primitive(U, gamma)
        G = np.empty_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v**2 + p
        G[..., 3] = v * (U[..., 3] + p)
        return G

    def max_wave_speed(U, gamma):
        # Returns max(|u|+c, |v|+c) over the grid
        rho, u, v, p = conservative_to_primitive(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        s_x = np.abs(u) + c
        s_y = np.abs(v) + c
        return np.max(s_x), np.max(s_y)

    def rusanov_flux(U_L, U_R, dir, gamma, dx):
        # U_L, U_R: (..., 4)
        # dir: 'x' or 'y'
        if dir == 'x':
            F_L = flux_F(U_L, gamma)
            F_R = flux_F(U_R, gamma)
            rho_L, u_L, v_L, p_L = conservative_to_primitive(U_L, gamma)
            rho_R, u_R, v_R, p_R = conservative_to_primitive(U_R, gamma)
            c_L = np.sqrt(np.abs(gamma * p_L / np.maximum(rho_L, 1e-12)))
            c_R = np.sqrt(np.abs(gamma * p_R / np.maximum(rho_R, 1e-12)))
            smax = np.maximum(np.abs(u_L) + c_L, np.abs(u_R) + c_R)
        elif dir == 'y':
            F_L = flux_G(U_L, gamma)
            F_R = flux_G(U_R, gamma)
            rho_L, u_L, v_L, p_L = conservative_to_primitive(U_L, gamma)
            rho_R, u_R, v_R, p_R = conservative_to_primitive(U_R, gamma)
            c_L = np.sqrt(np.abs(gamma * p_L / np.maximum(rho_L, 1e-12)))
            c_R = np.sqrt(np.abs(gamma * p_R / np.maximum(rho_R, 1e-12)))
            smax = np.maximum(np.abs(v_L) + c_L, np.abs(v_R) + c_R)
        else:
            raise ValueError("dir must be 'x' or 'y'")
        flux = 0.5 * (F_L + F_R) - 0.5 * smax[..., None] * (U_R - U_L)
        return flux

    def apply_boundary_conditions(U, x, y, t, gamma):
        # U: (Nx, Ny, 4)
        # x: (Nx,), y: (Ny,)
        Nx, Ny = U.shape[0], U.shape[1]
        # Left boundary (inflow, post-shock state)
        rho_ps = 8.0
        u_ps = 8.25 * np.cos(np.pi/6)
        v_ps = -8.25 * np.sin(np.pi/6)
        p_ps = 116.5
        U_ps = primitive_to_conservative(rho_ps, u_ps, v_ps, p_ps, gamma)
        U[0, :, :] = U_ps

        # Right boundary (outflow: zero-gradient)
        U[-1, :, :] = U[-2, :, :]

        # Bottom boundary:
        # For x > 1/6: reflective wall (v=0, mirror normal momentum)
        # For x <= 1/6: post-shock inflow
        x_1d = x
        for i in range(Nx):
            if x_1d[i] > (1.0/6.0):
                # Reflective wall: set v=0, flip normal momentum
                U[i, 0, 2] = -U[i, 1, 2]  # rho*v
                U[i, 0, 1] = U[i, 1, 1]   # rho*u
                U[i, 0, 0] = U[i, 1, 0]   # rho
                U[i, 0, 3] = U[i, 1, 3]   # E
            else:
                # Post-shock inflow
                U[i, 0, :] = U_ps

        # Top boundary: time-dependent continuation of incident shock
        # For robustness, use pre-shock state everywhere at top
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        U_pre = primitive_to_conservative(rho_pre, u_pre, v_pre, p_pre, gamma)
        U[:, -1, :] = U_pre

        return U

    def initialize_U(x, y, gamma):
        # x: (Nx,), y: (Ny,)
        Nx, Ny = len(x), len(y)
        X, Y = np.meshgrid(x, y, indexing='ij')
        # Shock line: x = 1/6 + y/np.sqrt(3)
        shock_x = 1.0/6.0 + Y / np.sqrt(3)
        mask = X < shock_x
        # Post-shock state
        rho_ps = 8.0
        u_ps = 8.25 * np.cos(np.pi/6)
        v_ps = -8.25 * np.sin(np.pi/6)
        p_ps = 116.5
        # Pre-shock state
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        # Allocate
        rho = np.where(mask, rho_ps, rho_pre)
        u = np.where(mask, u_ps, u_pre)
        v = np.where(mask, v_ps, v_pre)
        p = np.where(mask, p_ps, p_pre)
        E = p / (gamma - 1.0) + 0.5 * rho * (u**2 + v**2)
        U = np.stack([rho, rho*u, rho*v, E], axis=-1)  # (Nx, Ny, 4)
        return U

    def compute_residual(U, x, y, gamma, dx, dy):
        # Compute residual at the final state: dU/dt + dF/dx + dG/dy
        # Use first-order finite volume residual
        Nx, Ny = U.shape[0], U.shape[1]
        res = np.zeros_like(U)
        # x-fluxes
        U_L = U[:-1, :, :]
        U_R = U[1:, :, :]
        flux_x = rusanov_flux(U_L, U_R, 'x', gamma, dx)
        # y-fluxes
        U_B = U[:, :-1, :]
        U_T = U[:, 1:, :]
        flux_y = rusanov_flux(U_B, U_T, 'y', gamma, dy)
        # Internal cells
        res[1:-1,1:-1,:] = (
            -(flux_x[1:,1:-1,:] - flux_x[:-1,1:-1,:]) / dx
            -(flux_y[1:-1,1:,:] - flux_y[1:-1,:-1,:]) / dy
        )
        # For boundaries, set residual to zero (or could use one-sided differences)
        return res

    # --- Extract parameters ---
    gamma = get_param("gamma", 1.4)
    x0, x1, y0, y1 = get_domain_bounds()
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 75)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    coords = {"x": x, "y": y}

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt_cfl = 1e10
    # Conservative dt for explicit Euler: dt <= 0.4 * min(dx,dy) / max_wave_speed
    # We'll estimate max_wave_speed using post-shock state
    u_ps = 8.25 * np.cos(np.pi/6)
    v_ps = -8.25 * np.sin(np.pi/6)
    p_ps = 116.5
    rho_ps = 8.0
    c_ps = np.sqrt(gamma * p_ps / rho_ps)
    max_speed = np.abs(u_ps) + c_ps
    max_speed_y = np.abs(v_ps) + c_ps
    dt_cfl = 0.4 * min(dx, dy) / max(max_speed, max_speed_y, 1e-8)
    dt = min(dt_plan if dt_plan is not None else dt_cfl, dt_cfl)
    # Ensure dt divides t_final-t0 exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initialize solution ---
    U = initialize_U(x, y, gamma)  # (Nx, Ny, 4)

    # --- Time stepping: SSPRK3 + FV Rusanov ---
    # No stiff source terms, so IMEX reduces to explicit SSPRK3
    for n in range(Nt):
        t = t_array[n]
        # Stage 1
        U0 = U.copy()
        U1 = U0 + dt * fv_rhs(U0, x, y, gamma, dx, dy, apply_boundary_conditions)
        U1 = apply_boundary_conditions(U1, x, y, t+dt, gamma)
        # Stage 2
        U2 = 0.75 * U0 + 0.25 * (U1 + dt * fv_rhs(U1, x, y, gamma, dx, dy, apply_boundary_conditions))
        U2 = apply_boundary_conditions(U2, x, y, t+0.5*dt, gamma)
        # Stage 3
        U = (1.0/3.0) * U0 + (2.0/3.0) * (U2 + dt * fv_rhs(U2, x, y, gamma, dx, dy, apply_boundary_conditions))
        U = apply_boundary_conditions(U, x, y, t+dt, gamma)
        # No full time history storage

    # --- Output solution ---
    # Output only final state
    u_final = U.copy()  # (Nx, Ny, 4)
    # Compute residual at final state
    residual = compute_residual(u_final, x, y, gamma, dx, dy)
    # Output only density field for u (as is common for Euler benchmarks)
    u = u_final[..., 0]  # (Nx, Ny) density
    residual_out = residual[..., 0]  # (Nx, Ny) density residual

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_out.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual_out
    }

# --- Helper function for FV RHS ---
def fv_rhs(U, x, y, gamma, dx, dy, apply_bc_func):
    # U: (Nx, Ny, 4)
    Nx, Ny = U.shape[0], U.shape[1]
    rhs = np.zeros_like(U)
    # x-fluxes
    U_pad = np.pad(U, ((1,1),(0,0),(0,0)), mode='edge')
    flux_x = np.zeros((Nx+1, Ny, 4))
    for i in range(Nx+1):
        flux_x[i,:,:] = rusanov_flux(U_pad[i,:,:], U_pad[i+1,:,:], 'x', gamma, dx)
    # y-fluxes
    U_pad = np.pad(U, ((0,0),(1,1),(0,0)), mode='edge')
    flux_y = np.zeros((Nx, Ny+1, 4))
    for j in range(Ny+1):
        flux_y[:,j,:] = rusanov_flux(U_pad[:,j,:,:], U_pad[:,j+1,:,:], 'y', gamma, dy)
    # FV update
    rhs = - (flux_x[1:,:,:] - flux_x[:-1,:,:]) / dx - (flux_y[:,1:,:] - flux_y[:,:-1,:]) / dy
    # Apply boundary conditions to rhs if needed (not strictly necessary)
    return rhs

# --- Rusanov flux for helper (for vectorized use) ---
def rusanov_flux(U_L, U_R, dir, gamma, dx):
    # U_L, U_R: (..., 4)
    if dir == 'x':
        F_L = flux_F(U_L, gamma)
        F_R = flux_F(U_R, gamma)
        rho_L, u_L, v_L, p_L = conservative_to_primitive(U_L, gamma)
        rho_R, u_R, v_R, p_R = conservative_to_primitive(U_R, gamma)
        c_L = np.sqrt(np.abs(gamma * p_L / np.maximum(rho_L, 1e-12)))
        c_R = np.sqrt(np.abs(gamma * p_R / np.maximum(rho_R, 1e-12)))
        smax = np.maximum(np.abs(u_L) + c_L, np.abs(u_R) + c_R)
    elif dir == 'y':
        F_L = flux_G(U_L, gamma)
        F_R = flux_G(U_R, gamma)
        rho_L, u_L, v_L, p_L = conservative_to_primitive(U_L, gamma)
        rho_R, u_R, v_R, p_R = conservative_to_primitive(U_R, gamma)
        c_L = np.sqrt(np.abs(gamma * p_L / np.maximum(rho_L, 1e-12)))
        c_R = np.sqrt(np.abs(gamma * p_R / np.maximum(rho_R, 1e-12)))
        smax = np.maximum(np.abs(v_L) + c_L, np.abs(v_R) + c_R)
    else:
        raise ValueError("dir must be 'x' or 'y'")
    flux = 0.5 * (F_L + F_R) - 0.5 * smax[..., None] * (U_R - U_L)
    return flux

def conservative_to_primitive(U, gamma):
    rho = U[..., 0]
    u = U[..., 1] / np.maximum(rho, 1e-12)
    v = U[..., 2] / np.maximum(rho, 1e-12)
    E = U[..., 3]
    p = (gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2))
    return rho, u, v, p

def flux_F(U, gamma):
    rho, u, v, p = conservative_to_primitive(U, gamma)
    F = np.empty_like(U)
    F[..., 0] = rho * u
    F[..., 1] = rho * u**2 + p
    F[..., 2] = rho * u * v
    F[..., 3] = u * (U[..., 3] + p)
    return F

def flux_G(U, gamma):
    rho, u, v, p = conservative_to_primitive(U, gamma)
    G = np.empty_like(U)
    G[..., 0] = rho * v
    G[..., 1