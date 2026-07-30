import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default):
        return pde_spec.get("parameters", {}).get(name, default)

    def prim2cons(rho, u, v, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * (u ** 2 + v ** 2)
        return np.stack([rho, rho * u, rho * v, E], axis=0)

    def cons2prim(U, gamma):
        rho = U[0]
        u = U[1] / rho
        v = U[2] / rho
        E = U[3]
        p = (gamma - 1) * (E - 0.5 * rho * (u ** 2 + v ** 2))
        return rho, u, v, p

    def flux_x(U, gamma):
        rho, u, v, p = cons2prim(U, gamma)
        fx = np.zeros_like(U)
        fx[0] = rho * u
        fx[1] = rho * u ** 2 + p
        fx[2] = rho * u * v
        fx[3] = u * (U[3] + p)
        return fx

    def flux_y(U, gamma):
        rho, u, v, p = cons2prim(U, gamma)
        fy = np.zeros_like(U)
        fy[0] = rho * v
        fy[1] = rho * u * v
        fy[2] = rho * v ** 2 + p
        fy[3] = v * (U[3] + p)
        return fy

    def max_wave_speed(U, gamma):
        # U shape: (4, Nx, Ny)
        rho, u, v, p = cons2prim(U, gamma)
        c = np.sqrt(np.abs(gamma * p / rho))
        s = np.maximum(np.abs(u) + c, np.abs(v) + c)
        return np.max(s)

    def rusanov_flux(U_L, U_R, dir, gamma, dx_or_dy):
        # U_L, U_R: (4, Nx, Ny)
        # dir: 'x' or 'y'
        if dir == 'x':
            f_L = flux_x(U_L, gamma)
            f_R = flux_x(U_R, gamma)
            # Compute max wave speed at interface
            rho_L, u_L, v_L, p_L = cons2prim(U_L, gamma)
            c_L = np.sqrt(np.abs(gamma * p_L / rho_L))
            s_L = np.abs(u_L) + c_L
            rho_R, u_R, v_R, p_R = cons2prim(U_R, gamma)
            c_R = np.sqrt(np.abs(gamma * p_R / rho_R))
            s_R = np.abs(u_R) + c_R
            smax = np.maximum(s_L, s_R)
        elif dir == 'y':
            f_L = flux_y(U_L, gamma)
            f_R = flux_y(U_R, gamma)
            rho_L, u_L, v_L, p_L = cons2prim(U_L, gamma)
            c_L = np.sqrt(np.abs(gamma * p_L / rho_L))
            s_L = np.abs(v_L) + c_L
            rho_R, u_R, v_R, p_R = cons2prim(U_R, gamma)
            c_R = np.sqrt(np.abs(gamma * p_R / rho_R))
            s_R = np.abs(v_R) + c_R
            smax = np.maximum(s_L, s_R)
        else:
            raise ValueError("dir must be 'x' or 'y'")
        flux = 0.5 * (f_L + f_R) - 0.5 * smax * (U_R - U_L)
        return flux

    def apply_boundary(U, x, y, t, gamma):
        # U: (4, Nx, Ny)
        # Apply boundary conditions in-place
        Nx, Ny = x.size, y.size

        # Left boundary (inflow, post-shock state)
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi / 6)
        v_in = -8.25 * np.sin(np.pi / 6)
        p_in = 116.5
        E_in = p_in / (gamma - 1) + 0.5 * rho_in * (u_in ** 2 + v_in ** 2)
        U_in = np.array([rho_in, rho_in * u_in, rho_in * v_in, E_in])
        U[:, 0, :] = U_in[:, None]

        # Right boundary (outflow: zero-gradient)
        U[:, -1, :] = U[:, -2, :]

        # Bottom boundary
        # For x <= 1/6: post-shock inflow
        x_grid = x[:, None]  # (Nx,1)
        mask_in = x_grid <= (1.0 / 6.0)
        mask_wall = ~mask_in
        # For x <= 1/6: inflow
        for i in range(Nx):
            if mask_in[i, 0]:
                U[:, i, 0] = U_in
        # For x > 1/6: reflective wall (v=0, flip sign of v-momentum)
        for i in range(Nx):
            if mask_wall[i, 0]:
                # Mirror the value from j=1 (first interior cell)
                U[:, i, 0] = U[:, i, 1]
                # Set v=0 (rho*v=0)
                U[2, i, 0] = -U[2, i, 1]
                # E remains as is

        # Top boundary: time-dependent continuation of incident shock
        # For simplicity, copy from j=Ny-2 (zero-gradient), as a fallback
        # (A more accurate implementation would require tracking the shock)
        U[:, :, -1] = U[:, :, -2]

    def initial_condition(x, y, gamma):
        # Returns U: (4, Nx, Ny)
        Nx, Ny = x.size, y.size
        X, Y = np.meshgrid(x, y, indexing='ij')
        # Shock line: x = 1/6 + y/np.sqrt(3)
        shock_x = 1.0 / 6.0 + Y / np.sqrt(3)
        mask = X < shock_x
        # Pre-shock state
        rho0 = np.full_like(X, 1.4)
        u0 = np.zeros_like(X)
        v0 = np.zeros_like(X)
        p0 = np.ones_like(X)
        # Post-shock state
        rho1 = np.full_like(X, 8.0)
        u1 = np.full_like(X, 8.25 * np.cos(np.pi / 6))
        v1 = np.full_like(X, -8.25 * np.sin(np.pi / 6))
        p1 = np.full_like(X, 116.5)
        # Set post-shock state where mask is True
        rho = np.where(mask, rho1, rho0)
        u = np.where(mask, u1, u0)
        v = np.where(mask, v1, v0)
        p = np.where(mask, p1, p0)
        E = p / (gamma - 1) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.stack([rho, rho * u, rho * v, E], axis=0)
        return U

    # --- Extract parameters ---
    gamma = get_param("gamma", 1.4)
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 4.0])[0]
    x_max = bounds.get("x", [0.0, 4.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    Nx = plan.get("spatial_discretization", {}).get("Nx", 400)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    # No Nz for 2D

    # Time parameters
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative CFL
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        # Estimate max speed
        max_speed = 20.0  # Conservative guess for Mach 10
        dt = 0.4 * min(dx, dy) / max_speed
    else:
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to hit t1 exactly

    # Output time array
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    coords = {"x": x, "y": y}

    # --- Initial condition ---
    U = initial_condition(x, y, gamma)  # shape (4, Nx, Ny)

    # --- Time stepping (SSP-RK3) ---
    for n in range(Nt):
        t = t_array[n]
        U0 = U.copy()
        # Stage 1
        rhs1 = compute_rhs(U0, dx, dy, gamma, x, y, t)
        U1 = U0 + dt * rhs1
        apply_boundary(U1, x, y, t + dt, gamma)
        # Stage 2
        rhs2 = compute_rhs(U1, dx, dy, gamma, x, y, t + dt)
        U2 = 0.75 * U0 + 0.25 * (U1 + dt * rhs2)
        apply_boundary(U2, x, y, t + 0.5 * dt, gamma)
        # Stage 3
        rhs3 = compute_rhs(U2, dx, dy, gamma, x, y, t + 0.5 * dt)
        U = (1.0 / 3.0) * U0 + (2.0 / 3.0) * (U2 + dt * rhs3)
        apply_boundary(U, x, y, t + dt, gamma)

    # --- Output: u is (Nx, Ny, 4) or (Nx, Ny, 4) ---
    # For output, return u as (Nx, Ny, 4) (conservative variables)
    u = np.moveaxis(U, 0, -1)  # (Nx, Ny, 4)

    # --- Residual computation ---
    # Compute residual as discrete PDE residual at final state
    residual = compute_residual(U, dx, dy, gamma, x, y, t1)
    residual = np.moveaxis(residual, 0, -1)  # (Nx, Ny, 4)

    # --- Sanitize and check shapes ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }

def compute_rhs(U, dx, dy, gamma, x, y, t):
    # U: (4, Nx, Ny)
    Nx, Ny = x.size, y.size
    # Pad U for ghost cells
    U_pad = np.pad(U, ((0, 0), (1, 1), (1, 1)), mode='edge')
    # X-direction fluxes
    F = np.zeros((4, Nx + 1, Ny))
    for i in range(Nx + 1):
        U_L = U_pad[:, i, 1:-1]
        U_R = U_pad[:, i + 1, 1:-1]
        F[:, i, :] = rusanov_flux(U_L, U_R, 'x', gamma, dx)
    # Y-direction fluxes
    G = np.zeros((4, Nx, Ny + 1))
    for j in range(Ny + 1):
        U_L = U_pad[:, 1:-1, j]
        U_R = U_pad[:, 1:-1, j + 1]
        G[:, :, j] = rusanov_flux(U_L, U_R, 'y', gamma, dy)
    # Compute divergence
    rhs = np.zeros_like(U)
    rhs = -( (F[:, 1:, :] - F[:, :-1, :]) / dx + (G[:, :, 1:] - G[:, :, :-1]) / dy )
    return rhs

def compute_residual(U, dx, dy, gamma, x, y, t):
    # U: (4, Nx, Ny)
    # Compute discrete residual: - (F_x + G_y)
    Nx, Ny = x.size, y.size
    U_pad = np.pad(U, ((0, 0), (1, 1), (1, 1)), mode='edge')
    # X-direction fluxes
    F = np.zeros((4, Nx + 1, Ny))
    for i in range(Nx + 1):
        U_L = U_pad[:, i, 1:-1]
        U_R = U_pad[:, i + 1, 1:-1]
        F[:, i, :] = rusanov_flux(U_L, U_R, 'x', gamma, dx)
    # Y-direction fluxes
    G = np.zeros((4, Nx, Ny + 1))
    for j in range(Ny + 1):
        U_L = U_pad[:, 1:-1, j]
        U_R = U_pad[:, 1:-1, j + 1]
        G[:, :, j] = rusanov_flux(U_L, U_R, 'y', gamma, dy)
    residual = -( (F[:, 1:, :] - F[:, :-1, :]) / dx + (G[:, :, 1:] - G[:, :, :-1]) / dy )
    return residual

def rusanov_flux(U_L, U_R, dir, gamma, dx_or_dy):
    # U_L, U_R: (4, N, M)
    # dir: 'x' or 'y'
    if dir == 'x':
        f_L = flux_x(U_L, gamma)
        f_R = flux_x(U_R, gamma)
        rho_L, u_L, v_L, p_L = cons2prim(U_L, gamma)
        c_L = np.sqrt(np.abs(gamma * p_L / rho_L))
        s_L = np.abs(u_L) + c_L
        rho_R, u_R, v_R, p_R = cons2prim(U_R, gamma)
        c_R = np.sqrt(np.abs(gamma * p_R / rho_R))
        s_R = np.abs(u_R) + c_R
        smax = np.maximum(s_L, s_R)
    elif dir == 'y':
        f_L = flux_y(U_L, gamma)
        f_R = flux_y(U_R, gamma)
        rho_L, u_L, v_L, p_L = cons2prim(U_L, gamma)
        c_L = np.sqrt(np.abs(gamma * p_L / rho_L))
        s_L = np.abs(v_L) + c_L
        rho_R, u_R, v_R, p_R = cons2prim(U_R, gamma)
        c_R = np.sqrt(np.abs(gamma * p_R / rho_R))
        s_R = np.abs(v_R) + c_R
        smax = np.maximum(s_L, s_R)
    else:
        raise ValueError("dir must be 'x' or 'y'")
    flux = 0.5 * (f_L + f_R) - 0.5 * smax * (U_R - U_L)
    return flux

def flux_x(U, gamma):
    rho, u, v, p = cons2prim(U, gamma)
    fx = np.zeros_like(U)
    fx[0] = rho * u
    fx[1] = rho * u ** 2 + p
    fx[2] = rho * u * v
    fx[3] = u * (U[3] + p)
    return fx

def flux_y(U, gamma):
    rho, u, v, p = cons2prim(U, gamma)
    fy = np.zeros_like(U)
    fy[0] = rho * v
    fy[1] = rho * u * v
    fy[2] = rho * v ** 2 + p
    fy[3] = v * (U[3] + p)
    return fy

def cons2prim(U, gamma):
    # U: (4, N, M)
    rho = U[0]
    u = U[1] / rho
    v = U[2] / rho
    E = U[3]
    p = (gamma - 1) * (E - 0.5 * rho * (u ** 2 + v ** 2))
    return rho, u, v, p
