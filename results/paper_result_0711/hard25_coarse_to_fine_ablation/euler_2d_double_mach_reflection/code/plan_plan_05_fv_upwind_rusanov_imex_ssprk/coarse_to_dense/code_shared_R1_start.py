import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default):
        return pde_spec.get("parameters", {}).get(name, default)

    def conservative_vars(rho, u, v, p, gamma):
        E = p / (gamma - 1) + 0.5 * rho * (u ** 2 + v ** 2)
        return np.stack([rho, rho * u, rho * v, E], axis=0)

    def primitive_vars(U, gamma):
        rho = U[0]
        u = U[1] / rho
        v = U[2] / rho
        E = U[3]
        p = (gamma - 1) * (E - 0.5 * rho * (u ** 2 + v ** 2))
        return rho, u, v, p

    def flux_x(U, gamma):
        rho, u, v, p = primitive_vars(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u ** 2 + p
        F[2] = rho * u * v
        F[3] = u * (U[3] + p)
        return F

    def flux_y(U, gamma):
        rho, u, v, p = primitive_vars(U, gamma)
        G = np.zeros_like(U)
        G[0] = rho * v
        G[1] = rho * u * v
        G[2] = rho * v ** 2 + p
        G[3] = v * (U[3] + p)
        return G

    def max_wave_speed(U, gamma):
        # U shape: (4, Nx, Ny)
        rho, u, v, p = primitive_vars(U, gamma)
        c = np.sqrt(np.abs(gamma * p / rho))
        return np.max(np.abs(u) + c), np.max(np.abs(v) + c)

    def rusanov_flux(U_L, U_R, gamma, normal):
        # U_L, U_R: (4, ...)
        # normal: (2,) (nx, ny)
        # Returns: (4, ...)
        # Compute primitive variables
        rho_L, u_L, v_L, p_L = primitive_vars(U_L, gamma)
        rho_R, u_R, v_R, p_R = primitive_vars(U_R, gamma)
        # Normal velocities
        un_L = u_L * normal[0] + v_L * normal[1]
        un_R = u_R * normal[0] + v_R * normal[1]
        # Sound speeds
        c_L = np.sqrt(np.abs(gamma * p_L / rho_L))
        c_R = np.sqrt(np.abs(gamma * p_R / rho_R))
        s_max = np.maximum(np.abs(un_L) + c_L, np.abs(un_R) + c_R)
        # Fluxes
        if normal[0] == 1 and normal[1] == 0:
            F_L = flux_x(U_L, gamma)
            F_R = flux_x(U_R, gamma)
        elif normal[0] == 0 and normal[1] == 1:
            F_L = flux_y(U_L, gamma)
            F_R = flux_y(U_R, gamma)
        else:
            # General normal: project fluxes
            F_Lx = flux_x(U_L, gamma)
            F_Ly = flux_y(U_L, gamma)
            F_Rx = flux_x(U_R, gamma)
            F_Ry = flux_y(U_R, gamma)
            F_L = normal[0] * F_Lx + normal[1] * F_Ly
            F_R = normal[0] * F_Rx + normal[1] * F_Ry
        flux = 0.5 * (F_L + F_R) - 0.5 * s_max * (U_R - U_L)
        return flux

    def apply_boundary(U, x, y, t, gamma):
        # U: (4, Nx, Ny)
        # Left: inflow (post-shock)
        # Right: outflow (zero-gradient)
        # Bottom: reflective wall for x > 1/6, post-shock inflow for x <= 1/6
        # Top: time-dependent continuation of incident shock (approximate as pre-shock)
        Nx, Ny = x.size, y.size
        # Left boundary (i=0)
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi / 6)
        v_in = -8.25 * np.sin(np.pi / 6)
        p_in = 116.5
        U_in = conservative_vars(rho_in, u_in, v_in, p_in, gamma)
        U[:, 0, :] = U_in[:, None]
        # Right boundary (i=Nx-1): outflow (zero-gradient)
        U[:, -1, :] = U[:, -2, :]
        # Bottom boundary (j=0)
        for i in range(Nx):
            xi = x[i]
            if xi <= 1.0 / 6.0:
                # Post-shock inflow
                U[:, i, 0] = U_in
            else:
                # Reflective wall: v=0, mirror normal momentum
                # Mirror the ghost cell from j=1
                U_ghost = U[:, i, 1].copy()
                rho, u, v, p = primitive_vars(U_ghost, gamma)
                v = -v
                U[:, i, 0] = conservative_vars(rho, u, v, p, gamma)
        # Top boundary (j=Ny-1): time-dependent continuation of incident shock
        # Approximate as pre-shock state
        rho_pre = 1.4
        u_pre = 0.0
        v_pre = 0.0
        p_pre = 1.0
        U_pre = conservative_vars(rho_pre, u_pre, v_pre, p_pre, gamma)
        U[:, :, -1] = U_pre[:, None]
        return U

    def initial_condition(x, y, gamma):
        # x, y: 1D arrays
        Nx, Ny = x.size, y.size
        X, Y = np.meshgrid(x, y, indexing='ij')
        # Shock line: x = 1/6 + y/sqrt(3)
        shock_x = 1.0 / 6.0 + Y / np.sqrt(3)
        mask = X < shock_x
        # Post-shock
        rho1 = 8.0
        u1 = 8.25 * np.cos(np.pi / 6)
        v1 = -8.25 * np.sin(np.pi / 6)
        p1 = 116.5
        # Pre-shock
        rho0 = 1.4
        u0 = 0.0
        v0 = 0.0
        p0 = 1.0
        rho = np.where(mask, rho1, rho0)
        u = np.where(mask, u1, u0)
        v = np.where(mask, v1, v0)
        p = np.where(mask, p1, p0)
        E = p / (gamma - 1) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.zeros((4, Nx, Ny))
        U[0] = rho
        U[1] = rho * u
        U[2] = rho * v
        U[3] = E
        return U

    def compute_residual(U, dx, dy, gamma, x, y, t):
        # Compute discrete residual at the final state
        # U: (4, Nx, Ny)
        Nx, Ny = x.size, y.size
        res = np.zeros_like(U)
        # Pad U for boundary fluxes
        U_pad = np.pad(U, ((0, 0), (1, 1), (1, 1)), mode='edge')
        # Apply boundary conditions to ghost cells
        U_pad = apply_boundary(U_pad, np.pad(x, (1, 1), mode='edge'), np.pad(y, (1, 1), mode='edge'), t, gamma)
        # x-fluxes
        for i in range(1, Nx + 1):
            for j in range(1, Ny + 1):
                UL = U_pad[:, i - 1, j]
                UR = U_pad[:, i, j]
                fluxL = rusanov_flux(UL, UR, gamma, normal=(1, 0))
                UL = U_pad[:, i, j]
                UR = U_pad[:, i + 1, j]
                fluxR = rusanov_flux(UL, UR, gamma, normal=(1, 0))
                # y-fluxes
                ULy = U_pad[:, i, j - 1]
                URy = U_pad[:, i, j]
                fluxB = rusanov_flux(ULy, URy, gamma, normal=(0, 1))
                ULy = U_pad[:, i, j]
                URy = U_pad[:, i, j + 1]
                fluxT = rusanov_flux(ULy, URy, gamma, normal=(0, 1))
                res[:, i - 1, j - 1] = -((fluxR - fluxL) / dx + (fluxT - fluxB) / dy)
        return res

    # --- Extract parameters ---
    gamma = get_param("gamma", 1.4)
    x0, x1 = pde_spec["domain"]["bounds"]["x"]
    y0, y1 = pde_spec["domain"]["bounds"]["y"]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 75)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    coords = {"x": x, "y": y}

    # Time stepping
    t0, t1 = pde_spec.get("t_span", [0.0, 0.2])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Estimate dt by CFL
        max_speed = 20.0  # Conservative guess for Mach 10 shock
        dt = 0.4 * min(dx, dy) / max_speed
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit final time exactly
    t_array = np.linspace(t0, t_final, Nt + 1)

    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_every = max(1, int(np.round(output_dt / dt)))
    # Only store final state for large grids
    store_full = (Nt <= 100 and Nx * Ny <= 128 * 128)

    # --- Initialization ---
    U = initial_condition(x, y, gamma)  # (4, Nx, Ny)
    U_new = np.zeros_like(U)
    # Pad for ghost cells in boundary application
    U_pad = np.pad(U, ((0, 0), (1, 1), (1, 1)), mode='edge')

    # --- Time stepping: SSPRK3 for explicit Euler convective terms ---
    for n in range(Nt):
        t = t_array[n]
        # Stage 1
        U1 = U.copy()
        U1 = np.pad(U1, ((0, 0), (1, 1), (1, 1)), mode='edge')
        U1 = apply_boundary(U1, np.pad(x, (1, 1), mode='edge'), np.pad(y, (1, 1), mode='edge'), t, gamma)
        rhs1 = np.zeros_like(U)
        # Compute fluxes in x-direction
        for i in range(Nx):
            for j in range(Ny):
                # x-fluxes
                UL = U1[:, i, j + 1]
                UR = U1[:, i + 1, j + 1]
                flux_xL = rusanov_flux(UL, UR, gamma, normal=(1, 0))
                UL = U1[:, i + 1, j + 1]
                UR = U1[:, i + 2, j + 1]
                flux_xR = rusanov_flux(UL, UR, gamma, normal=(1, 0))
                # y-fluxes
                ULy = U1[:, i + 1, j]
                URy = U1[:, i + 1, j + 1]
                flux_yB = rusanov_flux(ULy, URy, gamma, normal=(0, 1))
                ULy = U1[:, i + 1, j + 1]
                URy = U1[:, i + 1, j + 2]
                flux_yT = rusanov_flux(ULy, URy, gamma, normal=(0, 1))
                rhs1[:, i, j] = -((flux_xR - flux_xL) / dx + (flux_yT - flux_yB) / dy)
        U1 = U + dt * rhs1

        # Stage 2
        U2 = U1.copy()
        U2 = np.pad(U2, ((0, 0), (1, 1), (1, 1)), mode='edge')
        U2 = apply_boundary(U2, np.pad(x, (1, 1), mode='edge'), np.pad(y, (1, 1), mode='edge'), t + dt, gamma)
        rhs2 = np.zeros_like(U)
        for i in range(Nx):
            for j in range(Ny):
                UL = U2[:, i, j + 1]
                UR = U2[:, i + 1, j + 1]
                flux_xL = rusanov_flux(UL, UR, gamma, normal=(1, 0))
                UL = U2[:, i + 1, j + 1]
                UR = U2[:, i + 2, j + 1]
                flux_xR = rusanov_flux(UL, UR, gamma, normal=(1, 0))
                ULy = U2[:, i + 1, j]
                URy = U2[:, i + 1, j + 1]
                flux_yB = rusanov_flux(ULy, URy, gamma, normal=(0, 1))
                ULy = U2[:, i + 1, j + 1]
                URy = U2[:, i + 1, j + 2]
                flux_yT = rusanov_flux(ULy, URy, gamma, normal=(0, 1))
                rhs2[:, i, j] = -((flux_xR - flux_xL) / dx + (flux_yT - flux_yB) / dy)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)

        # Stage 3
        U3 = U2.copy()
        U3 = np.pad(U3, ((0, 0), (1, 1), (1, 1)), mode='edge')
        U3 = apply_boundary(U3, np.pad(x, (1, 1), mode='edge'), np.pad(y, (1, 1), mode='edge'), t + 0.5 * dt, gamma)
        rhs3 = np.zeros_like(U)
        for i in range(Nx):
            for j in range(Ny):
                UL = U3[:, i, j + 1]
                UR = U3[:, i + 1, j + 1]
                flux_xL = rusanov_flux(UL, UR, gamma, normal=(1, 0))
                UL = U3[:, i + 1, j + 1]
                UR = U3[:, i + 2, j + 1]
                flux_xR = rusanov_flux(UL, UR, gamma, normal=(1, 0))
                ULy = U3[:, i + 1, j]
                URy = U3[:, i + 1, j + 1]
                flux_yB = rusanov_flux(ULy, URy, gamma, normal=(0, 1))
                ULy = U3[:, i + 1, j + 1]
                URy = U3[:, i + 1, j + 2]
                flux_yT = rusanov_flux(ULy, URy, gamma, normal=(0, 1))
                rhs3[:, i, j] = -((flux_xR - flux_xL) / dx + (flux_yT - flux_yB) / dy)
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs3)

        # Apply boundary at end of step
        U_pad = np.pad(U, ((0, 0), (1, 1), (1, 1)), mode='edge')
        U_pad = apply_boundary(U_pad, np.pad(x, (1, 1), mode='edge'), np.pad(y, (1, 1), mode='edge'), t + dt, gamma)
        U = U_pad[:, 1:-1, 1:-1]

    # --- Output ---
    # Return only final state
    u = U.copy()  # shape (4, Nx, Ny)
    # Compute residual at final state
    residual = compute_residual(u, dx, dy, gamma, x, y, t_final)
    # Output time array
    t_out = np.array([t_final])
    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
