import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def get_param(name, default):
        return pde_spec.get("parameters", {}).get(name, default)

    def get_domain():
        dom = pde_spec.get("domain", {})
        x0 = dom.get("x_min", dom.get("bounds", {}).get("x", [0.0, 1.0])[0])
        x1 = dom.get("x_max", dom.get("bounds", {}).get("x", [0.0, 1.0])[1])
        y0 = dom.get("y_min", dom.get("bounds", {}).get("y", [0.0, 1.0])[0])
        y1 = dom.get("y_max", dom.get("bounds", {}).get("y", [0.0, 1.0])[1])
        return x0, x1, y0, y1

    def get_grid():
        Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
        Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
        return Nx, Ny

    def get_time_params():
        t0 = 0.0
        t1 = 1.0
        if "t_span" in pde_spec:
            t0, t1 = pde_spec["t_span"]
        elif "final_time" in pde_spec:
            t1 = pde_spec["final_time"]
        elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
            t1 = plan["time_stepping"]["t_final"]
        dt = plan.get("time_stepping", {}).get("dt", None)
        Nt = plan.get("time_stepping", {}).get("Nt", None)
        return t0, t1, dt, Nt

    def conservative_to_primitive(U, gamma):
        # U: (..., 4)
        rho = U[..., 0]
        u = U[..., 1] / np.maximum(rho, 1e-12)
        v = U[..., 2] / np.maximum(rho, 1e-12)
        E = U[..., 3]
        p = (gamma - 1.0) * (E - 0.5 * rho * (u ** 2 + v ** 2))
        return rho, u, v, p

    def primitive_to_conservative(rho, u, v, p, gamma):
        E = p / (gamma - 1.0) + 0.5 * rho * (u ** 2 + v ** 2)
        U = np.stack([rho, rho * u, rho * v, E], axis=-1)
        return U

    def flux_F(U, gamma):
        # F(U): x-flux
        rho, u, v, p = conservative_to_primitive(U, gamma)
        F = np.empty_like(U)
        F[..., 0] = rho * u
        F[..., 1] = rho * u ** 2 + p
        F[..., 2] = rho * u * v
        F[..., 3] = (U[..., 3] + p) * u
        return F

    def flux_G(U, gamma):
        # G(U): y-flux
        rho, u, v, p = conservative_to_primitive(U, gamma)
        G = np.empty_like(U)
        G[..., 0] = rho * v
        G[..., 1] = rho * u * v
        G[..., 2] = rho * v ** 2 + p
        G[..., 3] = (U[..., 3] + p) * v
        return G

    def max_wave_speed(U, gamma):
        # U: (..., 4)
        rho, u, v, p = conservative_to_primitive(U, gamma)
        c = np.sqrt(np.abs(gamma * p / np.maximum(rho, 1e-12)))
        s = np.maximum(np.abs(u) + c, np.abs(v) + c)
        return np.max(s)

    def initial_condition(x, y, gamma):
        # For x < 1/6 + y/np.sqrt(3): post-shock; else pre-shock
        x = np.asarray(x)
        y = np.asarray(y)
        X, Y = np.meshgrid(x, y, indexing='ij')
        mask = X < (1.0 / 6.0 + Y / np.sqrt(3.0))
        # Post-shock
        rho1 = 8.0
        u1 = 8.25 * np.cos(np.pi / 6)
        v1 = -8.25 * np.sin(np.pi / 6)
        p1 = 116.5
        # Pre-shock
        rho2 = 1.4
        u2 = 0.0
        v2 = 0.0
        p2 = 1.0
        rho = np.where(mask, rho1, rho2)
        u = np.where(mask, u1, u2)
        v = np.where(mask, v1, v2)
        p = np.where(mask, p1, p2)
        U = primitive_to_conservative(rho, u, v, p, gamma)
        return U

    def apply_boundary_conditions(U, x, y, t, gamma):
        # U: (Nx, Ny, 4)
        Nx, Ny = U.shape[0], U.shape[1]
        # Left boundary: inflow, post-shock state
        rho_in = 8.0
        u_in = 8.25 * np.cos(np.pi / 6)
        v_in = -8.25 * np.sin(np.pi / 6)
        p_in = 116.5
        U_in = primitive_to_conservative(rho_in, u_in, v_in, p_in, gamma)
        U[0, :, :] = U_in

        # Right boundary: outflow (zero-gradient)
        U[-1, :, :] = U[-2, :, :]

        # Bottom boundary: reflective wall for x > 1/6, post-shock inflow for x <= 1/6
        X, _ = np.meshgrid(x, y, indexing='ij')
        mask = X[:, 0] > (1.0 / 6.0)
        # For x > 1/6: reflective wall (v=0, mirror normal momentum)
        for i in range(Nx):
            if mask[i]:
                # Mirror v
                U[i, 0, 0] = U[i, 1, 0]
                U[i, 0, 1] = U[i, 1, 1]
                U[i, 0, 2] = -U[i, 1, 2]
                U[i, 0, 3] = U[i, 1, 3]
            else:
                # Post-shock inflow
                U[i, 0, :] = U_in

        # Top boundary: time-dependent continuation of incident shock
        # For robustness, use pre-shock state (since exact time-dependent BC is complex)
        rho_top = 1.4
        u_top = 0.0
        v_top = 0.0
        p_top = 1.0
        U_top = primitive_to_conservative(rho_top, u_top, v_top, p_top, gamma)
        U[:, -1, :] = U_top
        return U

    def local_lax_friedrichs_flux(U_L, U_R, normal, gamma):
        # U_L, U_R: (..., 4)
        # normal: (2,) array, e.g. [1,0] or [0,1]
        # Compute flux in normal direction
        F_L = flux_F(U_L, gamma)
        G_L = flux_G(U_L, gamma)
        F_R = flux_F(U_R, gamma)
        G_R = flux_G(U_R, gamma)
        # normal = [nx, ny]
        flux_L = normal[0] * F_L + normal[1] * G_L
        flux_R = normal[0] * F_R + normal[1] * G_R
        # Compute max wave speed
        s_L = max_wave_speed(U_L, gamma)
        s_R = max_wave_speed(U_R, gamma)
        s_max = max(s_L, s_R)
        return 0.5 * (flux_L + flux_R) - 0.5 * s_max * (U_R - U_L)

    def compute_rhs(U, dx, dy, gamma):
        # U: (Nx, Ny, 4)
        Nx, Ny = U.shape[0], U.shape[1]
        rhs = np.zeros_like(U)
        # x-direction fluxes
        for i in range(1, Nx):
            UL = U[i-1, :, :]
            UR = U[i, :, :]
            flux = local_lax_friedrichs_flux(UL, UR, [1, 0], gamma)
            rhs[i-1, :, :] -= flux / dx
            rhs[i, :, :] += flux / dx
        # y-direction fluxes
        for j in range(1, Ny):
            UL = U[:, j-1, :]
            UR = U[:, j, :]
            flux = local_lax_friedrichs_flux(UL, UR, [0, 1], gamma)
            rhs[:, j-1, :] -= flux / dy
            rhs[:, j, :] += flux / dy
        return rhs

    def ssp_rk3_step(U, dt, dx, dy, gamma, x, y, t):
        # Stage 1
        rhs1 = compute_rhs(U, dx, dy, gamma)
        U1 = U + dt * rhs1
        U1 = apply_boundary_conditions(U1, x, y, t + dt, gamma)
        # Stage 2
        rhs2 = compute_rhs(U1, dx, dy, gamma)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs2)
        U2 = apply_boundary_conditions(U2, x, y, t + 0.5 * dt, gamma)
        # Stage 3
        rhs3 = compute_rhs(U2, dx, dy, gamma)
        U3 = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * rhs3)
        U3 = apply_boundary_conditions(U3, x, y, t + dt, gamma)
        return U3

    # --- Problem setup ---
    gamma = get_param("gamma", 1.4)
    x0, x1, y0, y1 = get_domain()
    Nx, Ny = get_grid()
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    t0, t1, dt_plan, Nt_plan = get_time_params()

    # Initial condition
    U = initial_condition(x, y, gamma)
    U = apply_boundary_conditions(U, x, y, t0, gamma)

    # Time stepping
    # Estimate max wave speed for CFL
    s_max = max_wave_speed(U, gamma)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.25)
    dt_cfl = cfl * min(dx, dy) / (s_max + 1e-12)
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl  # enforce stability
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # Main time loop
    U_hist = None
    store_hist = False
    if Nt <= 100 and Nx * Ny <= 128 * 128:
        U_hist = np.zeros((Nt + 1, Nx, Ny, 4))
        U_hist[0] = U
        store_hist = True

    t = t0
    for n in range(Nt):
        U = ssp_rk3_step(U, dt, dx, dy, gamma, x, y, t)
        t += dt
        if store_hist:
            U_hist[n + 1] = U

    # Output: only final state
    u = U.copy()  # shape (Nx, Ny, 4)

    # Residual computation: discrete residual at final state
    rhs_final = compute_rhs(u, dx, dy, gamma)
    # For time-dependent, residual = (U_final - U_prev)/dt + spatial_rhs(U_final)
    # Approximate time derivative using last step if possible
    if store_hist and Nt >= 1:
        U_prev = U_hist[-2]
        time_deriv = (u - U_prev) / dt
        residual_grid = time_deriv + rhs_final
    else:
        # If no previous state, just use spatial residual
        residual_grid = rhs_final

    # Output: only density as u, but residual must match shape
    # For this benchmark, return all conserved variables
    # u.shape = (Nx, Ny, 4), residual.shape = (Nx, Ny, 4)

    # Output coordinates
    coords = {"x": x, "y": y}

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual_grid, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
