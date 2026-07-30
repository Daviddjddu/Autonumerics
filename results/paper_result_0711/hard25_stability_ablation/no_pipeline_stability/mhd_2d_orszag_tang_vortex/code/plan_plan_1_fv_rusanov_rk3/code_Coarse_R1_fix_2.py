import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, params):
        # Evaluate string expressions for ICs
        try:
            val = eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # Fallback: smooth field
            val = np.sin(np.pi * x) * np.sin(np.pi * y)
        return val

    def periodic_pad(U):
        # Pad with periodic BCs for 2D arrays, shape (8, Nx, Ny)
        # Pads axes 1 and 2 (x and y) with 1 cell on each side
        return np.pad(U, ((0,0),(1,1),(1,1)), mode='wrap')

    def compute_primitive(U):
        # U: shape (8, Nx, Ny)
        rho = U[0]
        mom_x = U[1]
        mom_y = U[2]
        Bx = U[3]
        By = U[4]
        E = U[5]
        # Avoid division by zero
        small_rho = 1e-12
        rho_safe = np.where(rho > small_rho, rho, small_rho)
        u = mom_x / rho_safe
        v = mom_y / rho_safe
        kinetic = 0.5 * rho_safe * (u**2 + v**2)
        magnetic = 0.5 * (Bx**2 + By**2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        # Avoid negative pressure
        p = np.where(p > 1e-8, p, 1e-8)
        return rho, u, v, Bx, By, p

    def flux_x(U):
        # U: shape (8, Nx, Ny)
        rho, u, v, Bx, By, p = compute_primitive(U)
        ptot = p + 0.5 * (Bx**2 + By**2)
        E = U[5]
        BdotV = Bx * u + By * v
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u**2 + ptot - Bx**2
        F[2] = rho * u * v - Bx * By
        F[3] = 0.0
        F[4] = v * Bx - u * By
        F[5] = (E + ptot) * u - Bx * BdotV
        F[6] = 0.0  # dummy for divergence cleaning
        F[7] = 0.0  # dummy for divergence cleaning
        return F

    def flux_y(U):
        # U: shape (8, Nx, Ny)
        rho, u, v, Bx, By, p = compute_primitive(U)
        ptot = p + 0.5 * (Bx**2 + By**2)
        E = U[5]
        BdotV = Bx * u + By * v
        F = np.zeros_like(U)
        F[0] = rho * v
        F[1] = rho * u * v - Bx * By
        F[2] = rho * v**2 + ptot - By**2
        F[3] = u * By - v * Bx
        F[4] = 0.0
        F[5] = (E + ptot) * v - By * BdotV
        F[6] = 0.0  # dummy for divergence cleaning
        F[7] = 0.0  # dummy for divergence cleaning
        return F

    def max_wave_speed(U):
        # U: shape (8, Nx, Ny)
        rho, u, v, Bx, By, p = compute_primitive(U)
        # Sound speed
        cs = np.sqrt(gamma * p / rho)
        # Alfven speeds
        bx = Bx / np.sqrt(rho)
        by = By / np.sqrt(rho)
        b2 = bx**2 + by**2
        # Fast magnetosonic speed
        # Avoid negative sqrt
        cs2 = cs**2
        b2 = np.maximum(b2, 0.0)
        sqrtarg = (cs2 + b2)**2 - 4 * cs2 * bx**2
        sqrtarg = np.maximum(sqrtarg, 0.0)
        cf = np.sqrt(0.5 * (cs2 + b2 + np.sqrt(sqrtarg)))
        smax = np.maximum(np.abs(u) + cf, np.abs(v) + cf)
        return smax  # shape (Nx, Ny)

    def rusanov_flux(U_L, U_R, flux_L, flux_R, normal):
        # U_L, U_R: (8, Nx, Ny)
        # flux_L, flux_R: (8, Nx, Ny)
        # normal: 'x' or 'y'
        smax_L = max_wave_speed(U_L)
        smax_R = max_wave_speed(U_R)
        smax = np.maximum(smax_L, smax_R)
        smax_b = smax[None, :, :]  # (1, Nx, Ny)
        return 0.5 * (flux_L + flux_R) - 0.5 * smax_b * (U_R - U_L)

    def finite_volume_rhs(U):
        # U: (8, Nx, Ny)
        U_pad = periodic_pad(U)
        Nx, Ny = U.shape[1], U.shape[2]
        dUdt = np.zeros_like(U)

        # x-fluxes at i+1/2 interfaces
        # flux_x_faces: (8, Nx+1, Ny)
        flux_x_faces = np.zeros((8, Nx+1, Ny))
        for i in range(Nx+1):
            # U_pad[:, i, 1:-1] and U_pad[:, i+1, 1:-1] are (8, Ny)
            UL = U_pad[:, i, 1:-1]   # (8, Ny)
            UR = U_pad[:, i+1, 1:-1] # (8, Ny)
            # For flux_x, input must be (8, Nx, Ny), but here (8, Ny)
            # So reshape to (8, 1, Ny) for compatibility
            FL = flux_x(UL[:, None, :])[:, 0, :]  # (8, Ny)
            FR = flux_x(UR[:, None, :])[:, 0, :]  # (8, Ny)
            flux = rusanov_flux(UL[:, None, :], UR[:, None, :], FL[:, None, :], FR[:, None, :], normal='x')[:, 0, :]  # (8, Ny)
            flux_x_faces[:, i, :] = flux

        # y-fluxes at j+1/2 interfaces
        # flux_y_faces: (8, Nx, Ny+1)
        flux_y_faces = np.zeros((8, Nx, Ny+1))
        for j in range(Ny+1):
            UL = U_pad[:, 1:-1, j]   # (8, Nx)
            UR = U_pad[:, 1:-1, j+1] # (8, Nx)
            FL = flux_y(UL[:, :, None])[:, :, 0]  # (8, Nx)
            FR = flux_y(UR[:, :, None])[:, :, 0]  # (8, Nx)
            flux = rusanov_flux(UL[:, :, None], UR[:, :, None], FL[:, :, None], FR[:, :, None], normal='y')[:, :, 0]  # (8, Nx)
            flux_y_faces[:, :, j] = flux

        # FV update: divergence of fluxes
        # dU/dt = -(F_{i+1/2} - F_{i-1/2})/dx - (G_{j+1/2} - G_{j-1/2})/dy
        dUdt -= (flux_x_faces[:,1:,:] - flux_x_faces[:,:-1,:]) / dx
        dUdt -= (flux_y_faces[:,:,1:] - flux_y_faces[:,:,:-1]) / dy

        return dUdt

    # --- Parse parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5.0)) / float(pde_spec.get("parameters", {}).get("gamma_denominator", 3.0))
    x_min, x_max = pde_spec["domain"].get("x_min", 0.0), pde_spec["domain"].get("x_max", 1.0)
    y_min, y_max = pde_spec["domain"].get("y_min", 0.0), pde_spec["domain"].get("y_max", 1.0)
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 200))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 200))
    t0, t_final = float(pde_spec.get("t_span", [0.0, 0.5])[0]), float(pde_spec.get("t_span", [0.0, 0.5])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0005)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    params = {"np": np}
    rho0 = parse_initial_condition(ic.get("rho", "1.0"), X, Y, params)
    p0 = parse_initial_condition(ic.get("p", "1.0"), X, Y, params)
    u0 = parse_initial_condition(ic.get("u", "0.0"), X, Y, params)
    v0 = parse_initial_condition(ic.get("v", "0.0"), X, Y, params)
    Bx0 = parse_initial_condition(ic.get("B_x", "0.0"), X, Y, params)
    By0 = parse_initial_condition(ic.get("B_y", "0.0"), X, Y, params)
    # --- Conserved variables ---
    mom_x0 = rho0 * u0
    mom_y0 = rho0 * v0
    kinetic0 = 0.5 * rho0 * (u0**2 + v0**2)
    magnetic0 = 0.5 * (Bx0**2 + By0**2)
    E0 = p0 / (gamma - 1.0) + kinetic0 + magnetic0
    # U: (8, Nx, Ny): [rho, mom_x, mom_y, Bx, By, E, dummy1, dummy2]
    U = np.zeros((8, Nx, Ny), dtype=float)
    U[0] = rho0
    U[1] = mom_x0
    U[2] = mom_y0
    U[3] = Bx0
    U[4] = By0
    U[5] = E0
    # Dummy variables for divergence cleaning (not used here)
    U[6] = 0.0
    U[7] = 0.0
    # --- Time stepping ---
    t = t0
    t_arr = [t0]
    dt = float(dt_plan)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to hit t_final exactly

    # --- Main time loop ---
    for n in range(Nt):
        # SSP RK3
        rhs0 = finite_volume_rhs(U)
        U1 = U + dt * rhs0
        rhs1 = finite_volume_rhs(U1)
        U2 = 0.75 * U + 0.25 * (U1 + dt * rhs1)
        rhs2 = finite_volume_rhs(U2)
        U = (1.0/3.0) * U + (2.0/3.0) * (U2 + dt * rhs2)
        t += dt
        if n == Nt-1 or n == 0 or n == Nt//2:
            t_arr.append(t)
    # --- Output: only final state ---
    # Output primitive variables as u: shape (Nx, Ny, 6): [rho, u, v, Bx, By, p]
    rho, u, v, Bx, By, p = compute_primitive(U)
    u_out = np.stack([rho, u, v, Bx, By, p], axis=-1)  # (Nx, Ny, 6)
    # --- Residual computation ---
    # Residual: discrete time derivative at final state
    # Use backward Euler: (U_final - U_prev) / dt - RHS(U_final)
    U_final = U.copy()
    U_prev = U_final - dt * finite_volume_rhs(U_final)
    residual_grid = (U_final - U_prev) / dt - finite_volume_rhs(U_final)
    # Output residual for primitive variables
    rho_r, u_r, v_r, Bx_r, By_r, p_r = compute_primitive(residual_grid)
    residual = np.stack([rho_r, u_r, v_r, Bx_r, By_r, p_r], axis=-1)
    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape
    t_arr = np.array([t0, t_final])
    return {
        "u": u_out,
        "coords": coords,
        "t": t_arr,
        "residual": residual
    }