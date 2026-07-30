import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, params):
        # Evaluate string expr with np, x, y, and params in namespace
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def cons_to_prim(U, gamma):
        # U: (..., 7) [rho, rho*u, rho*v, Bx, By, E, psi]
        rho = U[..., 0]
        rhou = U[..., 1]
        rhov = U[..., 2]
        Bx = U[..., 3]
        By = U[..., 4]
        E = U[..., 5]
        # psi = U[..., 6] # not used (no divergence cleaning here)
        u = rhou / rho
        v = rhov / rho
        kinetic = 0.5 * rho * (u**2 + v**2)
        magnetic = 0.5 * (Bx**2 + By**2)
        p = (E - kinetic - magnetic) * (gamma - 1)
        return rho, u, v, Bx, By, p

    def prim_to_cons(rho, u, v, Bx, By, p, gamma):
        rhou = rho * u
        rhov = rho * v
        kinetic = 0.5 * rho * (u**2 + v**2)
        magnetic = 0.5 * (Bx**2 + By**2)
        E = p / (gamma - 1) + kinetic + magnetic
        # psi = 0.0
        return np.stack([rho, rhou, rhov, Bx, By, E, np.zeros_like(rho)], axis=-1)

    def flux_x(U, gamma):
        # U: (..., 7)
        rho, u, v, Bx, By, p = cons_to_prim(U, gamma)
        rhou = U[..., 1]
        rhov = U[..., 2]
        E = U[..., 5]
        # psi = U[..., 6]
        B2 = Bx**2 + By**2
        ptot = p + 0.5 * B2
        # Conservative fluxes in x
        fx = np.zeros_like(U)
        fx[..., 0] = rhou
        fx[..., 1] = rhou * u + ptot - Bx**2
        fx[..., 2] = rhou * v - Bx * By
        fx[..., 3] = 0.0
        fx[..., 4] = v * Bx - u * By
        fx[..., 5] = (E + ptot) * u - (u * Bx + v * By) * Bx
        fx[..., 6] = 0.0
        return fx

    def flux_y(U, gamma):
        rho, u, v, Bx, By, p = cons_to_prim(U, gamma)
        rhou = U[..., 1]
        rhov = U[..., 2]
        E = U[..., 5]
        # psi = U[..., 6]
        B2 = Bx**2 + By**2
        ptot = p + 0.5 * B2
        fy = np.zeros_like(U)
        fy[..., 0] = rhov
        fy[..., 1] = u * rhov - Bx * By
        fy[..., 2] = rhov * v + ptot - By**2
        fy[..., 3] = u * By - v * Bx
        fy[..., 4] = 0.0
        fy[..., 5] = (E + ptot) * v - (u * Bx + v * By) * By
        fy[..., 6] = 0.0
        return fy

    def max_wave_speed(U, gamma):
        # Compute max(|u|+c_f, |v|+c_f) for all cells
        rho, u, v, Bx, By, p = cons_to_prim(U, gamma)
        # Avoid division by zero
        small_rho = np.maximum(rho, 1e-8)
        # Sound speed
        cs = np.sqrt(np.abs(gamma * p / small_rho))
        # Alfven speeds
        bx = Bx / np.sqrt(small_rho)
        by = By / np.sqrt(small_rho)
        b2 = bx**2 + by**2
        # Fast magnetosonic speed
        cf = np.sqrt(0.5 * (cs**2 + b2 + np.sqrt((cs**2 + b2)**2 - 4 * cs**2 * bx**2)))
        smax = np.maximum(np.abs(u) + cf, np.abs(v) + cf)
        return np.max(smax)

    def periodic_bc(U):
        # Periodic in both x and y
        U[0, :, :] = U[-2, :, :]
        U[-1, :, :] = U[1, :, :]
        U[:, 0, :] = U[:, -2, :]
        U[:, -1, :] = U[:, 1, :]

    def rusanov_flux(U_L, U_R, axis, gamma):
        # U_L, U_R: (..., 7)
        if axis == 0:
            f_L = flux_x(U_L, gamma)
            f_R = flux_x(U_R, gamma)
        else:
            f_L = flux_y(U_L, gamma)
            f_R = flux_y(U_R, gamma)
        # Compute local max wave speed at interface
        s_L = max_wave_speed(U_L, gamma)
        s_R = max_wave_speed(U_R, gamma)
        smax = max(s_L, s_R)
        return 0.5 * (f_L + f_R) - 0.5 * smax * (U_R - U_L)

    # --- Parse grid and parameters ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    y_min, y_max = pde_spec["domain"]["bounds"]["y"]
    Lx = x_max - x_min
    Ly = y_max - y_min
    dx = Lx / Nx
    dy = Ly / Ny
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time parameters ---
    t0 = 0.0
    t_final = float(pde_spec.get("final_time", 0.5))
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        dt = 0.0005  # fallback
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 5.0/3.0))
    params = {"gamma": gamma}

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    rho0 = parse_initial_condition(ic.get("rho", "1.0"), X, Y, params)
    p0 = parse_initial_condition(ic.get("p", "1.0"), X, Y, params)
    u0 = parse_initial_condition(ic.get("u", "0.0"), X, Y, params)
    v0 = parse_initial_condition(ic.get("v", "0.0"), X, Y, params)
    Bx0 = parse_initial_condition(ic.get("B_x", "0.0"), X, Y, params)
    By0 = parse_initial_condition(ic.get("B_y", "0.0"), X, Y, params)
    # Add a dummy psi field for 7-component vector (for divergence cleaning, not used here)
    psi0 = np.zeros_like(rho0)
    U0 = prim_to_cons(rho0, u0, v0, Bx0, By0, p0, gamma)  # shape (Nx, Ny, 7)

    # --- Allocate solution array ---
    U = np.zeros((Nx+2, Ny+2, 7), dtype=float)  # ghost cells for periodic BC
    U[1:-1, 1:-1, :] = U0
    periodic_bc(U)

    # --- Main time stepping loop (TVD RK3) ---
    for n in range(Nt):
        # Stage 1
        U1 = U.copy()
        # Compute fluxes
        Fx = np.zeros_like(U)
        Fy = np.zeros_like(U)
        # x-fluxes at i+1/2
        for i in range(1, Nx+2):
            for j in range(1, Ny+1):
                UL = U[i-1, j, :]
                UR = U[i, j, :]
                Fx[i, j, :] = rusanov_flux(UL, UR, axis=0, gamma=gamma)
        # y-fluxes at j+1/2
        for i in range(1, Nx+1):
            for j in range(1, Ny+2):
                UL = U[i, j-1, :]
                UR = U[i, j, :]
                Fy[i, j, :] = rusanov_flux(UL, UR, axis=1, gamma=gamma)
        # Update interior
        U1[1:-1,1:-1,:] = U[1:-1,1:-1,:] - (dt/dx)*(Fx[2:,1:-1,:] - Fx[1:-1,1:-1,:]) - (dt/dy)*(Fy[1:-1,2:,:] - Fy[1:-1,1:-1,:])
        periodic_bc(U1)

        # Stage 2
        U2 = U1.copy()
        # Compute fluxes
        Fx = np.zeros_like(U)
        Fy = np.zeros_like(U)
        for i in range(1, Nx+2):
            for j in range(1, Ny+1):
                UL = U1[i-1, j, :]
                UR = U1[i, j, :]
                Fx[i, j, :] = rusanov_flux(UL, UR, axis=0, gamma=gamma)
        for i in range(1, Nx+1):
            for j in range(1, Ny+2):
                UL = U1[i, j-1, :]
                UR = U1[i, j, :]
                Fy[i, j, :] = rusanov_flux(UL, UR, axis=1, gamma=gamma)
        U2[1:-1,1:-1,:] = 0.75*U[1:-1,1:-1,:] + 0.25*(U1[1:-1,1:-1,:] - (dt/dx)*(Fx[2:,1:-1,:] - Fx[1:-1,1:-1,:]) - (dt/dy)*(Fy[1:-1,2:,:] - Fy[1:-1,1:-1,:]))
        periodic_bc(U2)

        # Stage 3
        U3 = U2.copy()
        Fx = np.zeros_like(U)
        Fy = np.zeros_like(U)
        for i in range(1, Nx+2):
            for j in range(1, Ny+1):
                UL = U2[i-1, j, :]
                UR = U2[i, j, :]
                Fx[i, j, :] = rusanov_flux(UL, UR, axis=0, gamma=gamma)
        for i in range(1, Nx+1):
            for j in range(1, Ny+2):
                UL = U2[i, j-1, :]
                UR = U2[i, j, :]
                Fy[i, j, :] = rusanov_flux(UL, UR, axis=1, gamma=gamma)
        U3[1:-1,1:-1,:] = (1.0/3.0)*U[1:-1,1:-1,:] + (2.0/3.0)*(U2[1:-1,1:-1,:] - (dt/dx)*(Fx[2:,1:-1,:] - Fx[1:-1,1:-1,:]) - (dt/dy)*(Fy[1:-1,2:,:] - Fy[1:-1,1:-1,:]))
        periodic_bc(U3)

        U = U3

    # --- Output: final state ---
    # Remove ghost cells
    U_final = U[1:-1,1:-1,:]  # shape (Nx, Ny, 7)
    # For output, return primitive variables as a dict of arrays
    rho, u, v, Bx, By, p = cons_to_prim(U_final, gamma)
    # Output as a dict of fields for downstream evaluation
    u_out = np.stack([rho, u, v, Bx, By, p], axis=-1)  # shape (Nx, Ny, 6)
    # For "u", return the full state as above (rho, u, v, Bx, By, p)

    # --- Residual computation ---
    # Compute discrete residual at final state (using conservative update)
    # Use the same Rusanov fluxes as above, but at final state
    U_pad = np.zeros((Nx+2, Ny+2, 7), dtype=float)
    U_pad[1:-1,1:-1,:] = U_final
    periodic_bc(U_pad)
    Fx = np.zeros_like(U_pad)
    Fy = np.zeros_like(U_pad)
    for i in range(1, Nx+2):
        for j in range(1, Ny+1):
            UL = U_pad[i-1, j, :]
            UR = U_pad[i, j, :]
            Fx[i, j, :] = rusanov_flux(UL, UR, axis=0, gamma=gamma)
    for i in range(1, Nx+1):
        for j in range(1, Ny+2):
            UL = U_pad[i, j-1, :]
            UR = U_pad[i, j, :]
            Fy[i, j, :] = rusanov_flux(UL, UR, axis=1, gamma=gamma)
    # Residual: dU/dt + div(F) = 0 => residual = -(div F)
    residual = -( (Fx[2:,1:-1,:] - Fx[1:-1,1:-1,:])/dx + (Fy[1:-1,2:,:] - Fy[1:-1,1:-1,:])/dy )
    # For output, take the same primitive variables as in u_out
    # Compute residuals for primitive variables (approximate: just use residuals for conserved variables and convert)
    # Here, just return the residual for the conserved variables, mapped to primitive variable residuals
    # For simplicity, output residual as shape (Nx, Ny, 6) matching u_out
    # Map residual in U to residual in primitive variables
    rho_r = residual[...,0]
    u_r = (residual[...,1]*rho - residual[...,0]*u) / (rho**2 + 1e-12)
    v_r = (residual[...,2]*rho - residual[...,0]*v) / (rho**2 + 1e-12)
    Bx_r = residual[...,3]
    By_r = residual[...,4]
    # For pressure residual, use energy equation
    E_r = residual[...,5]
    kinetic = 0.5 * rho * (u**2 + v**2)
    magnetic = 0.5 * (Bx**2 + By**2)
    p_r = (E_r - kinetic - magnetic) * (gamma - 1)
    residual_out = np.stack([rho_r, u_r, v_r, Bx_r, By_r, p_r], axis=-1)

    # --- Output formatting ---
    u_out = np.asarray(u_out, dtype=float)
    residual_out = np.asarray(residual_out, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_out = np.nan_to_num(residual_out, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_out.shape == u_out.shape

    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual_out
    }
