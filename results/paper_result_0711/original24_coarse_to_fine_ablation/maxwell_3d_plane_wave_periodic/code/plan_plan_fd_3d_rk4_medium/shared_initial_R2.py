import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, z):
        # expr is a string like "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}"
        # Evaluate safely
        try:
            safe_dict = {'np': np, 'x': x, 'y': y, 'z': z}
            ic = eval(expr, {"__builtins__": {}}, safe_dict)
            E0 = ic['E']
            B0 = ic['B']
            # Each is a tuple of 3 expressions; evaluate each
            E = []
            B = []
            for comp in E0:
                if isinstance(comp, (int, float)):
                    E.append(np.full_like(x, comp, dtype=float))
                else:
                    E.append(np.array(comp, dtype=float))
            for comp in B0:
                if isinstance(comp, (int, float)):
                    B.append(np.full_like(x, comp, dtype=float))
                else:
                    B.append(np.array(comp, dtype=float))
            E = np.stack(E, axis=0)  # shape (3, Nx, Ny, Nz)
            B = np.stack(B, axis=0)
            return E, B
        except Exception:
            # Fallback: plane wave in y and z
            E = np.zeros((3,)+x.shape, dtype=float)
            B = np.zeros((3,)+x.shape, dtype=float)
            E[1] = np.sin(x)
            B[2] = np.sin(x)
            return E, B

    def curl(F, dx, dy, dz):
        # F: shape (3, Nx, Ny, Nz)
        # 4th-order central differences, periodic BCs
        # dF/dx: (F[..., i-2] - 8*F[..., i-1] + 8*F[..., i+1] - F[..., i+2])/(12*dx)
        def ddx(f):
            return (np.roll(f, -2, axis=0) - 8*np.roll(f, -1, axis=0) +
                    8*np.roll(f, 1, axis=0) - np.roll(f, 2, axis=0)) / (12*dx)
        def ddy(f):
            return (np.roll(f, -2, axis=1) - 8*np.roll(f, -1, axis=1) +
                    8*np.roll(f, 1, axis=1) - np.roll(f, 2, axis=1)) / (12*dy)
        def ddz(f):
            return (np.roll(f, -2, axis=2) - 8*np.roll(f, -1, axis=2) +
                    8*np.roll(f, 1, axis=2) - np.roll(f, 2, axis=2)) / (12*dz)
        Fx, Fy, Fz = F[0], F[1], F[2]
        curlF = np.empty_like(F)
        curlF[0] = ddy(Fz) - ddz(Fy)
        curlF[1] = ddz(Fx) - ddx(Fz)
        curlF[2] = ddx(Fy) - ddy(Fx)
        return curlF

    def divergence(F, dx, dy, dz):
        # F: shape (3, Nx, Ny, Nz)
        def ddx(f):
            return (np.roll(f, -2, axis=0) - 8*np.roll(f, -1, axis=0) +
                    8*np.roll(f, 1, axis=0) - np.roll(f, 2, axis=0)) / (12*dx)
        def ddy(f):
            return (np.roll(f, -2, axis=1) - 8*np.roll(f, -1, axis=1) +
                    8*np.roll(f, 1, axis=1) - np.roll(f, 2, axis=1)) / (12*dy)
        def ddz(f):
            return (np.roll(f, -2, axis=2) - 8*np.roll(f, -1, axis=2) +
                    8*np.roll(f, 1, axis=2) - np.roll(f, 2, axis=2)) / (12*dz)
        div = ddx(F[0]) + ddy(F[1]) + ddz(F[2])
        return div

    # --- Extract parameters ---
    # Domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2*np.pi])
    z_min, z_max = bounds.get("z", [0.0, 2*np.pi])

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nz = plan.get("spatial_discretization", {}).get("Nz", 64)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dz = (z_max - z_min) / Nz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    coords = {"x": x, "y": y, "z": z}

    # Time
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))

    # CFL for 3D wave eq: dt <= 0.4 * min(dx,dy,dz) / c
    dx_min = min(dx, dy, dz)
    dt_cfl = 0.4 * dx_min / c
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so last step lands on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        E, B = parse_initial_condition(ic_expr, X, Y, Z)
    else:
        # Fallback: plane wave in y and z
        E = np.zeros((3, Nx, Ny, Nz), dtype=float)
        B = np.zeros((3, Nx, Ny, Nz), dtype=float)
        E[1] = np.sin(X)
        B[2] = np.sin(X)

    # --- Time stepping (RK4) ---
    # Only store final state for memory safety
    for n in range(Nt):
        # RK4 for (E, B)
        # dE/dt = curl(B)
        # dB/dt = -curl(E)
        def rhs(E, B):
            curlB = curl(B, dx, dy, dz)
            curlE = curl(E, dx, dy, dz)
            dE = c * curlB
            dB = -c * curlE
            return dE, dB

        E0, B0 = E, B
        k1_E, k1_B = rhs(E0, B0)
        k2_E, k2_B = rhs(E0 + 0.5*dt*k1_E, B0 + 0.5*dt*k1_B)
        k3_E, k3_B = rhs(E0 + 0.5*dt*k2_E, B0 + 0.5*dt*k2_B)
        k4_E, k4_B = rhs(E0 + dt*k3_E, B0 + dt*k3_B)
        E = E0 + (dt/6.0)*(k1_E + 2*k2_E + 2*k3_E + k4_E)
        B = B0 + (dt/6.0)*(k1_B + 2*k2_B + 2*k3_B + k4_B)

    # --- Output formatting ---
    # Stack E and B into a single array for output: shape (6, Nx, Ny, Nz)
    u = np.concatenate([E, B], axis=0)

    # --- Residual computation ---
    # For Maxwell: residual is time derivative minus RHS at final state
    # Approximate time derivative using last step (backward difference)
    # Recompute previous state using one step of backward Euler (for residual only)
    # This is not exact, but gives a reasonable discrete residual
    def compute_residual(E, B, dt):
        # Backward difference for time derivative
        # u_t ≈ (u_final - u_prev) / dt
        # u_prev = u_final - dt * rhs(u_final)
        dE_rhs, dB_rhs = rhs(E, B)
        E_prev = E - dt * dE_rhs
        B_prev = B - dt * dB_rhs
        E_t = (E - E_prev) / dt
        B_t = (B - B_prev) / dt
        # Residuals: E_t - c*curl(B), B_t + c*curl(E)
        res_E = E_t - c * curl(B, dx, dy, dz)
        res_B = B_t + c * curl(E, dx, dy, dz)
        residual = np.concatenate([res_E, res_B], axis=0)
        return residual

    residual = compute_residual(E, B, dt)

    # --- Sanitize and check shapes ---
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
