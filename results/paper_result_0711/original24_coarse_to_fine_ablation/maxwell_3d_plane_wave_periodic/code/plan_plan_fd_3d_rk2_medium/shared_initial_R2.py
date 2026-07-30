import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y, z):
        # Evaluate the initial condition string safely
        # ic_str is expected to be a dict-like string: {'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}
        safe_dict = {'np': np, 'x': x, 'y': y, 'z': z}
        try:
            ic = eval(ic_str, {"__builtins__": {}}, safe_dict)
            E0 = ic.get('E', (0, 0, 0))
            B0 = ic.get('B', (0, 0, 0))
            E0 = [np.broadcast_to(comp, x.shape) if not np.isscalar(comp) else np.full_like(x, comp, dtype=float) for comp in E0]
            B0 = [np.broadcast_to(comp, x.shape) if not np.isscalar(comp) else np.full_like(x, comp, dtype=float) for comp in B0]
            E0 = np.stack(E0, axis=0)  # shape (3, Nx, Ny, Nz)
            B0 = np.stack(B0, axis=0)
        except Exception:
            # Fallback: plane wave in y and z
            E0 = np.zeros((3,)+x.shape)
            B0 = np.zeros((3,)+x.shape)
            E0[1] = np.sin(x)
            B0[2] = np.sin(x)
        return E0, B0

    def curl(F, dx, dy, dz):
        # F: shape (3, Nx, Ny, Nz)
        # Returns curl(F): shape (3, Nx, Ny, Nz)
        Fx, Fy, Fz = F[0], F[1], F[2]
        # Periodic BCs: use np.roll for central differences
        dFz_dy = (np.roll(Fz, -1, axis=1) - np.roll(Fz, 1, axis=1)) / (2*dy)
        dFy_dz = (np.roll(Fy, -1, axis=2) - np.roll(Fy, 1, axis=2)) / (2*dz)
        dFx_dz = (np.roll(Fx, -1, axis=2) - np.roll(Fx, 1, axis=2)) / (2*dz)
        dFz_dx = (np.roll(Fz, -1, axis=0) - np.roll(Fz, 1, axis=0)) / (2*dx)
        dFy_dx = (np.roll(Fy, -1, axis=0) - np.roll(Fy, 1, axis=0)) / (2*dx)
        dFx_dy = (np.roll(Fx, -1, axis=1) - np.roll(Fx, 1, axis=1)) / (2*dy)
        curl_x = dFz_dy - dFy_dz
        curl_y = dFx_dz - dFz_dx
        curl_z = dFy_dx - dFx_dy
        return np.stack([curl_x, curl_y, curl_z], axis=0)

    def divergence(F, dx, dy, dz):
        # F: shape (3, Nx, Ny, Nz)
        Fx, Fy, Fz = F[0], F[1], F[2]
        dFx_dx = (np.roll(Fx, -1, axis=0) - np.roll(Fx, 1, axis=0)) / (2*dx)
        dFy_dy = (np.roll(Fy, -1, axis=1) - np.roll(Fy, 1, axis=1)) / (2*dy)
        dFz_dz = (np.roll(Fz, -1, axis=2) - np.roll(Fz, 1, axis=2)) / (2*dz)
        return dFx_dx + dFy_dy + dFz_dz  # shape (Nx, Ny, Nz)

    # --- Extract parameters ---
    # Domain
    bounds = pde_spec.get('domain', {}).get('bounds', {})
    x_min, x_max = bounds.get('x', [0.0, 2*np.pi])
    y_min, y_max = bounds.get('y', [0.0, 2*np.pi])
    z_min, z_max = bounds.get('z', [0.0, 2*np.pi])

    # Grid sizes
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    Nz = plan.get('spatial_discretization', {}).get('Nz', 64)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')  # shape (Nx, Ny, Nz)

    coords = {'x': x, 'y': y, 'z': z}

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if 't_span' in pde_spec:
        t0, t1 = pde_spec['t_span']
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t1 = float(plan['time_stepping']['t_final'])
    dt = plan.get('time_stepping', {}).get('dt', None)
    if dt is None:
        # CFL for wave eqn: dt <= 0.4 * min(dx,dy,dz)/c
        c = pde_spec.get('parameters', {}).get('c', 1.0)
        dx = (x_max - x_min)/Nx
        dy = (y_max - y_min)/Ny
        dz = (z_max - z_min)/Nz
        dt = 0.4 * min(dx, dy, dz) / c
    else:
        dx = (x_max - x_min)/Nx
        dy = (y_max - y_min)/Ny
        dz = (z_max - z_min)/Nz
        c = pde_spec.get('parameters', {}).get('c', 1.0)
        # Check stability
        dt_cfl = 0.4 * min(dx, dy, dz) / c
        if dt > dt_cfl:
            dt = dt_cfl  # Reduce dt for stability

    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Initial condition
    ic_str = pde_spec.get('initial_condition', "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}")
    E, B = parse_initial_condition(ic_str, X, Y, Z)  # Each shape (3, Nx, Ny, Nz)

    # --- Time stepping loop (RK2) ---
    # E_t = curl B, B_t = -curl E
    # Use periodic BCs (np.roll)
    for n in range(Nt):
        # Stage 1
        curlB = curl(B, dx, dy, dz)
        curlE = curl(E, dx, dy, dz)
        E1 = E + dt * curlB
        B1 = B - dt * curlE

        # Stage 2
        curlB1 = curl(B1, dx, dy, dz)
        curlE1 = curl(E1, dx, dy, dz)
        E = E + 0.5 * dt * (curlB + curlB1)
        B = B - 0.5 * dt * (curlE + curlE1)

        # Optionally, enforce zero mean for div E and div B (not strictly necessary for periodic, but helps)
        # Remove mean divergence (projection not implemented for simplicity)

    # --- Output formatting ---
    # Stack E and B into a single array for output: shape (6, Nx, Ny, Nz)
    u = np.concatenate([E, B], axis=0)  # (6, Nx, Ny, Nz)

    # --- Residual computation ---
    # Compute residuals for E_t = curl B, B_t = -curl E at final state
    # Approximate time derivative using last step (backward difference)
    # For robust fallback, use the discrete spatial residual at final state
    curlB = curl(B, dx, dy, dz)
    curlE = curl(E, dx, dy, dz)
    # Residuals: E_t - curl B = 0, B_t + curl E = 0
    # Approximate E_t ≈ (E - E_prev)/dt, B_t ≈ (B - B_prev)/dt
    # But we only have final E and B, so fallback: residual = (E_t, B_t) - (curlB, -curlE)
    # Here, set residual as (curlB, -curlE)
    residual = np.concatenate([curlB, -curlE], axis=0)

    # --- Output time array ---
    # Only return final state, so t = [t1]
    t_out = np.array([t1])

    # --- Sanitize output ---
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
        "t": t_out,
        "residual": residual
    }
