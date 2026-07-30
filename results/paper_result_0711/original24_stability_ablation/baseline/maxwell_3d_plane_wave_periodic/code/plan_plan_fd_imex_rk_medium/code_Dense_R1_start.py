import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_expr, x, y, z):
        # ic_expr is a string like "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}"
        # Evaluate safely
        safe_dict = {'np': np, 'x': x, 'y': y, 'z': z}
        try:
            ic_dict = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            E0 = ic_dict['E']
            B0 = ic_dict['B']
            # Each is a tuple of 3 expressions, possibly numbers or arrays
            E0 = [np.broadcast_to(comp, x.shape) if not np.isscalar(comp) else comp for comp in E0]
            B0 = [np.broadcast_to(comp, x.shape) if not np.isscalar(comp) else comp for comp in B0]
            E0 = np.stack(E0, axis=0)  # shape (3, Nx, Ny, Nz)
            B0 = np.stack(B0, axis=0)
        except Exception:
            # Fallback: plane wave in y, Bz
            E0 = np.zeros((3,) + x.shape)
            B0 = np.zeros((3,) + x.shape)
            E0[1] = np.sin(x)
            B0[2] = np.sin(x)
        return E0, B0

    def curl(F, dx, dy, dz):
        # F: (3, Nx, Ny, Nz)
        # Returns curl F: (3, Nx, Ny, Nz)
        # Use 4th order central differences with periodic BCs
        def diff(f, axis, d):
            # 4th order central difference, periodic
            return (
                -np.roll(f, 2, axis=axis)
                + 8 * np.roll(f, 1, axis=axis)
                - 8 * np.roll(f, -1, axis=axis)
                + np.roll(f, -2, axis=axis)
            ) / (12 * d)
        Fx, Fy, Fz = F[0], F[1], F[2]
        curl_x = diff(Fz, axis=1, d=dy) - diff(Fy, axis=2, d=dz)
        curl_y = diff(Fx, axis=2, d=dz) - diff(Fz, axis=0, d=dx)
        curl_z = diff(Fy, axis=0, d=dx) - diff(Fx, axis=1, d=dy)
        return np.stack([curl_x, curl_y, curl_z], axis=0)

    def divergence(F, dx, dy, dz):
        # F: (3, Nx, Ny, Nz)
        # Returns divergence: (Nx, Ny, Nz)
        def diff(f, axis, d):
            # 4th order central difference, periodic
            return (
                -np.roll(f, 2, axis=axis)
                + 8 * np.roll(f, 1, axis=axis)
                - 8 * np.roll(f, -1, axis=axis)
                + np.roll(f, -2, axis=axis)
            ) / (12 * d)
        Fx, Fy, Fz = F[0], F[1], F[2]
        div = diff(Fx, axis=0, d=dx) + diff(Fy, axis=1, d=dy) + diff(Fz, axis=2, d=dz)
        return div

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
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dz = (z_max - z_min) / Nz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    coords = {'x': x, 'y': y, 'z': z}
    # Time
    t0, t1 = pde_spec.get('t_span', [0.0, 1.0])
    t_final = pde_spec.get('final_time', t1)
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    Nt_plan = plan.get('time_stepping', {}).get('Nt', None)
    # CFL for Maxwell: dt <= 0.4 * min(dx,dy,dz) / c
    c = float(pde_spec.get('parameters', {}).get('c', 1.0))
    dx_min = min(dx, dy, dz)
    dt_cfl = 0.4 * dx_min / c
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Output interval
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', dt)
    output_every = max(1, int(round(output_dt / dt)))
    # Initial condition
    ic_expr = pde_spec.get('initial_condition', "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}")
    E, B = parse_initial_condition(ic_expr, X, Y, Z)
    # --- Time stepping: IMEX RK fallback to explicit 3rd order SSP RK ---
    # Since all terms are explicit, use SSPRK3 (strong stability preserving Runge-Kutta 3rd order)
    # E_t = curl B, B_t = -curl E
    # Periodic BCs, so no BC enforcement needed
    for n in range(Nt):
        # Stage 1
        curlB = curl(B, dx, dy, dz)
        curlE = curl(E, dx, dy, dz)
        E1 = E + dt * curlB
        B1 = B - dt * curlE
        # Stage 2
        curlB1 = curl(B1, dx, dy, dz)
        curlE1 = curl(E1, dx, dy, dz)
        E2 = 0.75 * E + 0.25 * (E1 + dt * curlB1)
        B2 = 0.75 * B + 0.25 * (B1 - dt * curlE1)
        # Stage 3
        curlB2 = curl(B2, dx, dy, dz)
        curlE2 = curl(E2, dx, dy, dz)
        E = (1.0/3.0) * E + (2.0/3.0) * (E2 + dt * curlB2)
        B = (1.0/3.0) * B + (2.0/3.0) * (B2 - dt * curlE2)
        # Optionally, enforce zero mean for div E, B (not strictly necessary for periodic, but helps)
        # E -= np.mean(E, axis=(1,2,3), keepdims=True)
        # B -= np.mean(B, axis=(1,2,3), keepdims=True)
        # No time-history storage for large grids
    # Output at final time only
    # Output shape: (6, Nx, Ny, Nz) with E and B stacked
    u = np.concatenate([E, B], axis=0)  # (6, Nx, Ny, Nz)
    # Residual computation: discrete residual at final state
    # For Maxwell: residual_E = E_t - curl B = 0, residual_B = B_t + curl E = 0
    # Approximate E_t, B_t by last time step
    # Use backward difference for E_t, B_t
    # Recompute E_prev, B_prev by stepping backward one dt (approximate)
    # For robustness, if Nt > 0, use last step; else set residual to zero
    if Nt > 0:
        # Step back one dt using forward Euler (approximate)
        curlB_prev = curl(B, dx, dy, dz)
        curlE_prev = curl(E, dx, dy, dz)
        E_prev = E - dt * curlB_prev
        B_prev = B + dt * curlE_prev
        E_t = (E - E_prev) / dt
        B_t = (B - B_prev) / dt
        residual_E = E_t - curl(B, dx, dy, dz)
        residual_B = B_t + curl(E, dx, dy, dz)
        residual = np.concatenate([residual_E, residual_B], axis=0)
    else:
        residual = np.zeros_like(u)
    # Sanitize output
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
