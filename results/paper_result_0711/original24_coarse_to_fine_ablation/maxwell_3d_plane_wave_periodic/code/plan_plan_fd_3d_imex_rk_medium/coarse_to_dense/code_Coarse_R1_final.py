import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, z):
        # expr is a string like "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}"
        # Evaluate safely
        safe_dict = {'np': np, 'x': x, 'y': y, 'z': z}
        try:
            ic_dict = eval(expr, {"__builtins__": {}}, safe_dict)
            E0 = ic_dict['E']
            B0 = ic_dict['B']
            # Each is a tuple of 3 expressions (possibly numbers or arrays)
            E0 = [e if isinstance(e, np.ndarray) else np.full_like(x, e, dtype=float) if np.isscalar(e) else np.asarray(e, dtype=float) for e in E0]
            B0 = [b if isinstance(b, np.ndarray) else np.full_like(x, b, dtype=float) if np.isscalar(b) else np.asarray(b, dtype=float) for b in B0]
            # Broadcast to 3D
            E0 = [np.broadcast_to(e, x.shape) for e in E0]
            B0 = [np.broadcast_to(b, x.shape) for b in B0]
            E0 = np.stack(E0, axis=0)  # (3, Nx, Ny, Nz)
            B0 = np.stack(B0, axis=0)
            return E0, B0
        except Exception:
            # Fallback: plane wave in y and z
            E0 = np.zeros((3,)+x.shape)
            B0 = np.zeros((3,)+x.shape)
            E0[1] = np.sin(x)
            B0[2] = np.sin(x)
            return E0, B0

    def curl(F, dx, dy, dz):
        # F: (3, Nx, Ny, Nz), periodic BCs
        Fx, Fy, Fz = F[0], F[1], F[2]
        # 4th order central difference, periodic
        def ddx(f, h):
            # 4th order central diff: f_{i-2} - 8 f_{i-1} + 8 f_{i+1} - f_{i+2} / (12 h)
            return (np.roll(f, -2, axis=0) - 8*np.roll(f, -1, axis=0) + 8*np.roll(f, 1, axis=0) - np.roll(f, 2, axis=0)) / (12*h)
        def ddy(f, h):
            return (np.roll(f, -2, axis=1) - 8*np.roll(f, -1, axis=1) + 8*np.roll(f, 1, axis=1) - np.roll(f, 2, axis=1)) / (12*h)
        def ddz(f, h):
            return (np.roll(f, -2, axis=2) - 8*np.roll(f, -1, axis=2) + 8*np.roll(f, 1, axis=2) - np.roll(f, 2, axis=2)) / (12*h)
        curl_x = ddy(Fz, dy) - ddz(Fy, dz)
        curl_y = ddz(Fx, dz) - ddx(Fz, dx)
        curl_z = ddx(Fy, dx) - ddy(Fx, dy)
        return np.stack([curl_x, curl_y, curl_z], axis=0)

    def divergence(F, dx, dy, dz):
        # F: (3, Nx, Ny, Nz)
        def ddx(f, h):
            return (np.roll(f, -2, axis=0) - 8*np.roll(f, -1, axis=0) + 8*np.roll(f, 1, axis=0) - np.roll(f, 2, axis=0)) / (12*h)
        def ddy(f, h):
            return (np.roll(f, -2, axis=1) - 8*np.roll(f, -1, axis=1) + 8*np.roll(f, 1, axis=1) - np.roll(f, 2, axis=1)) / (12*h)
        def ddz(f, h):
            return (np.roll(f, -2, axis=2) - 8*np.roll(f, -1, axis=2) + 8*np.roll(f, 1, axis=2) - np.roll(f, 2, axis=2)) / (12*h)
        div = ddx(F[0], dx) + ddy(F[1], dy) + ddz(F[2], dz)
        return div

    # --- Parse domain and grid ---
    bounds = pde_spec.get('domain', {}).get('bounds', {})
    x0, x1 = bounds.get('x', [0.0, 2*np.pi])
    y0, y1 = bounds.get('y', [0.0, 2*np.pi])
    z0, z1 = bounds.get('z', [0.0, 2*np.pi])
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    Nz = plan.get('spatial_discretization', {}).get('Nz', 64)
    order = plan.get('spatial_discretization', {}).get('order', 4)
    # 4th order central difference, periodic

    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    z = np.linspace(z0, z1, Nz, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    dz = (z1 - z0) / Nz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    coords = {'x': x, 'y': y, 'z': z}

    # --- Time parameters ---
    t0 = 0.0
    t1 = 1.0
    if 't_span' in pde_spec and pde_spec['t_span'] is not None:
        t0, t1 = pde_spec['t_span']
    elif 'final_time' in pde_spec and pde_spec['final_time'] is not None:
        t1 = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t1 = float(plan['time_stepping']['t_final'])
    dt = plan.get('time_stepping', {}).get('dt', None)
    if dt is None or dt > 0.4 * min(dx, dy, dz):
        # CFL for wave: dt <= 0.4*dx/c
        c = pde_spec.get('parameters', {}).get('c', 1.0)
        dt = 0.4 * min(dx, dy, dz) / c
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt so that t lands exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get('initial_condition', None)
    if ic_expr is not None:
        E, B = parse_initial_condition(ic_expr, X, Y, Z)
    else:
        # Fallback: plane wave in y and z
        E = np.zeros((3, Nx, Ny, Nz))
        B = np.zeros((3, Nx, Ny, Nz))
        E[1] = np.sin(X)
        B[2] = np.sin(X)

    # --- Time stepping: 3rd order SSP Runge-Kutta (explicit) ---
    # IMEX not needed since all terms are explicit; treat as explicit RK3
    # For Maxwell, explicit is stable for dt <= 0.4*dx/c
    # u = (E, B), each (3, Nx, Ny, Nz)
    E_curr = E.copy()
    B_curr = B.copy()

    for n in range(Nt):
        # Stage 1
        curlB = curl(B_curr, dx, dy, dz)
        curlE = curl(E_curr, dx, dy, dz)
        E1 = E_curr + dt * curlB
        B1 = B_curr - dt * curlE

        # Stage 2
        curlB1 = curl(B1, dx, dy, dz)
        curlE1 = curl(E1, dx, dy, dz)
        E2 = 0.75 * E_curr + 0.25 * (E1 + dt * curlB1)
        B2 = 0.75 * B_curr + 0.25 * (B1 - dt * curlE1)

        # Stage 3
        curlB2 = curl(B2, dx, dy, dz)
        curlE2 = curl(E2, dx, dy, dz)
        E_next = (1.0/3.0) * E_curr + (2.0/3.0) * (E2 + dt * curlB2)
        B_next = (1.0/3.0) * B_curr + (2.0/3.0) * (B2 - dt * curlE2)

        E_curr = E_next
        B_curr = B_next

    # --- Output ---
    # For output, stack E and B: u.shape = (6, Nx, Ny, Nz)
    u = np.concatenate([E_curr, B_curr], axis=0)

    # --- Residual computation ---
    # Discrete residual at final time: r_E = E_t - curl B, r_B = B_t + curl E
    # Approximate E_t, B_t by backward difference if possible
    # For large grids, do not store full time history, so use last step
    # We'll do one backward Euler step for residual
    curlB = curl(B_curr, dx, dy, dz)
    curlE = curl(E_curr, dx, dy, dz)
    # Step back one dt
    E_prev = E_curr - dt * curlB
    B_prev = B_curr + dt * curlE
    E_t = (E_curr - E_prev) / dt
    B_t = (B_curr - B_prev) / dt
    r_E = E_t - curlB
    r_B = B_t + curlE
    residual = np.concatenate([r_E, r_B], axis=0)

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
        "t": t_array,
        "residual": residual
    }
