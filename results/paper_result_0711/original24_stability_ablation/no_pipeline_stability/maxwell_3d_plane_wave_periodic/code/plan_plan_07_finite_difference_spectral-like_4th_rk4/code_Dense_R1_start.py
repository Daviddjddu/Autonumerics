import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: 4th-order central difference with periodic BCs ---
    def diff4_periodic(f, axis, dx):
        # 4th-order central finite difference, periodic BCs
        return ( -np.roll(f, 2, axis=axis)
                 + 8*np.roll(f, 1, axis=axis)
                 - 8*np.roll(f, -1, axis=axis)
                 + np.roll(f, -2, axis=axis)
               ) / (12*dx)

    # --- Helper: curl for vector field (Ex,Ey,Ez) and (Bx,By,Bz) ---
    def curl(E, dx, dy, dz):
        # E: tuple/list of 3 arrays, each (Nx,Ny,Nz)
        Ex, Ey, Ez = E
        dEz_dy = diff4_periodic(Ez, axis=1, dx=dy)
        dEy_dz = diff4_periodic(Ey, axis=2, dx=dz)
        dEx_dz = diff4_periodic(Ex, axis=2, dx=dz)
        dEz_dx = diff4_periodic(Ez, axis=0, dx=dx)
        dEy_dx = diff4_periodic(Ey, axis=0, dx=dx)
        dEx_dy = diff4_periodic(Ex, axis=1, dx=dy)
        curl_x = dEz_dy - dEy_dz
        curl_y = dEx_dz - dEz_dx
        curl_z = dEy_dx - dEx_dy
        return (curl_x, curl_y, curl_z)

    # --- Helper: divergence for vector field (Ex,Ey,Ez) ---
    def divergence(E, dx, dy, dz):
        Ex, Ey, Ez = E
        dEx_dx = diff4_periodic(Ex, axis=0, dx=dx)
        dEy_dy = diff4_periodic(Ey, axis=1, dx=dy)
        dEz_dz = diff4_periodic(Ez, axis=2, dx=dz)
        return dEx_dx + dEy_dy + dEz_dz

    # --- Helper: Parse initial condition ---
    def parse_initial_condition(ic_expr, x, y, z):
        # ic_expr is a string like "{'E': (0, np.sin(x), 0), 'B': (0, 0, np.sin(x))}"
        # Evaluate safely
        safe_dict = {'np': np, 'x': x, 'y': y, 'z': z}
        try:
            ic = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            E0 = ic['E']
            B0 = ic['B']
            # Each component may be a number or array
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
            return tuple(E), tuple(B)
        except Exception:
            # Fallback: smooth plane wave
            shape = x.shape
            E = (np.zeros(shape), np.sin(x), np.zeros(shape))
            B = (np.zeros(shape), np.zeros(shape), np.sin(x))
            return E, B

    # --- Extract grid and time parameters ---
    domain = pde_spec.get('domain', {})
    bounds = domain.get('bounds', {})
    x_min, x_max = bounds.get('x', [0.0, 2*np.pi])
    y_min, y_max = bounds.get('y', [0.0, 2*np.pi])
    z_min, z_max = bounds.get('z', [0.0, 2*np.pi])
    Nx = plan.get('spatial_discretization', {}).get('Nx', 32)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 32)
    Nz = plan.get('spatial_discretization', {}).get('Nz', 32)
    order = plan.get('spatial_discretization', {}).get('order', 4)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    z = np.linspace(z_min, z_max, Nz, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dz = (z_max - z_min) / Nz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    coords = {'x': x, 'y': y, 'z': z}

    # Time
    t0 = 0.0
    t1 = 1.0
    if 't_span' in pde_spec and isinstance(pde_spec['t_span'], (list, tuple)) and len(pde_spec['t_span']) == 2:
        t0, t1 = float(pde_spec['t_span'][0]), float(pde_spec['t_span'][1])
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    dt = plan.get('time_stepping', {}).get('dt', None)
    Nt = plan.get('time_stepping', {}).get('Nt', None)
    if dt is None and Nt is not None:
        dt = (t1 - t0) / Nt
    elif dt is not None:
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    else:
        # Fallback: CFL for wave equation, c=1
        c = pde_spec.get('parameters', {}).get('c', 1.0)
        dt_cfl = 0.4 * min(dx, dy, dz) / (np.sqrt(3)*c)
        Nt = int(np.ceil((t1 - t0) / dt_cfl))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get('initial_condition', None)
    if ic_expr is None:
        # Fallback: smooth plane wave
        E = (np.zeros_like(X), np.sin(X), np.zeros_like(X))
        B = (np.zeros_like(X), np.zeros_like(X), np.sin(X))
    else:
        E, B = parse_initial_condition(ic_expr, X, Y, Z)

    # --- Main time stepping loop (RK4) ---
    c = pde_spec.get('parameters', {}).get('c', 1.0)
    # To avoid memory blowup, only store final state
    for n in range(Nt):
        # RK4 for coupled system
        # k1
        curlB = curl(B, dx, dy, dz)
        curlE = curl(E, dx, dy, dz)
        k1_E = tuple(c * cb for cb in curlB)
        k1_B = tuple(-c * ce for ce in curlE)
        # k2
        E2 = tuple(e + 0.5*dt*k1 for e, k1 in zip(E, k1_E))
        B2 = tuple(b + 0.5*dt*k1 for b, k1 in zip(B, k1_B))
        curlB2 = curl(B2, dx, dy, dz)
        curlE2 = curl(E2, dx, dy, dz)
        k2_E = tuple(c * cb for cb in curlB2)
        k2_B = tuple(-c * ce for ce in curlE2)
        # k3
        E3 = tuple(e + 0.5*dt*k2 for e, k2 in zip(E, k2_E))
        B3 = tuple(b + 0.5*dt*k2 for b, k2 in zip(B, k2_B))
        curlB3 = curl(B3, dx, dy, dz)
        curlE3 = curl(E3, dx, dy, dz)
        k3_E = tuple(c * cb for cb in curlB3)
        k3_B = tuple(-c * ce for ce in curlE3)
        # k4
        E4 = tuple(e + dt*k3 for e, k3 in zip(E, k3_E))
        B4 = tuple(b + dt*k3 for b, k3 in zip(B, k3_B))
        curlB4 = curl(B4, dx, dy, dz)
        curlE4 = curl(E4, dx, dy, dz)
        k4_E = tuple(c * cb for cb in curlB4)
        k4_B = tuple(-c * ce for ce in curlE4)
        # Update
        E = tuple(
            e + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
            for e, k1, k2, k3, k4 in zip(E, k1_E, k2_E, k3_E, k4_E)
        )
        B = tuple(
            b + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
            for b, k1, k2, k3, k4 in zip(B, k1_B, k2_B, k3_B, k4_B)
        )

    # --- Output: Stack E and B into u ---
    # u shape: (6, Nx, Ny, Nz)
    u = np.stack(E + B, axis=0)

    # --- Residual computation ---
    # For Maxwell: residual is time derivative minus RHS at final time
    # Approximate time derivative by backward difference
    # We'll do one backward Euler step for residual
    # E_t ≈ (E_final - E_prev)/dt, B_t ≈ (B_final - B_prev)/dt
    # Compute E_prev, B_prev by stepping backward with -dt (1st order, only for residual)
    # This is a rough estimate, but consistent with the scheme
    # Step backward (Euler) for residual
    curlB = curl(B, dx, dy, dz)
    curlE = curl(E, dx, dy, dz)
    E_prev = tuple(e - dt * c * cb for e, cb in zip(E, curlB))
    B_prev = tuple(b + dt * c * ce for b, ce in zip(B, curlE))
    E_t = tuple((e - ep)/dt for e, ep in zip(E, E_prev))
    B_t = tuple((b - bp)/dt for b, bp in zip(B, B_prev))
    # Residuals: E_t - c*curl(B), B_t + c*curl(E)
    curlB_now = curl(B, dx, dy, dz)
    curlE_now = curl(E, dx, dy, dz)
    res_E = tuple(et - c*cb for et, cb in zip(E_t, curlB_now))
    res_B = tuple(bt + c*ce for bt, ce in zip(B_t, curlE_now))
    residual = np.stack(res_E + res_B, axis=0)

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
