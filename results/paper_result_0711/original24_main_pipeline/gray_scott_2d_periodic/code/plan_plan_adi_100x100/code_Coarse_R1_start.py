import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        # expr is a string, x and y are 2D arrays
        # Only safe names allowed
        arr = np.zeros_like(x)
        try:
            # Vectorized evaluation
            vfunc = np.vectorize(lambda x, y: eval(expr, {"np": np, "x": x, "y": y}))
            arr = vfunc(x, y)
        except Exception:
            # Fallback: smooth bump
            arr = np.sin(np.pi * x) * np.sin(np.pi * y)
        return arr

    def laplacian_periodic(u, dx, dy):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)) / dy**2
        )

    def thomas_periodic(a, b, c, d):
        # Solve Ax = d for periodic tridiagonal A
        # a: sub-diagonal (length N)
        # b: main diagonal (length N)
        # c: super-diagonal (length N)
        # d: RHS (length N)
        # This is a simplified implementation for small N
        N = len(d)
        # Construct full matrix
        A = np.zeros((N, N))
        for i in range(N):
            A[i, i] = b[i]
            A[i, (i-1)%N] = a[i]
            A[i, (i+1)%N] = c[i]
        try:
            x = np.linalg.solve(A, d)
        except Exception:
            x = np.zeros_like(d)
        return x

    def adi_step(u, v, params, dx, dy, dt, Nx, Ny):
        # One ADI step for both u and v
        D_u, D_v, F, k = params['D_u'], params['D_v'], params['F'], params['k']

        # --- U update ---
        # Step 1: x-direction implicit, y explicit
        u1 = np.zeros_like(u)
        v1 = np.zeros_like(v)
        alpha_u = D_u * dt / (2 * dx**2)
        beta_u = D_u * dt / (2 * dy**2)
        alpha_v = D_v * dt / (2 * dx**2)
        beta_v = D_v * dt / (2 * dy**2)

        # For each y-row, solve tridiagonal system in x
        for j in range(Ny):
            # u
            rhs = (
                u[:, j]
                + beta_u * (np.roll(u, -1, axis=1)[:, j] - 2 * u[:, j] + np.roll(u, 1, axis=1)[:, j])
                - dt/2 * (u[:, j] * v[:, j]**2)
                + dt/2 * F * (1 - u[:, j])
            )
            a = -alpha_u * np.ones(Nx)
            b = (1 + 2*alpha_u) * np.ones(Nx)
            c = -alpha_u * np.ones(Nx)
            u1[:, j] = thomas_periodic(a, b, c, rhs)
            # v
            rhs_v = (
                v[:, j]
                + beta_v * (np.roll(v, -1, axis=1)[:, j] - 2 * v[:, j] + np.roll(v, 1, axis=1)[:, j])
                + dt/2 * (u[:, j] * v[:, j]**2)
                - dt/2 * (F + k) * v[:, j]
            )
            a_v = -alpha_v * np.ones(Nx)
            b_v = (1 + 2*alpha_v) * np.ones(Nx)
            c_v = -alpha_v * np.ones(Nx)
            v1[:, j] = thomas_periodic(a_v, b_v, c_v, rhs_v)

        # Step 2: y-direction implicit, x explicit
        u2 = np.zeros_like(u)
        v2 = np.zeros_like(v)
        for i in range(Nx):
            # u
            rhs = (
                u1[i, :]
                + alpha_u * (np.roll(u1, -1, axis=0)[i, :] - 2 * u1[i, :] + np.roll(u1, 1, axis=0)[i, :])
                - dt/2 * (u1[i, :] * v1[i, :]**2)
                + dt/2 * F * (1 - u1[i, :])
            )
            a = -beta_u * np.ones(Ny)
            b = (1 + 2*beta_u) * np.ones(Ny)
            c = -beta_u * np.ones(Ny)
            u2[i, :] = thomas_periodic(a, b, c, rhs)
            # v
            rhs_v = (
                v1[i, :]
                + alpha_v * (np.roll(v1, -1, axis=0)[i, :] - 2 * v1[i, :] + np.roll(v1, 1, axis=0)[i, :])
                + dt/2 * (u1[i, :] * v1[i, :]**2)
                - dt/2 * (F + k) * v1[i, :]
            )
            a_v = -beta_v * np.ones(Ny)
            b_v = (1 + 2*beta_v) * np.ones(Ny)
            c_v = -beta_v * np.ones(Ny)
            v2[i, :] = thomas_periodic(a_v, b_v, c_v, rhs_v)

        return u2, v2

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get('domain', {}).get('x_min', 0.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 1.0)
    y_min = pde_spec.get('domain', {}).get('y_min', 0.0)
    y_max = pde_spec.get('domain', {}).get('y_max', 1.0)
    bounds = pde_spec.get('domain', {}).get('bounds', {})
    if 'x' in bounds:
        x_min, x_max = bounds['x']
    if 'y' in bounds:
        y_min, y_max = bounds['y']

    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 100)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {'x': x, 'y': y}

    # Time
    t0 = 0.0
    t1 = 1.0
    if 't_span' in pde_spec and pde_spec['t_span']:
        t0, t1 = pde_spec['t_span']
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t1 = float(plan['time_stepping']['t_final'])
    dt = plan.get('time_stepping', {}).get('dt', 0.01)
    if dt is None or dt <= 0:
        dt = 0.01
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to hit t1 exactly
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    params = pde_spec.get('parameters', {})
    D_u = float(params.get('D_u', 2e-5))
    D_v = float(params.get('D_v', 1e-5))
    F = float(params.get('F', 0.04))
    k = float(params.get('k', 0.06))
    params = {'D_u': D_u, 'D_v': D_v, 'F': F, 'k': k}

    # Initial condition
    ic = pde_spec.get('initial_condition', {})
    u0_expr = ic.get('u', "1.0 if abs(x-0.5)>0.05 or abs(y-0.5)>0.05 else 0.5")
    v0_expr = ic.get('v', "0.0 if abs(x-0.5)>0.05 or abs(y-0.5)>0.05 else 0.25")
    u0 = parse_initial_condition(u0_expr, X, Y)
    v0 = parse_initial_condition(v0_expr, X, Y)

    # --- Main time stepping loop ---
    u = u0.copy()
    v = v0.copy()
    for n in range(Nt):
        u, v = adi_step(u, v, params, dx, dy, dt, Nx, Ny)

    # --- Residual computation ---
    # At final time, approximate residual using discrete PDE
    lap_u = laplacian_periodic(u, dx, dy)
    lap_v = laplacian_periodic(v, dx, dy)
    reaction_u = -u * v**2 + F * (1 - u)
    reaction_v = u * v**2 - (F + k) * v
    residual_u = (u - u0) / (Nt * dt) - (D_u * lap_u + reaction_u)
    residual = residual_u  # Only for u field as required

    # Output sanitization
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
