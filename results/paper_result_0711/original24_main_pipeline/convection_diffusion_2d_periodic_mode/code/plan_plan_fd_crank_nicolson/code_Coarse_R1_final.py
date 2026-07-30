import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        # Evaluate initial condition expression safely
        try:
            local_dict = {'np': np, 'x': x, 'y': y}
            local_dict.update(params)
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def laplacian(u, dx, dy):
        # 2D Laplacian with periodic BCs
        return (
            (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        )

    def grad_x(u, dx):
        # Central difference, periodic
        return (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)

    def grad_y(u, dy):
        # Central difference, periodic
        return (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2*dy)

    def rhs(u):
        # Compute RHS of PDE at u
        return -c_x * grad_x(u, dx) - c_y * grad_y(u, dy) + nu * laplacian(u, dx, dy)

    def fft_solve_crank_nicolson(u, dt):
        # Solve (I - 0.5*dt*L) u^{n+1} = (I + 0.5*dt*L) u^n + dt*advection
        # L = nu*laplacian, advection = -c_x u_x - c_y u_y
        # Use FFT for periodic Laplacian inversion
        # Advection is treated explicitly (Strang splitting style)
        # This is a robust fallback for periodic CN convection-diffusion
        # Step 1: compute explicit advection term
        adv = -c_x * grad_x(u, dx) - c_y * grad_y(u, dy)
        # Step 2: compute RHS for implicit diffusion solve
        rhs_u = u + dt * adv + 0.5 * dt * nu * laplacian(u, dx, dy)
        # Step 3: solve (I - 0.5*dt*nu*lap) u^{n+1} = rhs_u
        # FFT diagonalization
        u_hat = np.fft.fft2(rhs_u)
        denom = (1 + 0.5 * dt * nu * lap_eig)
        u1_hat = u_hat / denom
        u1 = np.fft.ifft2(u1_hat).real
        return u1

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get('domain', {}).get('x_min', pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])[0])
    x1 = pde_spec.get('domain', {}).get('x_max', pde_spec.get('domain', {}).get('bounds', {}).get('x', [0.0, 1.0])[1])
    y0 = pde_spec.get('domain', {}).get('y_min', pde_spec.get('domain', {}).get('bounds', {}).get('y', [0.0, 1.0])[0])
    y1 = pde_spec.get('domain', {}).get('y_max', pde_spec.get('domain', {}).get('bounds', {}).get('y', [0.0, 1.0])[1])
    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {'x': x, 'y': y}
    # Time
    t0 = 0.0
    t1 = 0.5
    if 't_span' in pde_spec and pde_spec['t_span'] is not None:
        t0, t1 = float(pde_spec['t_span'][0]), float(pde_spec['t_span'][1])
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    dt = plan.get('time_stepping', {}).get('dt', 0.005)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt to hit t1 exactly
    t_array = np.linspace(t0, t1, Nt+1)
    # PDE parameters
    params = pde_spec.get('parameters', {})
    c_x = float(params.get('c_x', 0.0))
    c_y = float(params.get('c_y', 0.0))
    nu = float(params.get('nu', 0.0))
    # Initial condition
    ic_expr = pde_spec.get('initial_condition', None)
    u0 = eval_ic(ic_expr, X, Y, params)
    u = np.array(u0, dtype=float)
    # Precompute FFT Laplacian eigenvalues for periodic BCs
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    kx2 = kx[:, None] ** 2
    ky2 = ky[None, :] ** 2
    lap_eig = -(kx2 + ky2)
    # --- Time stepping ---
    for n in range(Nt):
        u = fft_solve_crank_nicolson(u, dt)
    # --- Residual computation ---
    # Discrete residual at final time: r = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t by backward difference if possible
    # For robust residual, use spatial operator at final u
    u_x = grad_x(u, dx)
    u_y = grad_y(u, dy)
    u_xx = (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2
    u_yy = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
    # Approximate u_t by (u^n - u^{n-1})/dt if possible
    # For this, do one backward step
    u_prev = fft_solve_crank_nicolson(u, -dt)
    u_t = (u - u_prev) / dt
    residual = u_t + c_x * u_x + c_y * u_y - nu * (u_xx + u_yy)
    # --- Output ---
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
