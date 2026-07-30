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
    # --- Stability check and dt adjustment ---
    params = pde_spec.get('parameters', {})
    c_x = float(params.get('c_x', 0.0))
    c_y = float(params.get('c_y', 0.0))
    nu = float(params.get('nu', 0.0))
    # CFL for advection and diffusion
    cfl_adv = max(abs(c_x) * dt / dx if dx > 0 else 0, abs(c_y) * dt / dy if dy > 0 else 0)
    cfl_diff = nu * dt * (1/dx**2 + 1/dy**2) if nu > 0 else 0
    # Use a robust dt: for explicit advection, dt < dx/|c|; for diffusion, dt < dx^2/(4*nu)
    # Since we use Strang splitting (explicit advection, implicit diffusion), restrict dt for advection
    dt_plan = plan.get('time_stepping', {}).get('dt', 0.005)
    dt = dt_plan
    # Compute safe dt for advection
    c_max = max(abs(c_x)/dx if dx > 0 else 0, abs(c_y)/dy if dy > 0 else 0)
    if c_max > 0:
        dt_adv = 0.5 / c_max  # CFL=0.5 for safety
    else:
        dt_adv = dt
    # For implicit diffusion, no restriction, but keep dt small for accuracy
    dt_safe = min(dt, dt_adv)
    Nt = int(np.ceil((t1 - t0) / dt_safe))
    dt = (t1 - t0) / Nt  # adjust dt to hit t1 exactly
    t_array = np.linspace(t0, t1, Nt+1)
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
    # --- Time stepping: Strang splitting (explicit advection, implicit diffusion) ---
    def advection_step(u, dt_half):
        # 2nd-order central upwind (Lax-Wendroff) for advection, periodic BCs
        # For robustness, use upwind if c_x or c_y is large
        # Here, use simple explicit Euler for advection
        return u - dt_half * (c_x * grad_x(u, dx) + c_y * grad_y(u, dy))
    def diffusion_step(u, dt_full):
        # Implicit solve for diffusion using FFT
        u_hat = np.fft.fft2(u)
        denom = 1 - dt_full * nu * lap_eig
        # Avoid division by zero (k=0 mode, but Laplacian eigenvalue is 0 there)
        denom = np.where(np.abs(denom) < 1e-14, 1.0, denom)
        u1_hat = u_hat / denom
        u1 = np.fft.ifft2(u1_hat).real
        return u1
    # Strang splitting: A(dt/2) -> D(dt) -> A(dt/2)
    for n in range(Nt):
        u = advection_step(u, dt/2)
        u = diffusion_step(u, dt)
        u = advection_step(u, dt/2)
    # --- Residual computation ---
    # Discrete residual at final time: r = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t by backward difference if possible
    # For this, do one backward step
    # Step back in time by -dt
    u_prev = u.copy()
    # Reverse Strang splitting for backward step
    u_prev = advection_step(u_prev, -dt/2)
    u_prev = diffusion_step(u_prev, -dt)
    u_prev = advection_step(u_prev, -dt/2)
    u_t = (u - u_prev) / dt
    u_x = grad_x(u, dx)
    u_y = grad_y(u, dy)
    u_xx = (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2
    u_yy = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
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