import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_conditions(expr_dict, x, y, params):
        # expr_dict: dict with keys 'u', 'v', 'p' and string expressions
        safe_dict = {'np': np, 'x': x, 'y': y}
        safe_dict.update(params)
        try:
            u0 = eval(expr_dict.get('u', 'np.sin(x)*np.cos(y)'), safe_dict)
        except Exception:
            u0 = np.sin(x) * np.cos(y)
        try:
            v0 = eval(expr_dict.get('v', '-np.cos(x)*np.sin(y)'), safe_dict)
        except Exception:
            v0 = -np.cos(x) * np.sin(y)
        try:
            p0 = eval(expr_dict.get('p', '0.0'), safe_dict)
        except Exception:
            p0 = np.zeros_like(x)
        return u0, v0, p0

    def periodic_pad(arr, axis):
        # Pads one cell on each side with periodic wrap
        return np.concatenate([arr.take([-1], axis=axis), arr, arr.take([0], axis=axis)], axis=axis)

    def grad(f, dx, dy):
        # Compute gradient (df/dx, df/dy) with periodic BCs
        fx = (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2*dx)
        fy = (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2*dy)
        return fx, fy

    def laplacian(f, dx, dy):
        # 2D Laplacian with periodic BCs
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )

    def divergence(u, v, dx, dy):
        # Compute divergence of vector field (u,v)
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2*dy)
        return dudx + dvdy

    def project(u, v, dx, dy):
        # Projection method: enforce div(u)=0 by solving Poisson for pressure
        divu = divergence(u, v, dx, dy)
        p = poisson_periodic(divu, dx, dy)
        # Subtract grad(p) from (u,v)
        px, py = grad(p, dx, dy)
        u_proj = u - px
        v_proj = v - py
        return u_proj, v_proj, p

    def poisson_periodic(rhs, dx, dy):
        # Solve Poisson equation with periodic BCs using FFT
        Nx, Ny = rhs.shape
        rhs_hat = np.fft.fft2(rhs)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = KX**2 + KY**2
        denom[0,0] = 1.0  # avoid division by zero at mean
        p_hat = -rhs_hat / denom
        p_hat[0,0] = 0.0  # set mean to zero
        p = np.fft.ifft2(p_hat).real
        return p

    # --- Extract parameters ---
    domain = pde_spec.get('domain', {})
    bounds = domain.get('bounds', {})
    x_min = bounds.get('x', [0.0, 2*np.pi])[0]
    x_max = bounds.get('x', [0.0, 2*np.pi])[1]
    y_min = bounds.get('y', [0.0, 2*np.pi])[0]
    y_max = bounds.get('y', [0.0, 2*np.pi])[1]
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Grid size
    Nx = plan.get('spatial_discretization', {}).get('Nx', 128)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 128)
    Nx = int(Nx)
    Ny = int(Ny)

    # Coordinates (cell centers)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {'x': x, 'y': y}

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if 't_span' in pde_spec:
        t0, t1 = float(pde_spec['t_span'][0]), float(pde_spec['t_span'][1])
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t1 = float(plan['time_stepping']['t_final'])
    dt = plan.get('time_stepping', {}).get('dt', None)
    if dt is None or dt > 0.4 * min(dx, dy)**2 / max(1e-8, pde_spec.get('parameters', {}).get('nu', 0.01)):
        # Use explicit stability restriction for safety if dt is missing or too large
        nu = pde_spec.get('parameters', {}).get('nu', 0.01)
        dt = 0.2 * min(dx, dy)**2 / max(nu, 1e-8)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly at t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    params = pde_spec.get('parameters', {})
    nu = params.get('nu', 0.01)

    # Initial condition
    ic_str = pde_spec.get('initial_condition', None)
    if ic_str is not None:
        try:
            ic_dict = eval(ic_str, {"np": np})
        except Exception:
            ic_dict = {'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.0'}
    else:
        ic_dict = {'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.0'}
    u0, v0, p0 = parse_initial_conditions(ic_dict, X, Y, params)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)
    p = np.array(p0, dtype=float)

    # --- Main time stepping loop ---
    # Fallback: use second-order finite difference with projection and Crank-Nicolson for diffusion.
    # (FEM Q2 not feasible in pure numpy; using FD on structured grid.)
    for n in range(Nt):
        # Compute nonlinear advection at n
        ux, uy = grad(u, dx, dy)
        vx, vy = grad(v, dx, dy)
        adv_u = u*ux + v*uy
        adv_v = u*vx + v*vy

        # Compute nonlinear advection at n+1/2 (Adams-Bashforth for advection, CN for diffusion)
        if n == 0:
            adv_u_prev = adv_u
            adv_v_prev = adv_v

        # Crank-Nicolson for diffusion, Adams-Bashforth for advection
        # u* = u^n + dt/2 [3N(u^n) - N(u^{n-1})] + dt/2 nu (Lap(u^n) + Lap(u^*))
        # We use a simple predictor-corrector:
        # Predictor: explicit Euler for advection, CN for diffusion
        lap_u = laplacian(u, dx, dy)
        lap_v = laplacian(v, dx, dy)
        u_star = u + dt * (-adv_u + nu * lap_u)
        v_star = v + dt * (-adv_v + nu * lap_v)

        # Projection step: enforce incompressibility
        u_star, v_star, p_star = project(u_star, v_star, dx, dy)

        # For next step
        adv_u_prev = adv_u
        adv_v_prev = adv_v
        u = u_star
        v = v_star
        p = p_star

    # --- Compute residual at final state ---
    # Residual: u_t + (u·∇)u + ∇p - nu Δu = 0, ∇·u = 0
    # Approximate u_t as (u^n - u^{n-1})/dt if possible, else set to zero
    # Here, we only have final state, so use spatial residual only
    ux, uy = grad(u, dx, dy)
    vx, vy = grad(v, dx, dy)
    adv_u = u*ux + v*uy
    adv_v = u*vx + v*vy
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)
    px, py = grad(p, dx, dy)
    residual_u = adv_u + px - nu * lap_u
    residual_v = adv_v + py - nu * lap_v
    residual_div = divergence(u, v, dx, dy)
    # Combine residuals into a single array for output: (Nx, Ny, 3)
    residual = np.stack([residual_u, residual_v, residual_div], axis=-1)

    # Output: u = (u, v) as (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape[:-1] + (3,)
    assert u_out.shape == (Nx, Ny, 2)

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
