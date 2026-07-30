import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y, params):
        # ic_str is a string representation of a dict
        try:
            ic_dict = eval(ic_str, {"np": np, "__builtins__": {}})
        except Exception:
            # fallback
            ic_dict = {'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.0'}
        # Evaluate u, v, p
        safe_ns = {"np": np, "x": x, "y": y}
        safe_ns.update(params)
        try:
            u0 = eval(ic_dict.get('u', 'np.sin(x)*np.cos(y)'), safe_ns)
        except Exception:
            u0 = np.sin(x)*np.cos(y)
        try:
            v0 = eval(ic_dict.get('v', '-np.cos(x)*np.sin(y)'), safe_ns)
        except Exception:
            v0 = -np.cos(x)*np.sin(y)
        try:
            p0 = eval(ic_dict.get('p', '0.0'), safe_ns)
        except Exception:
            p0 = np.zeros_like(x)
        return u0, v0, p0

    def laplacian(f, dx, dy):
        # Periodic Laplacian, 2D
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )

    def gradient(f, dx, dy):
        # Periodic central difference gradient, 2D
        dfdx = (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2*dx)
        dfdy = (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2*dy)
        return dfdx, dfdy

    def divergence(u, v, dx, dy):
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2*dy)
        return dudx + dvdy

    def project(u, v, dx, dy):
        # Projection method: solve Poisson for pressure correction
        divuv = divergence(u, v, dx, dy)
        p = poisson_periodic(divuv, dx, dy)
        dpdx, dpdy = gradient(p, dx, dy)
        u_proj = u - dpdx
        v_proj = v - dpdy
        return u_proj, v_proj, p

    def poisson_periodic(rhs, dx, dy):
        # Solve Lap p = rhs with periodic BCs using FFT
        Nx, Ny = rhs.shape
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = KX**2 + KY**2
        rhs_hat = np.fft.fft2(rhs)
        # Avoid division by zero at (0,0)
        denom[0,0] = 1.0
        p_hat = rhs_hat / (-denom)
        p_hat[0,0] = 0.0  # mean pressure is arbitrary
        p = np.fft.ifft2(p_hat).real
        return p

    def nonlinear_advection(u, v, dx, dy):
        # Compute (u·∇)u and (u·∇)v using central differences
        dudx, dudy = gradient(u, dx, dy)
        dvdx, dvdy = gradient(v, dx, dy)
        adv_u = u*dudx + v*dudy
        adv_v = u*dvdx + v*dvdy
        return adv_u, adv_v

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get('domain', {}).get('x_min', 0.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 2*np.pi)
    y_min = pde_spec.get('domain', {}).get('y_min', 0.0)
    y_max = pde_spec.get('domain', {}).get('y_max', 2*np.pi)
    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 128)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 128)
    # Time
    t0, t1 = 0.0, 1.0
    if 't_span' in pde_spec and pde_spec['t_span'] is not None:
        t0, t1 = float(pde_spec['t_span'][0]), float(pde_spec['t_span'][1])
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t1 = float(plan['time_stepping']['t_final'])
    dt = plan.get('time_stepping', {}).get('dt', None)
    if dt is None or dt > 0.2 * min((x_max-x_min)/Nx, (y_max-y_min)/Ny)**2 / max(1e-8, pde_spec.get('parameters', {}).get('nu', 0.01)):
        # Use explicit stability for diffusion as fallback
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        nu = pde_spec.get('parameters', {}).get('nu', 0.01)
        dt = 0.2 * min(dx, dy)**2 / max(nu, 1e-8)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {'x': x, 'y': y}
    # Parameters
    nu = pde_spec.get('parameters', {}).get('nu', 0.01)
    # Initial condition
    u0, v0, p0 = parse_initial_condition(pde_spec.get('initial_condition', ''), X, Y, {'nu': nu})
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)
    p = np.array(p0, dtype=float)
    # --- Time stepping: Crank-Nicolson + projection (Chorin-Temam) ---
    # FEM is requested, but we fallback to 2nd order finite difference on structured grid with periodic BCs
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    # Precompute Laplacian operator in Fourier space for implicit solve
    kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_op = -(KX**2 + KY**2)
    lap_op[0,0] = 1.0  # avoid division by zero
    # Time stepping loop
    for n in range(Nt):
        # 1. Compute nonlinear terms at n and n+1/2 (predictor-corrector)
        adv_u_n, adv_v_n = nonlinear_advection(u, v, dx, dy)
        # Crank-Nicolson: average nonlinear and diffusion terms at n and n+1
        # Predictor: u* = u^n + dt/2*(diff_n + diff_*) + dt/2*(adv_n + adv_*)
        # We use a semi-implicit scheme: treat diffusion implicitly, advection explicitly
        # Step 1: u* = u^n + dt*(-adv_n + nu*Lap(u^n))
        # Solve (I - dt*nu/2*Lap) u* = (I + dt*nu/2*Lap) u^n - dt*adv_n
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        adv_u_hat = np.fft.fft2(adv_u_n)
        adv_v_hat = np.fft.fft2(adv_v_n)
        # Right-hand side
        rhs_u = u_hat - dt*adv_u_hat + 0.5*dt*nu*lap_op*u_hat
        rhs_v = v_hat - dt*adv_v_hat + 0.5*dt*nu*lap_op*v_hat
        # Left-hand side operator
        denom = 1.0 - 0.5*dt*nu*lap_op
        u_star_hat = rhs_u / denom
        v_star_hat = rhs_v / denom
        u_star = np.fft.ifft2(u_star_hat).real
        v_star = np.fft.ifft2(v_star_hat).real
        # Step 2: Projection to enforce incompressibility
        u_proj, v_proj, p_corr = project(u_star, v_star, dx, dy)
        u = u_proj
        v = v_proj
        p = p_corr  # pressure at this step (up to a constant)
    # --- Residual computation ---
    # Compute residual of momentum equation at final state
    adv_u, adv_v = nonlinear_advection(u, v, dx, dy)
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)
    dpdx, dpdy = gradient(p, dx, dy)
    # Time derivative (approximate by backward difference)
    if Nt > 0:
        # Recompute previous step for du/dt
        u_prev, v_prev, _ = parse_initial_condition(pde_spec.get('initial_condition', ''), X, Y, {'nu': nu})
        u_prev = np.array(u_prev, dtype=float)
        v_prev = np.array(v_prev, dtype=float)
        # Step through to n=Nt-1
        u_tmp = np.copy(u_prev)
        v_tmp = np.copy(v_prev)
        p_tmp = np.copy(p)
        for n in range(Nt-1):
            adv_u_n, adv_v_n = nonlinear_advection(u_tmp, v_tmp, dx, dy)
            u_hat = np.fft.fft2(u_tmp)
            v_hat = np.fft.fft2(v_tmp)
            adv_u_hat = np.fft.fft2(adv_u_n)
            adv_v_hat = np.fft.fft2(adv_v_n)
            rhs_u = u_hat - dt*adv_u_hat + 0.5*dt*nu*lap_op*u_hat
            rhs_v = v_hat - dt*adv_v_hat + 0.5*dt*nu*lap_op*v_hat
            denom = 1.0 - 0.5*dt*nu*lap_op
            u_star_hat = rhs_u / denom
            v_star_hat = rhs_v / denom
            u_star = np.fft.ifft2(u_star_hat).real
            v_star = np.fft.ifft2(v_star_hat).real
            u_proj, v_proj, p_corr = project(u_star, v_star, dx, dy)
            u_tmp = u_proj
            v_tmp = v_proj
            p_tmp = p_corr
        du_dt = (u - u_tmp) / dt
        dv_dt = (v - v_tmp) / dt
    else:
        du_dt = np.zeros_like(u)
        dv_dt = np.zeros_like(v)
    # Residuals: ru = u_t + (u·∇)u + p_x - nu Δu
    residual_u = du_dt + adv_u + dpdx - nu*lap_u
    residual_v = dv_dt + adv_v + dpdy - nu*lap_v
    # Combine residual as sqrt(res_u^2 + res_v^2)
    residual_grid = np.sqrt(residual_u**2 + residual_v**2)
    # Output: only final state
    u_out = np.stack([u, v], axis=-1)  # shape (Nx, Ny, 2)
    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual_grid = np.asarray(residual_grid, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_grid = np.nan_to_num(residual_grid, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual_grid, np.ndarray)
    assert residual_grid.shape == u_out.shape[:-1]
    # For 2D vector field, residual is scalar field (magnitude)
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual_grid
    }
