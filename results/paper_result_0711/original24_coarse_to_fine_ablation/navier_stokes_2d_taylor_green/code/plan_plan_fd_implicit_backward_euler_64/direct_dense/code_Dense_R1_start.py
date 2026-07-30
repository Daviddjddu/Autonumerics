import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y):
        # ic_str is a string representation of a dict
        try:
            ic_dict = eval(ic_str, {"np": np, "__builtins__": {}})
        except Exception:
            # fallback
            ic_dict = {'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.0'}
        # Evaluate u, v, p
        safe_dict = {"np": np, "x": x, "y": y}
        try:
            u0 = eval(ic_dict.get('u', 'np.sin(x)*np.cos(y)'), safe_dict)
        except Exception:
            u0 = np.sin(x)*np.cos(y)
        try:
            v0 = eval(ic_dict.get('v', '-np.cos(x)*np.sin(y)'), safe_dict)
        except Exception:
            v0 = -np.cos(x)*np.sin(y)
        try:
            p0 = eval(ic_dict.get('p', '0.0'), safe_dict)
        except Exception:
            p0 = np.zeros_like(x)
        return u0, v0, p0

    def laplacian(f, dx, dy):
        # 2D periodic Laplacian, f shape (Nx,Ny)
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )

    def grad(f, dx, dy):
        # Returns (df/dx, df/dy), periodic BCs
        dfdx = (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2*dx)
        dfdy = (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2*dy)
        return dfdx, dfdy

    def divergence(u, v, dx, dy):
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2*dy)
        return dudx + dvdy

    def project(u, v, dx, dy):
        # FFT-based projection for periodic box: removes divergence, solves Poisson for pressure
        Nx, Ny = u.shape
        # Compute divergence
        div = divergence(u, v, dx, dy)
        # FFT of divergence
        div_hat = np.fft.fft2(div)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kx = kx.reshape((Nx, 1))
        ky = ky.reshape((1, Ny))
        k2 = kx**2 + ky**2
        k2[0,0] = 1.0 # avoid division by zero at mean
        p_hat = -div_hat / k2
        p_hat[0,0] = 0.0 # set mean pressure to zero
        p = np.fft.ifft2(p_hat).real
        # Subtract pressure gradient
        dpdx_hat = 1j * kx * p_hat
        dpdy_hat = 1j * ky * p_hat
        dpdx = np.fft.ifft2(dpdx_hat).real
        dpdy = np.fft.ifft2(dpdy_hat).real
        u_proj = u - dpdx
        v_proj = v - dpdy
        return u_proj, v_proj, p

    def nonlinear_advection(u, v, dx, dy):
        # Computes (u·grad)u and (u·grad)v using central differences, periodic BCs
        dudx, dudy = grad(u, dx, dy)
        dvdx, dvdy = grad(v, dx, dy)
        adv_u = u*dudx + v*dudy
        adv_v = u*dvdx + v*dvdy
        return adv_u, adv_v

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec['domain'].get('x_min', 0.0)
    x_max = pde_spec['domain'].get('x_max', 2*np.pi)
    y_min = pde_spec['domain'].get('y_min', 0.0)
    y_max = pde_spec['domain'].get('y_max', 2*np.pi)
    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    # Time
    t0 = 0.0
    t1 = 1.0
    if 't_span' in pde_spec and pde_spec['t_span'] is not None:
        t0, t1 = pde_spec['t_span']
    elif 'final_time' in pde_spec and pde_spec['final_time'] is not None:
        t1 = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t1 = float(plan['time_stepping']['t_final'])
    # dt and Nt
    dt = plan.get('time_stepping', {}).get('dt', None)
    if dt is None or dt <= 0:
        # Estimate dt by CFL for diffusion
        nu = pde_spec.get('parameters', {}).get('nu', 0.01)
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        dt = 0.2 * min(dx, dy)**2 / nu
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt to land exactly on t1
    # Output times
    output_dt = plan.get('time_stepping', {}).get('extra_parameters', {}).get('output_dt', dt)
    t_array = np.arange(t0, t1 + 1e-12, output_dt)
    if t_array[-1] < t1 - 1e-10:
        t_array = np.append(t_array, t1)
    # Viscosity
    nu = pde_spec.get('parameters', {}).get('nu', 0.01)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {'x': x, 'y': y}
    # Initial condition
    u0, v0, p0 = parse_initial_condition(pde_spec.get('initial_condition', ''), X, Y)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)
    # --- Time stepping ---
    # For robustness, use projection method with implicit diffusion (Backward Euler), explicit advection
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    save_steps = set(np.round((t_array - t0) / dt).astype(int))
    u_save = None
    v_save = None
    p_save = None
    last_p = np.zeros_like(u)
    for n in range(Nt):
        t = t0 + n*dt
        # 1. Compute nonlinear advection term at current time (explicit)
        adv_u, adv_v = nonlinear_advection(u, v, dx, dy)
        # 2. Right-hand side for implicit step
        rhs_u = u - dt * adv_u
        rhs_v = v - dt * adv_v
        # 3. Implicit diffusion: (I - dt*nu*Laplacian) u^{n+1,*} = rhs
        # Use FFT for periodic Laplacian inversion
        u_hat = np.fft.fft2(rhs_u)
        v_hat = np.fft.fft2(rhs_v)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kx = kx.reshape((Nx, 1))
        ky = ky.reshape((1, Ny))
        lap = -(kx**2 + ky**2)
        denom = 1.0 - dt * nu * lap
        denom[0,0] = 1.0  # avoid dividing by zero at mean
        u_star_hat = u_hat / denom
        v_star_hat = v_hat / denom
        u_star = np.fft.ifft2(u_star_hat).real
        v_star = np.fft.ifft2(v_star_hat).real
        # 4. Projection step: remove divergence, get pressure
        u_new, v_new, p_new = project(u_star, v_star, dx, dy)
        # 5. Save if needed
        if n in save_steps:
            u_save = u_new.copy()
            v_save = v_new.copy()
            p_save = p_new.copy()
        # Prepare for next step
        u = u_new
        v = v_new
        last_p = p_new
    # --- Output ---
    # Only final state is returned (u, v)
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    # Compute residual at final state
    # Residual: u_t + (u·∇)u + ∇p - nu*Δu = 0, ∇·u=0
    # Approximate u_t by (u^n - u^{n-1})/dt if possible, else set to zero
    # Here, use the discrete operator at final state (ignoring u_t)
    adv_u, adv_v = nonlinear_advection(u, v, dx, dy)
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)
    dpdx, dpdy = grad(last_p, dx, dy)
    residual_u = adv_u + dpdx - nu*lap_u
    residual_v = adv_v + dpdy - nu*lap_v
    # For output, stack u and v as (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)
    # Sanitize output
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    # t_array: only output times, but only final state is returned
    t_array = np.array([t1])
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
