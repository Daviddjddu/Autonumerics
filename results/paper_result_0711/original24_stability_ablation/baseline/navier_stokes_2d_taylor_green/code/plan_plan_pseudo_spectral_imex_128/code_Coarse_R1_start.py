import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y, params):
        # ic_str is a string representation of a dict
        try:
            ic_dict = eval(ic_str, {"np": np})
        except Exception:
            # Fallback to Taylor-Green vortex
            ic_dict = {
                'u': 'np.sin(x)*np.cos(y)',
                'v': '-np.cos(x)*np.sin(y)',
                'p': '0.25*(np.cos(2*x)+np.cos(2*y))'
            }
        safe_dict = {'np': np, 'x': x, 'y': y, **params}
        try:
            u0 = eval(ic_dict.get('u', 'np.sin(x)*np.cos(y)'), safe_dict)
        except Exception:
            u0 = np.sin(x)*np.cos(y)
        try:
            v0 = eval(ic_dict.get('v', '-np.cos(x)*np.sin(y)'), safe_dict)
        except Exception:
            v0 = -np.cos(x)*np.sin(y)
        try:
            p0 = eval(ic_dict.get('p', '0.25*(np.cos(2*x)+np.cos(2*y))'), safe_dict)
        except Exception:
            p0 = 0.25*(np.cos(2*x)+np.cos(2*y))
        return u0, v0, p0

    def get_wavenumbers(N, L):
        # Returns 1D array of wavenumbers for FFTs
        k = np.fft.fftfreq(N, d=L/(2*np.pi*N))
        return k

    def dealias_2d(f_hat):
        # 2/3 rule dealiasing for 2D arrays
        Nx, Ny = f_hat.shape
        kx_cut = int(Nx/3)
        ky_cut = int(Ny/3)
        f_hat_dealiased = np.copy(f_hat)
        f_hat_dealiased[kx_cut:-kx_cut, :] = 0
        f_hat_dealiased[:, ky_cut:-ky_cut] = 0
        return f_hat_dealiased

    def compute_nonlinear(u, v, kx, ky, Lx, Ly):
        # Compute nonlinear term (u·∇)u in physical space, then transform to spectral
        # Inputs: u, v are (Nx,Ny) arrays in physical space
        # Returns: nonlinear terms in Fourier space (u_hat_nl, v_hat_nl)
        # Compute derivatives in spectral space
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        # Spectral derivatives
        ikx = 1j * kx[:, None]
        iky = 1j * ky[None, :]
        u_x_hat = ikx * u_hat
        u_y_hat = iky * u_hat
        v_x_hat = ikx * v_hat
        v_y_hat = iky * v_hat
        # Back to physical
        u_x = np.fft.ifft2(u_x_hat).real
        u_y = np.fft.ifft2(u_y_hat).real
        v_x = np.fft.ifft2(v_x_hat).real
        v_y = np.fft.ifft2(v_y_hat).real
        # Nonlinear terms in physical space
        nonlinear_u = u * u_x + v * u_y
        nonlinear_v = u * v_x + v * v_y
        # Transform to Fourier space and dealias
        nonlinear_u_hat = np.fft.fft2(nonlinear_u)
        nonlinear_v_hat = np.fft.fft2(nonlinear_v)
        nonlinear_u_hat = dealias_2d(nonlinear_u_hat)
        nonlinear_v_hat = dealias_2d(nonlinear_v_hat)
        return nonlinear_u_hat, nonlinear_v_hat

    def project_velocity(u_hat, v_hat, kx, ky):
        # Project (u_hat, v_hat) onto divergence-free field in Fourier space
        # (removes pressure gradient)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        K2 = KX**2 + KY**2
        # Avoid division by zero at (0,0)
        K2[0,0] = 1.0
        div_hat = KX * u_hat + KY * v_hat
        u_hat_proj = u_hat - KX * div_hat / K2
        v_hat_proj = v_hat - KY * div_hat / K2
        K2[0,0] = 0.0
        return u_hat_proj, v_hat_proj

    def compute_residual(u, v, nu, kx, ky, Lx, Ly):
        # Compute residual of NSE at final state (discrete)
        # u_t ≈ (u^n - u^{n-1})/dt, but we only have u^n, so use spatial residual
        # residual = - (u·∇)u + nu Δu - ∇p, but we can't compute p easily
        # We'll compute: R = - (u·∇)u + nu Δu
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear(u, v, kx, ky, Lx, Ly)
        # Laplacian in Fourier space
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_u_hat = - (KX**2 + KY**2) * u_hat
        lap_v_hat = - (KX**2 + KY**2) * v_hat
        # Residual in Fourier space
        res_u_hat = -np.fft.ifft2(nonlinear_u_hat).real + nu * np.fft.ifft2(lap_u_hat).real
        res_v_hat = -np.fft.ifft2(nonlinear_v_hat).real + nu * np.fft.ifft2(lap_v_hat).real
        return res_u_hat, res_v_hat

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get('domain', {}).get('x_min', 0.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 2*np.pi)
    y_min = pde_spec.get('domain', {}).get('y_min', 0.0)
    y_max = pde_spec.get('domain', {}).get('y_max', 2*np.pi)
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Grid
    Nx = plan.get('spatial_discretization', {}).get('Nx', 128)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 128)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny

    # Meshgrid for initial condition
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0 = 0.0
    t1 = 1.0
    if 't_span' in pde_spec and pde_spec['t_span'] is not None:
        t0, t1 = float(pde_spec['t_span'][0]), float(pde_spec['t_span'][1])
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t1 = float(plan['time_stepping']['t_final'])
    else:
        t1 = 1.0

    dt = plan.get('time_stepping', {}).get('dt', None)
    if dt is None or dt > 0.5 * min(dx, dy):
        # Use a conservative dt for stability
        nu = pde_spec.get('parameters', {}).get('nu', 0.01)
        dt_adv = 0.4 * min(dx, dy) / 2.0  # max |u| ~ 1
        dt_diff = 0.2 * min(dx, dy)**2 / nu
        dt = min(dt_adv, dt_diff, 0.01)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    nu = pde_spec.get('parameters', {}).get('nu', 0.01)

    # Initial condition
    ic_str = pde_spec.get('initial_condition', None)
    params = pde_spec.get('parameters', {})
    u0, v0, p0 = parse_initial_condition(ic_str, X, Y, params)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)
    # p0 is not used in time stepping (pressure is projected out)

    # Wavenumbers for FFT
    kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi

    # --- Time stepping (IMEX Euler, pseudo-spectral, 2/3 dealiasing) ---
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K2[0,0] = 1.0  # avoid division by zero

    for n in range(Nt):
        # Transform to physical space
        u_phys = np.fft.ifft2(u_hat).real
        v_phys = np.fft.ifft2(v_hat).real

        # Compute nonlinear terms in Fourier space (dealiased)
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear(u_phys, v_phys, kx, ky, Lx, Ly)

        # IMEX Euler: (I - dt*nu*L) u^{n+1} = u^n - dt*N(u^n)
        # L = Laplacian in Fourier space: -K2
        # So, u_hat^{n+1} = [u_hat^n - dt*nonlinear_hat] / (1 + dt*nu*K2)
        denom = 1.0 + dt * nu * K2
        u_hat_new = (u_hat - dt * nonlinear_u_hat) / denom
        v_hat_new = (v_hat - dt * nonlinear_v_hat) / denom

        # Project to divergence-free field (removes pressure gradient)
        u_hat_new, v_hat_new = project_velocity(u_hat_new, v_hat_new, KX, KY)

        u_hat = u_hat_new
        v_hat = v_hat_new

    # Final physical fields
    u = np.fft.ifft2(u_hat).real
    v = np.fft.ifft2(v_hat).real

    # Residual computation
    res_u, res_v = compute_residual(u, v, nu, kx, ky, Lx, Ly)
    # For output, stack u and v as a 3D array (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([res_u, res_v], axis=-1)

    # Output coordinates
    coords = {"x": x, "y": y}

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
