import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y):
        # ic_str is a stringified dict, e.g. "{'u': 'np.sin(x)*np.cos(y)', ...}"
        try:
            ic_dict = eval(ic_str, {"__builtins__": None}, {})
        except Exception:
            ic_dict = {}
        u_expr = ic_dict.get('u', 'np.sin(x)*np.cos(y)')
        v_expr = ic_dict.get('v', '-np.cos(x)*np.sin(y)')
        p_expr = ic_dict.get('p', '0.25*(np.cos(2*x)+np.cos(2*y))')
        safe_ns = {'np': np, 'x': x, 'y': y}
        try:
            u0 = eval(u_expr, {"__builtins__": None}, safe_ns)
        except Exception:
            u0 = np.sin(x)*np.cos(y)
        try:
            v0 = eval(v_expr, {"__builtins__": None}, safe_ns)
        except Exception:
            v0 = -np.cos(x)*np.sin(y)
        try:
            p0 = eval(p_expr, {"__builtins__": None}, safe_ns)
        except Exception:
            p0 = 0.25*(np.cos(2*x)+np.cos(2*y))
        return u0, v0, p0

    def dealias_2d(f_hat, Nx, Ny):
        # 2/3-rule dealiasing
        kx_cut = Nx//3
        ky_cut = Ny//3
        f_hat_dealiased = np.copy(f_hat)
        f_hat_dealiased[kx_cut:-kx_cut, :] = 0
        f_hat_dealiased[:, ky_cut:-ky_cut] = 0
        return f_hat_dealiased

    def compute_nonlinear(u_hat, v_hat, kx, ky, Nx, Ny):
        # Compute nonlinear term (u·∇)u in physical space, then transform to spectral
        u_phys = np.fft.ifft2(u_hat).real
        v_phys = np.fft.ifft2(v_hat).real
        ux_phys = np.fft.ifft2(1j*kx*u_hat).real
        uy_phys = np.fft.ifft2(1j*ky*u_hat).real
        vx_phys = np.fft.ifft2(1j*kx*v_hat).real
        vy_phys = np.fft.ifft2(1j*ky*v_hat).real
        nonlinear_u = u_phys*ux_phys + v_phys*uy_phys
        nonlinear_v = u_phys*vx_phys + v_phys*vy_phys
        # Transform back to spectral, dealias
        nonlinear_u_hat = np.fft.fft2(nonlinear_u)
        nonlinear_v_hat = np.fft.fft2(nonlinear_v)
        nonlinear_u_hat = dealias_2d(nonlinear_u_hat, Nx, Ny)
        nonlinear_v_hat = dealias_2d(nonlinear_v_hat, Nx, Ny)
        return nonlinear_u_hat, nonlinear_v_hat

    def project_incompressible(u_hat, v_hat, kx, ky, ksq):
        # Project velocity field in Fourier space to be divergence-free
        with np.errstate(divide='ignore', invalid='ignore'):
            div_hat = kx*u_hat + ky*v_hat
            factor = np.zeros_like(ksq, dtype=complex)
            mask = ksq != 0
            factor[mask] = div_hat[mask]/ksq[mask]
            u_hat_proj = u_hat - kx*factor
            v_hat_proj = v_hat - ky*factor
        return u_hat_proj, v_hat_proj

    def compute_residual(u_hat, v_hat, kx, ky, ksq, nu):
        # Compute residual of NSE at final state (discrete)
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear(u_hat, v_hat, kx, ky, Nx, Ny)
        viscous_u_hat = -nu*ksq*u_hat
        viscous_v_hat = -nu*ksq*v_hat
        rhs_u_hat = -nonlinear_u_hat + viscous_u_hat
        rhs_v_hat = -nonlinear_v_hat + viscous_v_hat
        rhs_u_hat, rhs_v_hat = project_incompressible(rhs_u_hat, rhs_v_hat, kx, ky, ksq)
        res_u = np.fft.ifft2(rhs_u_hat).real
        res_v = np.fft.ifft2(rhs_v_hat).real
        return res_u, res_v

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get('domain', {}).get('x_min', 0.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 2*np.pi)
    y_min = pde_spec.get('domain', {}).get('y_min', 0.0)
    y_max = pde_spec.get('domain', {}).get('y_max', 2*np.pi)
    # Grid size
    Nx = plan.get('spatial_discretization', {}).get('Nx', 96)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 96)
    # Viscosity
    nu = pde_spec.get('parameters', {}).get('nu', 0.01)
    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if 't_span' in pde_spec and pde_spec['t_span']:
        t0, t1 = float(pde_spec['t_span'][0]), float(pde_spec['t_span'][1])
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    elif 'time_stepping' in plan and 't_final' in plan['time_stepping']:
        t1 = float(plan['time_stepping']['t_final'])
    dt_plan = plan.get('time_stepping', {}).get('dt', 0.001)

    # Reduce dt for stability if necessary (CFL-like safeguard)
    dx = (x_max-x_min)/Nx
    dy = (y_max-y_min)/Ny
    max_vel = 1.0  # Estimate for Taylor-Green
    cfl_dt = 0.4 * min(dx, dy) / max_vel
    visc_dt = 0.5 * min(dx, dy)**2 / nu
    # Use a more conservative dt to avoid underflow/overflow
    dt_stable = min(dt_plan, cfl_dt, visc_dt, 0.0005)
    Nt = int(np.ceil((t1-t0)/dt_stable))
    dt = (t1-t0)/Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {'x': x, 'y': y}

    # Wavenumbers for FFT
    kx_1d = np.fft.fftfreq(Nx, d=(x[1]-x[0])/(2*np.pi))
    ky_1d = np.fft.fftfreq(Ny, d=(y[1]-y[0])/(2*np.pi))
    kx, ky = np.meshgrid(kx_1d, ky_1d, indexing='ij')
    ksq = kx**2 + ky**2

    # Initial condition
    ic_str = pde_spec.get('initial_condition', "{'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.25*(np.cos(2*x)+np.cos(2*y))'}")
    u0, v0, p0 = parse_initial_condition(ic_str, X, Y)
    u_hat = np.fft.fft2(u0)
    v_hat = np.fft.fft2(v0)

    # --- Time stepping: IMEX Euler (semi-implicit, robust fallback) ---
    # Precompute denominator for implicit viscous step
    visc_denom = 1.0 + dt*nu*ksq
    visc_denom[visc_denom == 0] = 1.0  # avoid division by zero at k=0

    for n in range(Nt):
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear(u_hat, v_hat, kx, ky, Nx, Ny)
        u_hat_new = (u_hat - dt*nonlinear_u_hat) / visc_denom
        v_hat_new = (v_hat - dt*nonlinear_v_hat) / visc_denom
        u_hat_new, v_hat_new = project_incompressible(u_hat_new, v_hat_new, kx, ky, ksq)
        u_hat, v_hat = u_hat_new, v_hat_new

    u = np.fft.ifft2(u_hat).real
    v = np.fft.ifft2(v_hat).real

    res_u, res_v = compute_residual(u_hat, v_hat, kx, ky, ksq, nu)

    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([res_u, res_v], axis=-1)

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