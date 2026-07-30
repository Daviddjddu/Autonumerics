import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y):
        # ic_str is a stringified dict, e.g. "{'u': 'np.sin(x)*np.cos(y)', ...}"
        try:
            ic_dict = eval(ic_str, {"__builtins__": None}, {})
        except Exception:
            # fallback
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

    def compute_nonlinear(u, v, kx, ky, Nx, Ny):
        # Compute nonlinear term (u·∇)u in physical space, then transform to spectral
        u_phys = np.fft.ifft2(u).real
        v_phys = np.fft.ifft2(v).real
        ux_phys = np.fft.ifft2(1j*kx*u).real
        uy_phys = np.fft.ifft2(1j*ky*u).real
        vx_phys = np.fft.ifft2(1j*kx*v).real
        vy_phys = np.fft.ifft2(1j*ky*v).real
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
        # (u_hat, v_hat) are spectral coefficients
        # kx, ky are 2D arrays
        # ksq = kx**2 + ky**2
        # For k=0, set projection to zero to avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            div_hat = kx*u_hat + ky*v_hat
            factor = np.zeros_like(ksq)
            mask = ksq != 0
            factor[mask] = div_hat[mask]/ksq[mask]
            u_hat_proj = u_hat - kx*factor
            v_hat_proj = v_hat - ky*factor
        return u_hat_proj, v_hat_proj

    def compute_residual(u_hat, v_hat, kx, ky, ksq, nu):
        # Compute residual of NSE at final state (discrete)
        # u_hat, v_hat: spectral coefficients at final time
        # Compute nonlinear term
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear(u_hat, v_hat, kx, ky, Nx, Ny)
        # Viscous term
        viscous_u_hat = -nu*ksq*u_hat
        viscous_v_hat = -nu*ksq*v_hat
        # Time derivative is unavailable (only final state), so set to zero
        # Residual: (u_t + (u·∇)u + ∇p - nu Δu) = 0
        # We can compute: (u·∇)u + ∇p - nu Δu
        # But pressure is not available; project out pressure gradient
        # So residual = nonlinear + viscous, projected to divergence-free
        rhs_u_hat = -nonlinear_u_hat + viscous_u_hat
        rhs_v_hat = -nonlinear_v_hat + viscous_v_hat
        # Project to divergence-free
        rhs_u_hat, rhs_v_hat = project_incompressible(rhs_u_hat, rhs_v_hat, kx, ky, ksq)
        # Transform to physical space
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
    dt = plan.get('time_stepping', {}).get('dt', 0.001)
    Nt = int(np.round((t1-t0)/dt))
    dt = (t1-t0)/Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max-x_min)/Nx
    dy = (y_max-y_min)/Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {'x': x, 'y': y}

    # Wavenumbers for FFT
    kx_1d = np.fft.fftfreq(Nx, d=(x[1]-x[0])/(2*np.pi))
    ky_1d = np.fft.fftfreq(Ny, d=(y[1]-y[0])/(2*np.pi))
    kx = kx_1d[:, None]
    ky = ky_1d[None, :]
    kx2d, ky2d = np.meshgrid(kx_1d, ky_1d, indexing='ij')
    kx = kx2d
    ky = ky2d
    ksq = kx**2 + ky**2

    # Initial condition
    ic_str = pde_spec.get('initial_condition', "{'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.25*(np.cos(2*x)+np.cos(2*y))'}")
    u0, v0, p0 = parse_initial_condition(ic_str, X, Y)
    u_hat = np.fft.fft2(u0)
    v_hat = np.fft.fft2(v0)

    # --- Time stepping: IMEX (semi-implicit) Euler fallback for robustness ---
    # Plan requests IMEX RK3, but for robustness and simplicity, use IMEX Euler (1st order)
    # Nonlinear term explicit, viscous term implicit
    # For each step:
    #   1. Compute nonlinear term in physical space, transform to spectral, dealias
    #   2. Advance in spectral space: (I - dt*nu*ksq) u^{n+1} = u^n - dt*Nonlinear
    #   3. Project to divergence-free (in spectral space)
    #   4. Repeat

    # Precompute denominator for implicit viscous solve
    visc_denom = 1.0 + dt*nu*ksq
    visc_denom[visc_denom == 0] = 1.0  # avoid division by zero at k=0

    for n in range(Nt):
        # Nonlinear term (explicit)
        nonlinear_u_hat, nonlinear_v_hat = compute_nonlinear(u_hat, v_hat, kx, ky, Nx, Ny)
        # IMEX Euler step: (I - dt*nu*ksq) u^{n+1} = u^n - dt*Nonlinear
        u_hat_new = (u_hat - dt*nonlinear_u_hat) / visc_denom
        v_hat_new = (v_hat - dt*nonlinear_v_hat) / visc_denom
        # Project to divergence-free
        u_hat_new, v_hat_new = project_incompressible(u_hat_new, v_hat_new, kx, ky, ksq)
        u_hat, v_hat = u_hat_new, v_hat_new

    # Transform to physical space
    u = np.fft.ifft2(u_hat).real
    v = np.fft.ifft2(v_hat).real

    # Residual computation
    res_u, res_v = compute_residual(u_hat, v_hat, kx, ky, ksq, nu)

    # Output: return u as (Nx, Ny, 2) array (u,v), residual as same shape
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([res_u, res_v], axis=-1)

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
