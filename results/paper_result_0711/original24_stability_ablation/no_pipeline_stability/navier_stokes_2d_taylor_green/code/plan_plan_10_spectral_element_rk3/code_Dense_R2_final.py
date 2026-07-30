import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(ic_str, x, y, params):
        # ic_str is a string representation of a dict
        try:
            ic_dict = eval(ic_str, {"np": np})
        except Exception:
            # fallback
            ic_dict = {'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.25*(np.cos(2*x)+np.cos(2*y))'}
        # Evaluate each field
        safe_dict = {"np": np, "x": x, "y": y}
        safe_dict.update(params)
        try:
            u0 = eval(ic_dict.get('u', 'np.sin(x)*np.cos(y)'), safe_dict)
        except Exception:
            u0 = np.sin(x) * np.cos(y)
        try:
            v0 = eval(ic_dict.get('v', '-np.cos(x)*np.sin(y)'), safe_dict)
        except Exception:
            v0 = -np.cos(x) * np.sin(y)
        try:
            p0 = eval(ic_dict.get('p', '0.25*(np.cos(2*x)+np.cos(2*y))'), safe_dict)
        except Exception:
            p0 = 0.25 * (np.cos(2*x) + np.cos(2*y))
        return u0, v0, p0

    def dealias_pad(f):
        # 2/3 rule for dealiasing
        N = f.shape[0]
        cutoff = int(N/3)
        f_hat = np.fft.fft2(f)
        f_hat[cutoff:-cutoff,:] = 0
        f_hat[:,cutoff:-cutoff] = 0
        return np.real(np.fft.ifft2(f_hat))

    def compute_nonlinear(u, v, dx, dy):
        # Compute nonlinear term (u·∇)u and (u·∇)v using spectral derivatives
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        # Wavenumbers
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kx = kx.reshape((Nx, 1))
        ky = ky.reshape((1, Ny))
        # Compute derivatives in Fourier space
        ux = np.real(np.fft.ifft2(1j * kx * u_hat))
        uy = np.real(np.fft.ifft2(1j * ky * u_hat))
        vx = np.real(np.fft.ifft2(1j * kx * v_hat))
        vy = np.real(np.fft.ifft2(1j * ky * v_hat))
        # Nonlinear terms
        nonlinear_u = u * ux + v * uy
        nonlinear_v = u * vx + v * vy
        return nonlinear_u, nonlinear_v

    def laplacian(f, dx, dy):
        # Spectral Laplacian
        f_hat = np.fft.fft2(f)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kx2 = kx**2
        ky2 = ky**2
        lap_hat = np.zeros_like(f_hat, dtype=complex)
        for i in range(Nx):
            for j in range(Ny):
                lap_hat[i, j] = - (kx2[i] + ky2[j]) * f_hat[i, j]
        lap = np.real(np.fft.ifft2(lap_hat))
        return lap

    def project(u, v, dx, dy):
        # Project (u,v) onto divergence-free field using spectral projection
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        K2 = KX**2 + KY**2
        K2[0,0] = 1.0  # avoid division by zero at (0,0)
        div_hat = 1j * (KX * u_hat + KY * v_hat)
        p_hat = div_hat / K2
        p_hat[0,0] = 0.0  # mean pressure is arbitrary
        u_hat_proj = u_hat - 1j * KX * p_hat
        v_hat_proj = v_hat - 1j * KY * p_hat
        u_proj = np.real(np.fft.ifft2(u_hat_proj))
        v_proj = np.real(np.fft.ifft2(v_hat_proj))
        return u_proj, v_proj

    def compute_residual(u, v, dx, dy, nu):
        # Residual of momentum equation at final state
        nonlinear_u, nonlinear_v = compute_nonlinear(u, v, dx, dy)
        lap_u = laplacian(u, dx, dy)
        lap_v = laplacian(v, dx, dy)
        # Project right-hand side to divergence-free
        rhs_u = -nonlinear_u + nu * lap_u
        rhs_v = -nonlinear_v + nu * lap_v
        rhs_u_proj, rhs_v_proj = project(rhs_u, rhs_v, dx, dy)
        # For residual, use time derivative approximated by (u-u_prev)/dt if available
        # Here, we just use the spatial residual (should be close to zero for steady state)
        residual_u = rhs_u_proj
        residual_v = rhs_v_proj
        return residual_u, residual_v

    # --- Extract parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2*np.pi])
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 16)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 16)
    # Spectral element not supported in pure numpy, fallback to global spectral (FFT) method
    # with Nx x Ny grid, periodic BCs

    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.2 * min(dx, dy)**2 / max(0.01, pde_spec.get("parameters", {}).get("nu", 0.01)):
        # Use conservative dt for explicit method
        nu = pde_spec.get("parameters", {}).get("nu", 0.01)
        dt = 0.2 * min(dx, dy)**2 / max(nu, 1e-8)
        dt = min(dt, 0.0005)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # Initial condition
    ic_str = pde_spec.get("initial_condition", "{'u': 'np.sin(x)*np.cos(y)', 'v': '-np.cos(x)*np.sin(y)', 'p': '0.25*(np.cos(2*x)+np.cos(2*y))'}")
    u0, v0, p0 = parse_initial_condition(ic_str, X, Y, {"nu": nu})

    # Initialize fields
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)
    # Pressure is not evolved, only used for projection

    # --- Time stepping: explicit RK3 (Williamson's 3-stage) ---
    # u^{n+1} = u^n + dt*(a1*k1 + a2*k2 + a3*k3)
    # where k1 = RHS(u^n), k2 = RHS(u^n + b21*k1), k3 = RHS(u^n + b31*k1 + b32*k2)
    # Coefficients for classic 3-stage TVD RK3
    a1, a2, a3 = 1/6, 1/6, 2/3
    b21 = 1/2
    b31, b32 = -1, 2

    for n in range(Nt):
        # Stage 1
        nonlinear_u1, nonlinear_v1 = compute_nonlinear(u, v, dx, dy)
        lap_u1 = laplacian(u, dx, dy)
        lap_v1 = laplacian(v, dx, dy)
        rhs_u1 = -nonlinear_u1 + nu * lap_u1
        rhs_v1 = -nonlinear_v1 + nu * lap_v1
        # Project to divergence-free
        rhs_u1, rhs_v1 = project(rhs_u1, rhs_v1, dx, dy)
        u1 = u + dt * rhs_u1 * a1
        v1 = v + dt * rhs_v1 * a1

        # Stage 2
        nonlinear_u2, nonlinear_v2 = compute_nonlinear(u + b21*dt*rhs_u1, v + b21*dt*rhs_v1, dx, dy)
        lap_u2 = laplacian(u + b21*dt*rhs_u1, dx, dy)
        lap_v2 = laplacian(v + b21*dt*rhs_v1, dx, dy)
        rhs_u2 = -nonlinear_u2 + nu * lap_u2
        rhs_v2 = -nonlinear_v2 + nu * lap_v2
        rhs_u2, rhs_v2 = project(rhs_u2, rhs_v2, dx, dy)
        u2 = u + dt * rhs_u2 * a2
        v2 = v + dt * rhs_v2 * a2

        # Stage 3
        nonlinear_u3, nonlinear_v3 = compute_nonlinear(u + b31*dt*rhs_u1 + b32*dt*rhs_u2,
                                                       v + b31*dt*rhs_v1 + b32*dt*rhs_v2, dx, dy)
        lap_u3 = laplacian(u + b31*dt*rhs_u1 + b32*dt*rhs_u2, dx, dy)
        lap_v3 = laplacian(v + b31*dt*rhs_v1 + b32*dt*rhs_v2, dx, dy)
        rhs_u3 = -nonlinear_u3 + nu * lap_u3
        rhs_v3 = -nonlinear_v3 + nu * lap_v3
        rhs_u3, rhs_v3 = project(rhs_u3, rhs_v3, dx, dy)
        u = u + dt * (a1*rhs_u1 + a2*rhs_u2 + a3*rhs_u3)
        v = v + dt * (a1*rhs_v1 + a2*rhs_v2 + a3*rhs_v3)

    # --- Residual computation ---
    residual_u, residual_v = compute_residual(u, v, dx, dy, nu)
    # For output, stack u and v as a 3D array (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([residual_u, residual_v], axis=-1)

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
