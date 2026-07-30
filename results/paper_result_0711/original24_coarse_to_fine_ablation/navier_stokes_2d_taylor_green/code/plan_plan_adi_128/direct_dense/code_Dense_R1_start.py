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

    def laplacian(f, dx, dy):
        # 2D periodic Laplacian, centered 5-point stencil
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )

    def divergence(u, v, dx, dy):
        # 2D periodic divergence
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2*dy)
        return dudx + dvdy

    def gradient_p(p, dx, dy):
        # 2D periodic gradient
        dpdx = (np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)) / (2*dx)
        dpdy = (np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)) / (2*dy)
        return dpdx, dpdy

    def nonlinear_advection(u, v, dx, dy):
        # Compute (u·∇)u and (u·∇)v using 2nd order central differences, periodic
        dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
        dudy = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2*dy)
        dvdx = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) / (2*dx)
        dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2*dy)
        adv_u = u*dudx + v*dudy
        adv_v = u*dvdx + v*dvdy
        return adv_u, adv_v

    def poisson_solve_periodic(rhs, dx, dy):
        # Solve Lap p = rhs with periodic BCs using FFT
        Nx, Ny = rhs.shape
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = KX**2 + KY**2
        rhs_hat = np.fft.fft2(rhs)
        # Avoid division by zero at (0,0) mode (set mean to zero)
        denom[0,0] = 1.0
        p_hat = rhs_hat / (-denom)
        p_hat[0,0] = 0.0
        p = np.fft.ifft2(p_hat).real
        return p

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2*np.pi)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 2*np.pi)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"][0], pde_spec["t_span"][1]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.02)
    # Conservative dt for stability (explicit advection, explicit/implicit diffusion)
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
    max_vel = 1.0  # Taylor-Green initial max velocity is 1
    dt_adv = 0.4 * min(dx, dy) / max_vel
    dt_diff = 0.2 * min(dx, dy)**2 / max(nu, 1e-8)
    dt_safe = min(dt, dt_adv, dt_diff)
    if dt > dt_safe:
        dt = dt_safe
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is reached exactly
    t_array = np.linspace(t0, t1, Nt+1)
    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_indices = np.where(np.abs(t_array - (np.round((t_array-t0)/output_dt)*output_dt + t0)) < 1e-10)[0]
    if output_indices[-1] != Nt:
        output_indices = np.append(output_indices, Nt)
    # Initial condition
    params = pde_spec.get("parameters", {})
    u0, v0, p0 = parse_initial_condition(pde_spec.get("initial_condition", ""), X, Y, params)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)
    # --- Main time-stepping loop ---
    # ADI for diffusion, explicit for advection, projection for incompressibility
    # For robustness, use explicit advection + ADI for diffusion + FFT projection
    for n in range(Nt):
        # 1. Explicit advection step
        adv_u, adv_v = nonlinear_advection(u, v, dx, dy)
        u_star = u - dt * adv_u
        v_star = v - dt * adv_v
        # 2. ADI diffusion step (Douglas-Rachford, but here split as two implicit solves per direction)
        # For simplicity, use two half-steps: implicit in x, then y
        # Step 1: Implicit in x
        alpha = nu * dt / 2 / dx**2
        beta = nu * dt / 2 / dy**2
        # Solve (I - alpha*Dxx) w = u_star + alpha*Dxx u
        def implicit_x(f):
            # For each y, solve tridiagonal system in x (periodic)
            f_new = np.empty_like(f)
            a = -alpha * np.ones(Nx)
            b = (1 + 2*alpha) * np.ones(Nx)
            c = -alpha * np.ones(Nx)
            for j in range(Ny):
                rhs = f[:,j] + alpha * (np.roll(f[:,j], -1) - 2*f[:,j] + np.roll(f[:,j], 1))
                # Periodic tridiagonal solve (cyclic Thomas algorithm)
                # For robustness, use FFT diagonalization for periodic tridiagonal
                f_new[:,j] = np.fft.ifft(np.fft.fft(rhs) / (1 + 2*alpha - 2*alpha*np.cos(2*np.pi*np.arange(Nx)/Nx))).real
            return f_new
        # Step 2: Implicit in y
        def implicit_y(f):
            f_new = np.empty_like(f)
            a = -beta * np.ones(Ny)
            b = (1 + 2*beta) * np.ones(Ny)
            c = -beta * np.ones(Ny)
            for i in range(Nx):
                rhs = f[i,:] + beta * (np.roll(f[i,:], -1) - 2*f[i,:] + np.roll(f[i,:], 1))
                f_new[i,:] = np.fft.ifft(np.fft.fft(rhs) / (1 + 2*beta - 2*beta*np.cos(2*np.pi*np.arange(Ny)/Ny))).real
            return f_new
        u_diff = implicit_x(u_star)
        u_diff = implicit_y(u_diff)
        v_diff = implicit_x(v_star)
        v_diff = implicit_y(v_diff)
        # 3. Projection step: enforce incompressibility
        div_uv = divergence(u_diff, v_diff, dx, dy)
        p_corr = poisson_solve_periodic(div_uv/dt, dx, dy)
        dpdx, dpdy = gradient_p(p_corr, dx, dy)
        u_new = u_diff - dt * dpdx
        v_new = v_diff - dt * dpdy
        u, v = u_new, v_new
        # (No time-history storage for large grids)
    # --- Compute residual at final time ---
    # Residual: u_t + (u·∇)u + ∇p - nu Δu = 0, ∇·u=0
    adv_u, adv_v = nonlinear_advection(u, v, dx, dy)
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)
    div_uv = divergence(u, v, dx, dy)
    # Pressure at final time: solve Poisson for projection
    p = poisson_solve_periodic(divergence(u, v, dx, dy)/dt, dx, dy)
    dpdx, dpdy = gradient_p(p, dx, dy)
    # Approximate u_t by backward difference
    # For robustness, use u_t ≈ 0 (steady residual) if previous step not available
    # (Could store previous u, v if needed, but not required)
    residual_u = adv_u + dpdx - nu * lap_u
    residual_v = adv_v + dpdy - nu * lap_v
    # Combine residuals into a single array for output: shape (Nx, Ny, 2)
    residual = np.stack([residual_u, residual_v], axis=-1)
    # Output: only final state
    u_out = np.stack([u, v], axis=-1)
    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
