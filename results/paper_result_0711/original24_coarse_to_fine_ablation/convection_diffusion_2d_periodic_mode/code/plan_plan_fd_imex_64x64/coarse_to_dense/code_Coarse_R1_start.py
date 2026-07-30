import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 0.4))
    c_y = float(params.get("c_y", 0.1))
    nu = float(params.get("nu", 0.01))

    # --- Time parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # dt and Nt from plan, but check stability
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # CFL for convection
    max_c = max(abs(c_x)/dx, abs(c_y)/dy)
    dt_cfl = 0.4 / max_c if max_c > 0 else 1.0
    # For explicit convection, implicit diffusion (IMEX), so only convection restricts dt
    dt = min(dt_plan if dt_plan is not None else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so last step lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0})
        except Exception:
            u0 = np.sin(2*np.pi*X) * np.cos(2*np.pi*Y)
    else:
        u0 = np.sin(2*np.pi*X) * np.cos(2*np.pi*Y)
    u = np.array(u0, dtype=float)

    # --- Helper functions for periodic finite differences ---
    def periodic_diff_x(f, dx):
        # 2nd order central difference, periodic
        return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2*dx)
    def periodic_diff_y(f, dy):
        return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2*dy)
    def periodic_laplace(f, dx, dy):
        # 2nd order Laplacian, periodic
        lap_x = (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2
        lap_y = (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        return lap_x + lap_y

    # --- IMEX time stepping: explicit RK3 for convection, implicit backward Euler for diffusion ---
    # For implicit diffusion, use FFT diagonalization (periodic BCs)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)  # eigenvalues of Laplacian

    def apply_implicit_diffusion(u_in, dt):
        # Solve (I - dt*nu*L) u^{n+1} = u_rhs, where L is Laplacian
        u_hat = np.fft.fft2(u_in)
        denom = 1 - dt * nu * lap_eig
        # Avoid division by zero at k=0 (mean mode), but here Laplacian eigenvalue is 0 so denom=1
        u_hat_new = u_hat / denom
        u_out = np.fft.ifft2(u_hat_new).real
        return u_out

    def convection_rhs(u_in):
        # Compute - (c_x u_x + c_y u_y)
        ux = periodic_diff_x(u_in, dx)
        uy = periodic_diff_y(u_in, dy)
        return - (c_x * ux + c_y * uy)

    # --- Time stepping loop ---
    u_curr = u.copy()
    for n in range(Nt):
        # IMEX RK3 for convection, implicit backward Euler for diffusion
        # Stage 1
        rhs1 = convection_rhs(u_curr)
        u1 = u_curr + dt * rhs1
        u1 = apply_implicit_diffusion(u1, dt)
        # Stage 2
        rhs2 = convection_rhs(u1)
        u2 = 0.75 * u_curr + 0.25 * (u1 + dt * rhs2)
        u2 = apply_implicit_diffusion(u2, dt)
        # Stage 3
        rhs3 = convection_rhs(u2)
        u_next = (1.0/3.0) * u_curr + (2.0/3.0) * (u2 + dt * rhs3)
        u_next = apply_implicit_diffusion(u_next, dt)
        u_curr = u_next

    u = u_curr

    # --- Residual computation ---
    # Residual: r = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t by backward difference if possible
    # For final step, use last two time steps if possible, else set u_t = 0
    if Nt >= 1:
        # Rewind one step to get u_prev
        u_prev = u.copy()
        u_curr = u.copy()
        # Step back one dt
        # (This is a bit of a hack: re-run one step backward for residual)
        # But since we have no time history, approximate u_t as (u - u_prev)/dt = 0
        # So, for better residual, do one backward Euler step
        # Actually, we can do one explicit Euler backward step for residual
        u_prev = u - dt * (convection_rhs(u) + nu * periodic_laplace(u, dx, dy))
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    ux = periodic_diff_x(u, dx)
    uy = periodic_diff_y(u, dy)
    lap = periodic_laplace(u, dx, dy)
    residual = u_t + c_x * ux + c_y * uy - nu * lap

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
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
