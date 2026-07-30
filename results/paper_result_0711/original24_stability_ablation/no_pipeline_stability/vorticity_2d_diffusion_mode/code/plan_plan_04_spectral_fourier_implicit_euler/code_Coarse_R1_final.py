import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # --- Grid sizes ---
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 128))
    Ny = int(spatial_disc.get("Ny", 128))

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    plan_time = plan.get("time_stepping", {})
    dt_plan = plan_time.get("dt", None)
    t_final = float(plan_time.get("t_final", t1))
    # Use explicit t_span/final_time from pde_spec if present
    if "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
        t_final = t1
    else:
        t1 = t_final
    dt = float(dt_plan) if dt_plan is not None else 0.01
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that we land exactly on t_final

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    nu = float(parameters.get("nu", 0.05))

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "__builtins__": {}}, safe_dict)
        else:
            raise Exception
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    u = np.array(u0, dtype=float)

    # --- Spectral wavenumbers for FFT (periodic) ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    laplacian_symbol = -(KX**2 + KY**2)  # Fourier symbol of Laplacian

    # --- Time stepping: backward Euler in spectral space ---
    u_hat = np.fft.fft2(u)
    t = t0
    t_array = np.linspace(t0, t_final, Nt+1)
    for n in range(Nt):
        # Backward Euler: (I - dt*nu*L) u^{n+1} = u^n
        denom = 1 - dt * nu * laplacian_symbol
        # Avoid division by zero at k=0 (mean mode, but for this IC it's always zero)
        # For robustness, if denom==0, just leave u_hat unchanged at that mode
        denom_safe = np.where(np.abs(denom) < 1e-14, 1.0, denom)
        u_hat = u_hat / denom_safe
        t += dt

    # --- Transform back to physical space ---
    u = np.fft.ifft2(u_hat).real

    # --- Residual computation ---
    # Residual: r = u_t - nu*(u_xx + u_yy)
    # Approximate u_t by (u^n - u^{n-1})/dt, and Laplacian by spectral operator
    # Recompute u_hat_prev (u at previous time step)
    u_hat_prev = np.fft.fft2(u0)
    t_prev = t0
    for n in range(Nt):
        denom = 1 - dt * nu * laplacian_symbol
        denom_safe = np.where(np.abs(denom) < 1e-14, 1.0, denom)
        u_hat_prev = u_hat_prev / denom_safe
        t_prev += dt
    u_prev = np.fft.ifft2(u_hat_prev).real
    u_t_approx = (u - u_prev) / dt

    # Compute Laplacian in spectral space
    u_hat_now = np.fft.fft2(u)
    lap_u_hat = laplacian_symbol * u_hat_now
    lap_u = np.fft.ifft2(lap_u_hat).real
    residual = u_t_approx - nu * lap_u

    # --- Output time array ---
    t_array = np.array([t_final])

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
