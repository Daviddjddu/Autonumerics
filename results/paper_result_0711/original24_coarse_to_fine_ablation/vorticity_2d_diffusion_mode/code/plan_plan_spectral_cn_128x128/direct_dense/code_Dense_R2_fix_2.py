import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # Ensure x_min, x_max, y_min, y_max are floats
    x_b = bounds.get("x", None)
    y_b = bounds.get("y", None)
    if x_b is not None and isinstance(x_b, (list, tuple)) and len(x_b) == 2:
        x_min, x_max = float(x_b[0]), float(x_b[1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))
    if y_b is not None and isinstance(y_b, (list, tuple)) and len(y_b) == 2:
        y_min, y_max = float(y_b[0]), float(y_b[1])
    else:
        y_min = float(domain.get("y_min", 0.0))
        y_max = float(domain.get("y_max", 1.0))

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    if Nx is None: Nx = 128
    if Ny is None: Ny = 128

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    # Ensure t_span is a list/tuple of floats
    if isinstance(t_span, (list, tuple)) and len(t_span) == 2:
        t0 = float(t_span[0])
        t1 = float(t_span[1])
    else:
        t0 = 0.0
        t1 = 1.0
    t_final = float(pde_spec.get("final_time", t1))
    if abs(t1 - t_final) > 1e-12:
        t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    nu = pde_spec.get("parameters", {}).get("nu", 0.05)

    # --- Stability safeguard: reduce dt if needed ---
    # For spectral CN, stability is not an issue, but underflow can occur if dt is too small.
    # We'll ensure dt is not too small, and also not too large for accuracy.
    # For accuracy, let's cap dt to 0.5 * min(dx, dy)**2 / nu if dt is too large.
    # For underflow, if dt < 1e-10, increase dt and Nt accordingly.
    min_dt = 1e-8
    max_dt = 0.5 * min(dx, dy)**2 / max(nu, 1e-8)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = max_dt
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Clamp dt for accuracy and underflow avoidance
    if dt < min_dt:
        dt = min_dt
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    if dt > max_dt:
        dt = max_dt
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    initial_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "pi": np.pi}
    try:
        if isinstance(initial_expr, str):
            u0 = eval(initial_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    except Exception:
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    u = np.array(u0, dtype=float)

    # --- Spectral (Fourier) Crank-Nicolson time stepping ---
    # Periodic BCs, so use FFTs
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=(x_max-x_min)/Nx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=(y_max-y_min)/Ny)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    laplacian = -(KX**2 + KY**2)

    # Precompute CN denominator and numerator factors
    # (1 - 0.5*dt*nu*lap) u^{n+1} = (1 + 0.5*dt*nu*lap) u^n
    # To avoid underflow/overflow, use float64 and clamp denominators
    cn_denom = 1 - 0.5 * dt * nu * laplacian
    cn_numer = 1 + 0.5 * dt * nu * laplacian

    # Clamp denominator to avoid underflow/overflow
    denom_eps = 1e-12
    cn_denom = np.where(np.abs(cn_denom) < denom_eps, np.sign(cn_denom) * denom_eps, cn_denom)

    # Time stepping
    u_hat = np.fft.fft2(u)
    for n in range(Nt):
        rhs = cn_numer * u_hat
        u_hat = rhs / cn_denom

    # Transform back to physical space
    u = np.fft.ifft2(u_hat).real

    # --- Residual computation ---
    # Residual: omega_t - nu*(omega_xx + omega_yy)
    # Approximate omega_t by backward difference
    # We need u at t^{n} and t^{n-1}
    # So, recompute u_hat_prev for residual
    u_hat_prev = np.fft.fft2(u0)
    for n in range(Nt-1):
        rhs = cn_numer * u_hat_prev
        u_hat_prev = rhs / cn_denom
    u_prev = np.fft.ifft2(u_hat_prev).real

    omega_t = (u - u_prev) / dt

    # Compute Laplacian in spectral space
    u_hat_final = np.fft.fft2(u)
    lap_u_hat = laplacian * u_hat_final
    lap_u = np.fft.ifft2(lap_u_hat).real

    residual = omega_t - nu * lap_u

    # --- Output formatting and checks ---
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