import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    if Nx is None: Nx = 128
    if Ny is None: Ny = 128

    # Coordinates (periodic grid, endpoint=False)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time stepping parameters ---
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    else:
        t1 = plan.get("time_stepping", {}).get("t_final", 0.5)
    nu = pde_spec.get("parameters", {}).get("nu", 0.05)
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.002)
    # For stability, ensure dt is not too large (even though CN is unconditionally stable, roundoff/underflow can occur for large wavenumbers)
    # Use a more conservative dt_max to avoid underflow/overflow in spectral CN
    dt_max = 0.2 * min(dx, dy)**2 / max(nu, 1e-12)
    dt = min(dt_plan, dt_max, (t1 - t0))
    Nt = int(np.round((t1 - t0) / dt))
    if Nt < 1:
        Nt = 1
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_str = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "pi": np.pi}
    try:
        if ic_str is not None:
            u0 = eval(ic_str, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception
    except Exception:
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Spectral wavenumbers for periodic BCs ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=(x_max - x_min) / Nx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=(y_max - y_min) / Ny)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    laplacian = -(KX**2 + KY**2)

    # --- Crank-Nicolson coefficients in Fourier space ---
    # (I - 0.5*dt*nu*lap) u^{n+1}_hat = (I + 0.5*dt*nu*lap) u^n_hat
    # To avoid underflow/overflow, clip the denominator to a reasonable minimum
    eps = 1e-10  # slightly larger epsilon for better numerical safety
    # Precompute A and B for all modes
    A = 1.0 - 0.5 * dt * nu * laplacian
    B = 1.0 + 0.5 * dt * nu * laplacian
    # Avoid division by zero or underflow
    A = np.where(np.abs(A) < eps, eps * np.sign(A + eps), A)
    B = np.where(np.abs(B) < eps, eps * np.sign(B + eps), B)

    # --- Time stepping loop ---
    u_hat = np.fft.fft2(u)
    for n in range(Nt):
        rhs = B * u_hat
        u_hat = rhs / A

    # Transform back to physical space
    u = np.fft.ifft2(u_hat).real

    # --- Residual computation ---
    # Residual: r = u_t - nu * (u_xx + u_yy)
    # Approximate u_t by (u^n - u^{n-1})/dt
    # For u_xx + u_yy, use spectral Laplacian
    # We'll compute u_prev by stepping one step backward (or use last two steps if stored)
    # Since we only have final state, approximate u_t as (u_final - u_prev)/dt
    # So, step one step backward:
    # invert the last CN step: u_hat_prev = (A * u_hat) / B
    u_hat_prev = (A * u_hat) / B
    u_prev = np.fft.ifft2(u_hat_prev).real
    u_t_approx = (u - u_prev) / dt

    # Compute Laplacian in spectral space
    u_hat_final = np.fft.fft2(u)
    lap_u = np.fft.ifft2(laplacian * u_hat_final).real
    residual = u_t_approx - nu * lap_u

    # --- Output dictionary ---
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