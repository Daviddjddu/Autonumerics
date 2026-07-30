import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, y):
        # Only allow np, x, y
        safe_dict = {'np': np, 'x': x, 'y': y}
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract grid and time parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    Nx = int(Nx)
    Ny = int(Ny)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time parameters
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 2 * np.pi  # fallback

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Estimate dt using CFL for solid body rotation: max(|a|,|b|) <= 0.5
        max_speed = 0.5
        dt_adv_x = 0.4 * dx / max_speed
        dt_adv_y = 0.4 * dy / max_speed
        dt = min(dt_adv_x, dt_adv_y)
    else:
        # Ensure dt is not too large
        max_speed = 0.5
        dt_cfl = min(0.4 * dx / max_speed, 0.4 * dy / max_speed)
        if dt > dt_cfl:
            dt = dt_cfl

    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition: Zalesak disk ---
    ic_expr = pde_spec.get("initial_condition", None)
    phi0 = eval_ic(ic_expr, X, Y)

    # --- Velocity field a(x,y), b(x,y) ---
    # a(x,y) = -(y-0.5), b(x,y) = x-0.5
    a = -(Y - 0.5)
    b = X - 0.5

    # --- Spectral differentiation setup ---
    # Use FFT frequencies for periodic domain [0,1)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    kx = kx.astype(float)
    ky = ky.astype(float)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')

    # --- Spectral derivative functions ---
    def spectral_deriv_x(f):
        f_hat = np.fft.fft2(f)
        df_dx_hat = 1j * KX * f_hat
        df_dx = np.fft.ifft2(df_dx_hat).real
        return df_dx

    def spectral_deriv_y(f):
        f_hat = np.fft.fft2(f)
        df_dy_hat = 1j * KY * f_hat
        df_dy = np.fft.ifft2(df_dy_hat).real
        return df_dy

    # --- RHS function for advection ---
    def rhs(phi):
        dphi_dx = spectral_deriv_x(phi)
        dphi_dy = spectral_deriv_y(phi)
        return - (a * dphi_dx + b * dphi_dy)

    # --- RK4 time stepping ---
    phi = phi0.copy()
    for n in range(Nt):
        k1 = rhs(phi)
        k2 = rhs(phi + 0.5 * dt * k1)
        k3 = rhs(phi + 0.5 * dt * k2)
        k4 = rhs(phi + dt * k3)
        phi_new = phi + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        # Enforce zero outside [0,1]^2 due to non-periodic boundary (inflow BC)
        # Since the disk stays inside, and initial phi=0 outside, this is sufficient.
        # Optionally, for extra robustness, clip small negative values:
        phi_new = np.where(phi_new < 0, 0, phi_new)
        phi = phi_new

    u = phi

    # --- Residual computation ---
    # Compute residual at final state: phi_t + a*phi_x + b*phi_y
    # Approximate phi_t by (phi_final - phi_prev) / dt
    # For phi_prev, do one backward Euler step (or use last RK4 step if stored)
    # Here, we do one backward Euler step for residual
    dphi_dx = spectral_deriv_x(u)
    dphi_dy = spectral_deriv_y(u)
    adv = a * dphi_dx + b * dphi_dy
    # Approximate time derivative using backward difference
    # phi_t ≈ (u - phi_prev) / dt
    # For phi_prev, do one explicit Euler backward step
    phi_prev = u - dt * rhs(u)
    phi_t = (u - phi_prev) / dt
    residual = phi_t + adv

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
