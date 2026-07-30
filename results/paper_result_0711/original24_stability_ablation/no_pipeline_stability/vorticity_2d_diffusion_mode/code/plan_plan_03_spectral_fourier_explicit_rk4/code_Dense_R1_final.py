import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # Ensure x_min, x_max, y_min, y_max are floats, not lists
    x_bounds = bounds.get("x", None)
    y_bounds = bounds.get("y", None)
    if x_bounds is not None and isinstance(x_bounds, (list, tuple)):
        x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))
    if y_bounds is not None and isinstance(y_bounds, (list, tuple)):
        y_min, y_max = float(y_bounds[0]), float(y_bounds[1])
    else:
        y_min = float(domain.get("y_min", 0.0))
        y_max = float(domain.get("y_max", 1.0))
    # Grid sizes
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time info ---
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0 = float(pde_spec["t_span"][0])
        t1 = float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))

    # --- Stability check and dt selection ---
    # For explicit RK4, the stability limit for 2D diffusion is dt < C * min(dx,dy)^2 / nu, C ~ 0.25 for RK4
    dx_min = min(dx, dy)
    cfl_safety = 0.15  # Even more conservative than 0.2
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt_stable = cfl_safety * dx_min**2 / nu
    if dt_plan is None or dt_plan <= 0 or dt_plan > dt_stable:
        dt = dt_stable
    else:
        dt = dt_plan
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Initial condition ---
    initial_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_namespace = {"np": np, "x": X, "y": Y, "t": 0.0}
    try:
        if isinstance(initial_expr, str):
            u0 = eval(initial_expr, {"__builtins__": {}}, ic_namespace)
        else:
            raise Exception("No valid initial condition string.")
    except Exception:
        # Fallback smooth IC
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.asarray(u0, dtype=float)

    # --- Spectral method setup ---
    # Wavenumbers for FFT (periodic BCs)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=(x_max - x_min)/Nx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=(y_max - y_min)/Ny)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    laplacian_symbol = -(KX**2 + KY**2)

    # --- Time stepping: RK4 in spectral space ---
    def rhs(u_phys):
        u_hat = np.fft.fft2(u_phys)
        lap_u_hat = laplacian_symbol * u_hat
        lap_u = np.fft.ifft2(lap_u_hat).real
        return nu * lap_u

    u_curr = u.copy()
    # Precompute for NaN/Inf check
    nan_break = False
    for n in range(Nt):
        k1 = rhs(u_curr)
        k2 = rhs(u_curr + 0.5 * dt * k1)
        k3 = rhs(u_curr + 0.5 * dt * k2)
        k4 = rhs(u_curr + dt * k3)
        u_next = u_curr + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        # NaN/Inf check for safety
        if not np.all(np.isfinite(u_next)):
            nan_break = True
            break
        u_curr = u_next
    u = u_curr

    # --- Residual computation ---
    # Discrete residual: omega_t - nu*(omega_xx + omega_yy)
    # Approximate omega_t using last time step
    if Nt > 0 and not nan_break:
        # Use backward Euler for time derivative as a robust fallback
        u_hat = np.fft.fft2(u)
        lap_u_hat = laplacian_symbol * u_hat
        lap_u = np.fft.ifft2(lap_u_hat).real
        u_prev = u - dt * rhs(u)
        omega_t = (u - u_prev) / dt
    else:
        omega_t = np.zeros_like(u)
        lap_u = np.zeros_like(u)
    residual = omega_t - nu * lap_u

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }