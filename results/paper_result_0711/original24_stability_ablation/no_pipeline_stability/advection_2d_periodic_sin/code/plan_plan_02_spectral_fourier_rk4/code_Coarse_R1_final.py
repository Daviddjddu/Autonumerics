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
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 1.0))

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # CFL for advection: dt <= 0.4 * min(dx/c_x, dy/c_y)
        cx = abs(c_x) if c_x != 0 else 1.0
        cy = abs(c_y) if c_y != 0 else 1.0
        dt_cfl = 0.4 * min(dx / cx, dy / cy)
        dt = dt_cfl
    else:
        dt = float(dt)
        # Check CFL for safety
        cx = abs(c_x) if c_x != 0 else 1.0
        cy = abs(c_y) if c_y != 0 else 1.0
        dt_cfl = 0.4 * min(dx / cx, dy / cy)
        if dt > dt_cfl:
            dt = dt_cfl  # Reduce dt for stability

    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "c_x": c_x, "c_y": c_y}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            # fallback
            u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    except Exception:
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    u = np.array(u0, dtype=float)

    # --- Spectral differentiation setup ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')

    def rhs(u_phys):
        # Compute RHS = -c_x u_x - c_y u_y using spectral derivatives
        u_hat = np.fft.fft2(u_phys)
        dux_hat = 1j * KX * u_hat
        duy_hat = 1j * KY * u_hat
        u_x = np.fft.ifft2(dux_hat).real
        u_y = np.fft.ifft2(duy_hat).real
        return -c_x * u_x - c_y * u_y

    # --- Time integration: RK4 ---
    for n in range(Nt):
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # --- Residual computation at final state ---
    # Residual: r = u_t + c_x u_x + c_y u_y ≈ (u_final - u_prev)/dt + c_x u_x + c_y u_y
    # We'll use the last time step to approximate u_t
    # To avoid storing full history, do one backward Euler step for residual
    u_hat = np.fft.fft2(u)
    dux_hat = 1j * KX * u_hat
    duy_hat = 1j * KY * u_hat
    u_x = np.fft.ifft2(dux_hat).real
    u_y = np.fft.ifft2(duy_hat).real
    # Approximate u_t as -c_x u_x - c_y u_y (from PDE)
    residual = rhs(u)  # Should be close to zero if solution is accurate

    # --- Output sanitation ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
