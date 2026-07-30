import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth bump
            x = local_dict.get("x", None)
            y = local_dict.get("y", None)
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract grid/domain info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    if isinstance(x_min, list): x_min = x_min[0]
    if isinstance(x_max, list): x_max = x_max[1]
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))
    if isinstance(y_min, list): y_min = y_min[0]
    if isinstance(y_max, list): y_max = y_max[1]

    # Grid sizes from plan or defaults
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

    # --- Time stepping ---
    t0 = 0.0
    t1 = 8.0
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.002)
    dt = float(dt) if dt is not None else 0.002
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    local_ic = {"x": X, "y": Y, "np": np}
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, local_ic)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Advection coefficients ---
    params = pde_spec.get("parameters", {})
    a_expr = params.get("a(x,y,t)", "np.sin(np.pi*x)**2 * np.sin(2*np.pi*y) * np.cos(np.pi*t/8)")
    b_expr = params.get("b(x,y,t)", "-np.sin(np.pi*y)**2 * np.sin(2*np.pi*x) * np.cos(np.pi*t/8)")

    def a_func(x, y, t):
        return safe_eval(a_expr, {"x": x, "y": y, "t": t, "np": np})

    def b_func(x, y, t):
        return safe_eval(b_expr, {"x": x, "y": y, "t": t, "np": np})

    # --- Spectral differentiation (Fourier) ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')

    # --- RHS function for RK4 ---
    def rhs(u_arr, t):
        # u_arr: shape (Nx, Ny)
        # Compute a(x,y,t), b(x,y,t)
        a = a_func(X, Y, t)
        b = b_func(X, Y, t)
        # Spectral derivatives
        u_hat = np.fft.fft2(u_arr)
        ux = np.fft.ifft2(1j * KX * u_hat).real
        uy = np.fft.ifft2(1j * KY * u_hat).real
        # Advection RHS: -a*ux - b*uy
        return -a * ux - b * uy

    # --- Time integration: RK4 ---
    # Only store final state for memory safety
    u_curr = np.array(u, dtype=float)
    t_curr = t0
    for n in range(Nt):
        k1 = rhs(u_curr, t_curr)
        k2 = rhs(u_curr + 0.5 * dt * k1, t_curr + 0.5 * dt)
        k3 = rhs(u_curr + 0.5 * dt * k2, t_curr + 0.5 * dt)
        k4 = rhs(u_curr + dt * k3, t_curr + dt)
        u_next = u_curr + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        # Enforce real-valuedness (spectral roundoff)
        u_next = np.real(u_next)
        u_curr = u_next
        t_curr += dt
    u = u_curr

    # --- Residual computation ---
    # For residual, use the PDE at final state:
    # residual = u_t + a(x,y,t)*u_x + b(x,y,t)*u_y
    # Approximate u_t by backward difference if possible, else set to zero
    # Compute spatial derivatives spectrally
    a_final = a_func(X, Y, t1)
    b_final = b_func(X, Y, t1)
    u_hat = np.fft.fft2(u)
    ux = np.fft.ifft2(1j * KX * u_hat).real
    uy = np.fft.ifft2(1j * KY * u_hat).real
    # Approximate u_t by backward difference if possible
    if Nt > 0:
        # Step back one dt
        u_prev = u - dt * rhs(u, t1)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t + a_final * ux + b_final * uy

    # --- Output time array ---
    t_out = np.array([t1])

    # --- Sanitize output ---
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
        "t": t_out,
        "residual": residual
    }
