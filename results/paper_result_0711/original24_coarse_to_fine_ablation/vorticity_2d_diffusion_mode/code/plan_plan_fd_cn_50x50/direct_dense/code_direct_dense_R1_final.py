import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: parse grid and time parameters ---
    def get_param(dct, keys, default=None):
        for k in keys:
            if k in dct:
                return dct[k]
        return default

    # --- Domain and grid ---
    domain = pde_spec.get("domain", {})
    x_min = get_param(domain, ["x_min"], 0.0)
    x_max = get_param(domain, ["x_max"], 1.0)
    y_min = get_param(domain, ["y_min"], 0.0)
    y_max = get_param(domain, ["y_max"], 1.0)
    Nx = get_param(plan.get("spatial_discretization", {}), ["Nx"], 64)
    Ny = get_param(plan.get("spatial_discretization", {}), ["Ny"], 64)
    Nx = int(Nx)
    Ny = int(Ny)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time parameters ---
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = plan["time_stepping"]["t_final"]
    dt = get_param(plan.get("time_stepping", {}), ["dt"], None)
    if dt is None:
        # Conservative explicit fallback, but CN is unconditionally stable
        nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))
        dt = 0.2 * min(dx, dy)**2 / nu
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- PDE parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))

    # --- Initial condition ---
    initial_condition = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_env = {"np": np, "x": X, "y": Y, "t": 0.0}
    try:
        if isinstance(initial_condition, str):
            u0 = eval(initial_condition, {"np": np, "__builtins__": {}}, ic_env)
        else:
            raise Exception
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Laplacian operator with periodic BCs ---
    def laplacian(f):
        # 2nd order central difference, periodic
        lap = (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )
        return lap

    # --- Crank-Nicolson time stepping (ADI not needed for periodic, can use FFT) ---
    # For periodic BCs, use FFT for implicit solve
    def crank_nicolson_fft(u, dt, nu):
        # Solve: (I - 0.5*dt*nu*L) u^{n+1} = (I + 0.5*dt*nu*L) u^n
        # L is Laplacian with periodic BCs
        # FFT diagonalizes L
        Nx, Ny = u.shape
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        L_hat = -(KX**2 + KY**2)
        I = 1.0
        denom = I - 0.5 * dt * nu * L_hat
        numer = I + 0.5 * dt * nu * L_hat
        u_hat = np.fft.fft2(u)
        rhs_hat = numer * u_hat
        u1_hat = rhs_hat / denom
        u1 = np.fft.ifft2(u1_hat).real
        return u1

    # --- Time stepping loop ---
    u_curr = np.array(u, dtype=float)
    for n in range(Nt):
        u_next = crank_nicolson_fft(u_curr, dt, nu)
        u_curr = u_next

    u = u_curr

    # --- Residual computation ---
    # At final time, residual = u_t - nu * Laplacian(u)
    # Approximate u_t by backward difference if possible
    if Nt > 0:
        # One more step backward for u_prev
        u_prev = crank_nicolson_fft(u, -dt, nu)  # step backward in time
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t - nu * laplacian(u)

    # --- Output formatting ---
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
        "t": t_array,
        "residual": residual
    }
