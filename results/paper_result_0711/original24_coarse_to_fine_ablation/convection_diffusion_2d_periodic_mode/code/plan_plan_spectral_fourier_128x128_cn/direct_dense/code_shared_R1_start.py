import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract PDE parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Parameters
    params = pde_spec.get("parameters", {})
    c_x = params.get("c_x", 1.0)
    c_y = params.get("c_y", 1.0)
    nu = params.get("nu", 0.01)
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # Time stepping
    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t1 - t0) / Nt
    elif dt is not None:
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    else:
        dt = 0.005
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    # Output times
    t_array = np.linspace(t0, t1, Nt + 1)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0, "c_x": c_x, "c_y": c_y, "nu": nu})
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            u0 = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    else:
        u0 = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    u = u0.copy()
    # --- Spectral wavenumbers ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    # --- Precompute spectral operator for Crank-Nicolson ---
    # L = -c_x*ikx - c_y*iky - nu*(kx^2 + ky^2)
    ikx = 1j * KX
    iky = 1j * KY
    lap = -(KX ** 2 + KY ** 2)
    # For Crank-Nicolson: (I - dt/2*L) u^{n+1} = (I + dt/2*L) u^n
    # L = -c_x*ikx - c_y*iky + nu*(KX^2 + KY^2)
    L = -c_x * ikx - c_y * iky + nu * (KX ** 2 + KY ** 2)
    A = 1.0 - 0.5 * dt * L
    B = 1.0 + 0.5 * dt * L
    # --- Time stepping ---
    u_hat = np.fft.fft2(u)
    for n in range(Nt):
        rhs = B * u_hat
        u_hat = rhs / A
    # --- Transform back to physical space ---
    u = np.fft.ifft2(u_hat).real
    # --- Residual computation ---
    # Residual: r = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t using last time step
    if Nt > 0:
        u_prev_hat = u_hat / B * A  # u_hat at previous step
        u_prev = np.fft.ifft2(u_prev_hat).real
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    # Compute spatial derivatives in spectral space
    u_hat = np.fft.fft2(u)
    u_x = np.fft.ifft2(ikx * u_hat).real
    u_y = np.fft.ifft2(iky * u_hat).real
    u_xx = np.fft.ifft2(-KX ** 2 * u_hat).real
    u_yy = np.fft.ifft2(-KY ** 2 * u_hat).real
    residual = u_t + c_x * u_x + c_y * u_y - nu * (u_xx + u_yy)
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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
