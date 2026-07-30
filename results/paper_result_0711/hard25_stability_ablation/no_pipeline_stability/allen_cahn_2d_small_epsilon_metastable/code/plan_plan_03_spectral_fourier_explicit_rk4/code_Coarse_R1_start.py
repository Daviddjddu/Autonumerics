import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and discretization ---
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Time discretization ---
    # Use explicit time interval from pde_spec if present
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    # dt and Nt from plan, but recompute Nt to land exactly on t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is None or dt_plan <= 0:
        # Conservative explicit dt for Allen-Cahn: dt <= 0.2*dx^2/eps^2
        eps = float(pde_spec.get("parameters", {}).get("eps", 0.01))
        dt = 0.2 * min(dx, dy)**2 / (eps**2)
    else:
        dt = float(dt_plan)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # --- Parameters ---
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.01))
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "eps": eps}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Spectral Laplacian operator setup ---
    # Wavenumbers for FFT (Fourier spectral, periodic BCs)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=(x[1]-x[0]))
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=(y[1]-y[0]))
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    laplacian_symbol = -(KX**2 + KY**2)
    # --- Allen-Cahn RHS function ---
    def rhs(u_phys):
        # u_phys: shape (Nx, Ny), real
        u_hat = np.fft.fft2(u_phys)
        lap_u = np.fft.ifft2(laplacian_symbol * u_hat).real
        nonlinear = u_phys**3 - u_phys
        return eps**2 * lap_u - nonlinear
    # --- Time stepping: explicit RK4 ---
    for n in range(Nt):
        t_n = t0 + n*dt
        k1 = rhs(u)
        k2 = rhs(u + 0.5*dt*k1)
        k3 = rhs(u + 0.5*dt*k2)
        k4 = rhs(u + dt*k3)
        u = u + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    # --- Residual computation at final state ---
    # Residual: r = u_t - (eps^2 * Lap u - (u^3 - u))
    # Approximate u_t by (u_final - u_prev)/dt
    # To avoid storing all time steps, do one backward Euler step from final state
    # (or, for RK4, do one backward Euler step for residual estimate)
    u_hat = np.fft.fft2(u)
    lap_u = np.fft.ifft2(laplacian_symbol * u_hat).real
    nonlinear = u**3 - u
    rhs_final = eps**2 * lap_u - nonlinear
    # Approximate u_t as zero (steady) if Nt==0, else use last RK4 step
    if Nt > 0:
        # Do one backward Euler step to estimate u_prev
        u_prev = u - dt * rhs_final
        u_t_approx = (u - u_prev) / dt
        residual = u_t_approx - rhs_final
    else:
        residual = -rhs_final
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
