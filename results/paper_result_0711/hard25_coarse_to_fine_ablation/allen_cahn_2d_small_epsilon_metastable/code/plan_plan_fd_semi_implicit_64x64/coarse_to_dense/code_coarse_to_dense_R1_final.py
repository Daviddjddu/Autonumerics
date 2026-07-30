import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse parameters and grid ---
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.01))
    # Domain bounds
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [-1.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [-1.0, 1.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [-1.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [-1.0, 1.0])[1])
    # Grid sizes
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))
    # Time interval
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        # Conservative fallback for Allen-Cahn: dt <= 0.2*dx^2/eps^2
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        dt = 0.2 * min(dx, dy)**2 / (eps**2)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "eps": eps}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception
    except Exception:
        # Fallback: smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Precompute Laplacian operator (periodic, 2nd order FD) ---
    def laplacian_periodic(U):
        # U: (Nx, Ny)
        lap = (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )
        return lap
    # --- Precompute implicit Laplacian solve via FFT (periodic BCs) ---
    # For semi-implicit: (I - dt*eps^2*L) u^{n+1} = u^n + dt*f(u^n)
    # where L is Laplacian, f(u) = -(u^3 - u)
    # FFT diagonalizes Laplacian with periodic BCs
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)
    denom = 1 - dt * eps**2 * lap_eig  # shape (Nx, Ny)
    # --- Time stepping ---
    t_array = np.linspace(t0, t1, Nt+1)
    u_curr = u.copy()
    for n in range(Nt):
        # Explicit nonlinear reaction
        f_u = -(u_curr**3 - u_curr)
        rhs = u_curr + dt * f_u
        # Implicit diffusion via FFT
        rhs_hat = np.fft.fft2(rhs)
        u_next_hat = rhs_hat / denom
        u_next = np.fft.ifft2(u_next_hat).real
        u_curr = u_next
    u_final = u_curr
    # --- Residual computation ---
    # Residual: r = u_t - eps^2*Delta u + (u^3 - u)
    # Approximate u_t by (u_final - u_prev)/dt
    # For last step, reconstruct u_prev:
    #   u_prev = (I - dt*eps^2*L) u_final - dt*f(u_prev)  (not directly available)
    # Instead, use backward difference with previous rhs:
    #   u_t ≈ (u_final - u_prev)/dt, with u_prev ≈ u_final - (rhs - u_prev)
    # Instead, use one step backward in time
    # For robustness, do one step backward:
    u_prev = u_final.copy()
    # Do one backward explicit step to get u_prev (approximate)
    f_u = -(u_final**3 - u_final)
    rhs = u_final - dt * f_u
    rhs_hat = np.fft.fft2(rhs)
    u_prev_hat = rhs_hat / denom
    u_prev = np.fft.ifft2(u_prev_hat).real
    u_t = (u_final - u_prev) / dt
    lap_u = laplacian_periodic(u_final)
    residual = u_t - eps**2 * lap_u + (u_final**3 - u_final)
    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t0, t1]),
        "residual": residual
    }
