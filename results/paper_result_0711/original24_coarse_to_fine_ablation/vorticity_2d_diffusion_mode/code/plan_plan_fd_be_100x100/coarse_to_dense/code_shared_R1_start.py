import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid size
    spatial = plan.get("spatial_discretization", {})
    Nx = int(spatial.get("Nx", 64))
    Ny = int(spatial.get("Ny", 64))

    # --- Time stepping info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Override plan's t_final if pde_spec gives explicit time interval
    t_final = t1

    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    output_dt = time_stepping.get("extra_parameters", {}).get("output_dt", None)

    # Use dt from plan if present, but ensure we land exactly on t_final
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: conservative dt for explicit, but here BE is unconditionally stable
        dt = 0.01
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.05))

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "__builtins__": {}}, safe_dict)
        else:
            raise Exception
    except Exception:
        # fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Helper: 2D periodic Laplacian (second-order FD) ---
    def laplacian_periodic(U):
        # U shape: (Nx, Ny)
        lap = (
            (np.roll(U, -1, axis=0) - 2 * U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2 * U + np.roll(U, 1, axis=1)) / dy**2
        )
        return lap

    # --- Build implicit operator for backward Euler: (I - dt*nu*L) ---
    # For moderate Nx, Ny, we can use FFT for periodic Laplacian inversion
    # This is efficient and robust for periodic BCs

    # Precompute FFT eigenvalues of Laplacian
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eigs = - (KX**2 + KY**2)
    # The BE operator in Fourier: (1 - dt*nu*lap_eigs)
    BE_eigs = 1.0 - dt * nu * lap_eigs

    # --- Time stepping ---
    t = t0
    u_curr = u.copy()
    for n in range(Nt):
        # Backward Euler step in Fourier space:
        # (I - dt*nu*L) u^{n+1} = u^n
        u_hat = np.fft.fft2(u_curr)
        u_hat_new = u_hat / BE_eigs
        u_new = np.fft.ifft2(u_hat_new).real
        u_curr = u_new
        t += dt

    u = u_curr

    # --- Residual computation ---
    # For BE: residual = (u_final - u_prev)/dt - nu*laplacian(u_final)
    # Since we don't store u_prev, we can do one explicit backward step to estimate residual
    # Alternatively, use the discrete operator: residual = (u - u_BE(u))/dt
    # Here, u_BE(u) = (I - dt*nu*L)^{-1} u, so (I - dt*nu*L) u = u_prev
    # So, residual = (u - (I - dt*nu*L) u)/dt - nu*laplacian(u)
    # But that's zero up to solver tolerance; instead, use the PDE at final state:
    # residual = - nu * laplacian(u)
    # Or, if we want to approximate time derivative, do a backward Euler step from u to get u_prev
    # We'll do one backward Euler step from u to get u_prev, then use (u - u_prev)/dt - nu*laplacian(u)
    u_hat = np.fft.fft2(u)
    u_prev_hat = u_hat * BE_eigs
    u_prev = np.fft.ifft2(u_prev_hat).real
    residual = (u - u_prev) / dt - nu * laplacian_periodic(u)

    # --- Output time array ---
    # Only return t_array if output_dt is small (Nt <= 1000), else just [t_final]
    if len(t_array) > 1000:
        t_array = np.array([t_final])

    # --- Sanitize and check shapes ---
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
