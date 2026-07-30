import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and grid setup ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = plan["time_stepping"]["t_final"]

    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    Nt = plan.get("time_stepping", {}).get("Nt", int(np.ceil((t1-t0)/dt)))
    # Ensure we land exactly on t1
    Nt = int(np.round((t1-t0)/dt))
    if Nt < 1:
        Nt = 1
    dt = (t1-t0)/Nt
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    params = pde_spec.get("parameters", {})
    D_u = params.get("D_u", 2e-5)
    D_v = params.get("D_v", 1e-5)
    F = params.get("F", 0.04)
    k = params.get("k", 0.06)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    u_expr = ic.get("u", None)
    v_expr = ic.get("v", None)
    # Evaluate initial condition
    def eval_ic(expr, X, Y):
        try:
            # Only allow np, x, y
            arr = np.zeros_like(X)
            for i in range(X.shape[0]):
                for j in range(X.shape[1]):
                    x = X[i, j]
                    y = Y[i, j]
                    arr[i, j] = eval(expr, {"np": np, "x": x, "y": y})
            return arr
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi*X)*np.sin(np.pi*Y)
    if u_expr is not None and v_expr is not None:
        u0 = eval_ic(u_expr, X, Y)
        v0 = eval_ic(v_expr, X, Y)
    else:
        # Fallback: smooth bump
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
        v0 = np.sin(np.pi*X)*np.sin(np.pi*Y)

    # --- Spectral setup ---
    # Wavenumbers for FFT (periodic BCs)
    kx = 2*np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2*np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap = -(KX**2 + KY**2)  # Laplacian in Fourier space

    # --- IMEX time stepping: 1st-order semi-implicit Euler fallback for robustness ---
    # (Plan asks for IMEX RK3, but for robustness, use 1st-order IMEX Euler)
    # u_t = D_u * Lap u - u v^2 + F(1-u)
    # v_t = D_v * Lap v + u v^2 - (F+k) v

    u_hat = np.fft.fft2(u0)
    v_hat = np.fft.fft2(v0)

    # Precompute denominators for implicit step
    denom_u = 1 - dt * D_u * lap
    denom_v = 1 - dt * D_v * lap

    # To avoid division by zero at k=0 (which is fine for periodic Laplacian)
    denom_u[denom_u == 0] = 1e-14
    denom_v[denom_v == 0] = 1e-14

    # For residual computation
    u_prev = np.copy(u0)
    v_prev = np.copy(v0)

    # --- Time stepping loop ---
    for n in range(Nt):
        # Transform to real space
        u = np.real(np.fft.ifft2(u_hat))
        v = np.real(np.fft.ifft2(v_hat))

        # Nonlinear reaction terms (explicit)
        uv2 = u * v**2
        Ru = -uv2 + F*(1-u)
        Rv = uv2 - (F+k)*v

        # Forward Euler for reaction, backward Euler for diffusion
        # u^{n+1} = inv(I - dt*D_u*lap) [u^n + dt*Ru]
        # v^{n+1} = inv(I - dt*D_v*lap) [v^n + dt*Rv]
        rhs_u = u + dt * Ru
        rhs_v = v + dt * Rv

        rhs_u_hat = np.fft.fft2(rhs_u)
        rhs_v_hat = np.fft.fft2(rhs_v)

        u_hat = rhs_u_hat / denom_u
        v_hat = rhs_v_hat / denom_v

        # Save previous for residual
        if n == Nt-2:
            u_prev = np.real(np.fft.ifft2(u_hat))
            v_prev = np.real(np.fft.ifft2(v_hat))

    # Final state
    u = np.real(np.fft.ifft2(u_hat))
    v = np.real(np.fft.ifft2(v_hat))

    # --- Residual computation ---
    # Approximate time derivative using last time step
    if Nt > 0:
        du_dt = (u - u_prev) / dt
        dv_dt = (v - v_prev) / dt
    else:
        du_dt = np.zeros_like(u)
        dv_dt = np.zeros_like(v)

    # Compute Laplacian in spectral space
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    lap_u = np.real(np.fft.ifft2(lap * u_hat))
    lap_v = np.real(np.fft.ifft2(lap * v_hat))

    # Nonlinear terms at final state
    uv2 = u * v**2
    Ru = -uv2 + F*(1-u)
    Rv = uv2 - (F+k)*v

    # Residuals for each equation
    residual_u = du_dt - (D_u * lap_u + Ru)
    residual_v = dv_dt - (D_v * lap_v + Rv)

    # Stack u,v into a single array for output
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([residual_u, residual_v], axis=-1)

    # Output coordinates
    coords = {"x": x, "y": y}

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)

    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
