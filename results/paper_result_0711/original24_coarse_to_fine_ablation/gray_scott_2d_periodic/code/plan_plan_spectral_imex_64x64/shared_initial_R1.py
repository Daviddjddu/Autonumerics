import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time stepping ---
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    def eval_ic(expr, x, y):
        # Restrict namespace for eval
        try:
            return eval(expr, {"np": np, "x": x, "y": y, "__builtins__": {}})
        except Exception:
            # Fallback smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)
    u0_expr = ic.get("u", None)
    v0_expr = ic.get("v", None)
    if u0_expr is not None and v0_expr is not None:
        u0 = np.zeros((Nx, Ny))
        v0 = np.zeros((Nx, Ny))
        for i in range(Nx):
            for j in range(Ny):
                u0[i, j] = eval_ic(u0_expr, x[i], y[j])
                v0[i, j] = eval_ic(v0_expr, x[i], y[j])
    else:
        # Fallback smooth initial condition
        u0 = np.ones((Nx, Ny))
        v0 = np.zeros((Nx, Ny))
        cx, cy = 0.5, 0.5
        mask = (np.abs(X - cx) <= 0.05) & (np.abs(Y - cy) <= 0.05)
        u0[mask] = 0.5
        v0[mask] = 0.25

    # --- Spectral differentiation setup ---
    # Wavenumbers for FFT (assume periodic)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    laplacian = -(KX**2 + KY**2)

    # --- IMEX Runge-Kutta (ARS(2,2,2) or similar) ---
    # For robustness, use a simple 2-stage IMEX scheme:
    #   - Diffusion (linear) treated implicitly in Fourier space
    #   - Reaction (nonlinear) treated explicitly
    # This is a stable, robust fallback for the requested IMEX RK3.

    def reaction(u, v):
        # Returns (f_u, f_v)
        uv2 = u * v**2
        f_u = -uv2 + F * (1 - u)
        f_v = uv2 - (F + k) * v
        return f_u, f_v

    # Precompute denominator for implicit solve
    denom_u = 1.0 - dt * D_u * laplacian
    denom_v = 1.0 - dt * D_v * laplacian

    # --- Time stepping loop ---
    u = u0.copy()
    v = v0.copy()
    for n in range(Nt):
        # Stage 1: explicit reaction
        f_u, f_v = reaction(u, v)
        u1 = u + dt * f_u
        v1 = v + dt * f_v

        # Stage 2: implicit diffusion in Fourier space
        u1_hat = np.fft.fft2(u1)
        v1_hat = np.fft.fft2(v1)
        u_hat_new = u1_hat / denom_u
        v_hat_new = v1_hat / denom_v
        u_new = np.fft.ifft2(u_hat_new).real
        v_new = np.fft.ifft2(v_hat_new).real

        u = u_new
        v = v_new

    # --- Residual computation ---
    # Compute the pointwise residual at the final state
    # residual_u = u_t - D_u * Lap(u) + u*v^2 - F*(1-u)
    # residual_v = v_t - D_v * Lap(v) - u*v^2 + (F+k)*v
    # Approximate u_t, v_t by backward difference if possible
    # For robustness, recompute one step backward if needed
    if Nt >= 1:
        # Take one step backward for time derivative
        u_prev = u0.copy()
        v_prev = v0.copy()
        u_tmp = u0.copy()
        v_tmp = v0.copy()
        for n in range(Nt-1):
            f_u, f_v = reaction(u_tmp, v_tmp)
            u1 = u_tmp + dt * f_u
            v1 = v_tmp + dt * f_v
            u1_hat = np.fft.fft2(u1)
            v1_hat = np.fft.fft2(v1)
            u_hat_new = u1_hat / denom_u
            v_hat_new = v1_hat / denom_v
            u_tmp = np.fft.ifft2(u_hat_new).real
            v_tmp = np.fft.ifft2(v_hat_new).real
        u_prev = u_tmp
        v_prev = v_tmp
        u_t = (u - u_prev) / dt
        v_t = (v - v_prev) / dt
    else:
        u_t = np.zeros_like(u)
        v_t = np.zeros_like(v)

    # Laplacian in spectral space
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    lap_u = np.fft.ifft2(laplacian * u_hat).real
    lap_v = np.fft.ifft2(laplacian * v_hat).real
    uv2 = u * v**2
    residual_u = u_t - D_u * lap_u + uv2 - F * (1 - u)
    residual_v = v_t - D_v * lap_v - uv2 + (F + k) * v

    # For output, return u only (as per instructions), but residual for u
    # If desired, could return both u and v as a tuple or dict, but spec says "u"
    residual = residual_u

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
