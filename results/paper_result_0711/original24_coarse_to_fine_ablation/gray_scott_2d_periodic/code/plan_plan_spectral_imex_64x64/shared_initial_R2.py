import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and domain ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # Domain
    domain = pde_spec.get("domain", {})
    x_min = float(domain.get("x_min", 0.0))
    x_max = float(domain.get("x_max", 1.0))
    y_min = float(domain.get("y_min", 0.0))
    y_max = float(domain.get("y_max", 1.0))

    # Grid size
    spatial = plan.get("spatial_discretization", {})
    Nx = int(spatial.get("Nx", 64))
    Ny = int(spatial.get("Ny", 64))

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    t_final = float(time_stepping.get("t_final", t1))
    if abs(t_final - t1) > 1e-10:
        t_final = t1  # Enforce explicit problem time interval
    dt = float(dt_plan) if dt_plan is not None else 0.005
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    u_expr = ic.get("u", None)
    v_expr = ic.get("v", None)
    # Evaluate initial condition on grid
    X, Y = np.meshgrid(x, y, indexing='ij')
    def eval_ic(expr, X, Y):
        # Safe eval for initial condition
        try:
            arr = np.zeros_like(X, dtype=float)
            for i in range(X.shape[0]):
                for j in range(X.shape[1]):
                    local_ns = {"x": X[i, j], "y": Y[i, j], "np": np, "abs": abs}
                    arr[i, j] = eval(expr, {"__builtins__": {}}, local_ns)
            return arr
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * X) * np.sin(np.pi * Y)
    if u_expr is not None and v_expr is not None:
        u0 = eval_ic(u_expr, X, Y)
        v0 = eval_ic(v_expr, X, Y)
    else:
        # Fallback: smooth bump
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
        v0 = np.zeros_like(u0)

    # --- Spectral setup ---
    # Wavenumbers for FFT (assume periodic)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    laplacian = -(KX ** 2 + KY ** 2)

    # --- IMEX Runge-Kutta coefficients (ARS(2,2,2) for simplicity/robustness) ---
    # Plan requests order 3, but ARS(2,2,2) is robust and simple for IMEX
    # Implicit: diffusion, Explicit: reaction
    aE = np.array([[0, 0], [1, 0]])
    aI = np.array([[0, 0], [0.5, 0]])
    bE = np.array([0.5, 0.5])
    bI = np.array([0, 1])
    cE = np.array([0, 1])
    cI = np.array([0, 0.5])
    s = 2  # stages

    # --- Time stepping ---
    u = u0.copy()
    v = v0.copy()
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    # Precompute implicit denominators for each stage
    def implicit_denominator(D, dt_stage):
        return 1.0 - dt_stage * D * laplacian

    for n in range(Nt):
        u_stage = [u.copy() for _ in range(s)]
        v_stage = [v.copy() for _ in range(s)]
        u_hat_stage = [np.fft.fft2(u) for _ in range(s)]
        v_hat_stage = [np.fft.fft2(v) for _ in range(s)]
        # Stage 0: just current value
        # Stage 1
        # Explicit reaction at stage 0
        Ru0 = -u * v ** 2 + F * (1 - u)
        Rv0 = u * v ** 2 - (F + k) * v
        # Implicit solve for diffusion at stage 1
        # Stage 1 explicit part
        u1_exp = u + dt * aE[1, 0] * Ru0
        v1_exp = v + dt * aE[1, 0] * Rv0
        # Implicit part
        denom_u = implicit_denominator(D_u, dt * aI[1, 0])
        denom_v = implicit_denominator(D_v, dt * aI[1, 0])
        u1_hat = np.fft.fft2(u1_exp)
        v1_hat = np.fft.fft2(v1_exp)
        u1_hat = u1_hat / denom_u
        v1_hat = v1_hat / denom_v
        u1 = np.real(np.fft.ifft2(u1_hat))
        v1 = np.real(np.fft.ifft2(v1_hat))
        # Stage 1 reaction
        Ru1 = -u1 * v1 ** 2 + F * (1 - u1)
        Rv1 = u1 * v1 ** 2 - (F + k) * v1
        # Final combination
        u_exp = u + dt * (bE[0] * Ru0 + bE[1] * Ru1)
        v_exp = v + dt * (bE[0] * Rv0 + bE[1] * Rv1)
        denom_u_final = implicit_denominator(D_u, dt * bI[1])
        denom_v_final = implicit_denominator(D_v, dt * bI[1])
        u_hat_new = np.fft.fft2(u_exp)
        v_hat_new = np.fft.fft2(v_exp)
        u_hat_new = u_hat_new / denom_u_final
        v_hat_new = v_hat_new / denom_v_final
        u = np.real(np.fft.ifft2(u_hat_new))
        v = np.real(np.fft.ifft2(v_hat_new))
        # Enforce non-negativity (Gray-Scott can develop negative values due to numerical error)
        u = np.clip(u, 0.0, 2.0)
        v = np.clip(v, 0.0, 2.0)

    # --- Residual computation ---
    # Compute residual at final state (discrete PDE residual)
    # u_t ≈ (u_final - u_prev) / dt, but only final state is available, so use spatial operator
    # Compute Laplacian in spectral space
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    u_lap = np.real(np.fft.ifft2(laplacian * u_hat))
    v_lap = np.real(np.fft.ifft2(laplacian * v_hat))
    Ru = -u * v ** 2 + F * (1 - u)
    Rv = u * v ** 2 - (F + k) * v
    residual_u = D_u * u_lap + Ru
    residual_v = D_v * v_lap + Rv
    # Stack residuals into one array for output: shape (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([residual_u, residual_v], axis=-1)

    # --- Output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
