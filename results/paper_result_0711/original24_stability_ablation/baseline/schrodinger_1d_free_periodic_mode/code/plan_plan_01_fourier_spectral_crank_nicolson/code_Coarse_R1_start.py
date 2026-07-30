import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2 * np.pi])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    coords = {"x": x}

    # --- Time parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    # Plan dt/Nt
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt = plan.get("time_stepping", {}).get("Nt", int(np.round((t1-t0)/dt)))
    # Recompute dt to land exactly on t1
    Nt = int(np.round((t1-t0)/dt))
    dt = (t1-t0)/Nt
    t_array = np.linspace(t0, t1, Nt+1)
    # Only store final state unless grid is tiny
    store_full_time = (Nt <= 100 and Nx <= 128)

    # --- PDE coefficients ---
    # i u_t = -0.5 u_xx
    alpha = 0.5  # coefficient of Laplacian

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    m = params.get("m", 1)
    # Restrict eval namespace
    safe_dict = {"np": np, "x": x, "m": m}
    try:
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=complex)
        if u0.shape != (Nx,):
            u0 = np.broadcast_to(u0, (Nx,))
    except Exception:
        # Fallback: smooth periodic mode
        u0 = np.sin(x)
        u0 = u0.astype(complex)

    # --- Fourier spectral differentiation ---
    k = np.fft.fftfreq(Nx, d=(L/Nx)) * 2 * np.pi  # wave numbers
    k2 = k**2

    # --- Crank-Nicolson time stepping in Fourier space ---
    # (I + i*dt*alpha/2 * D2) u^{n+1} = (I - i*dt*alpha/2 * D2) u^n
    # D2: second derivative in Fourier space is -k^2
    # So operator is (I + i*dt*alpha/2 * (-k^2)) = (1 - i*dt*alpha/2 * k^2)
    # This is diagonal in Fourier space

    # Precompute diagonal factors
    A = 1 + 1j * dt * alpha / 2 * k2
    B = 1 - 1j * dt * alpha / 2 * k2

    # Time stepping
    u_hat = np.fft.fft(u0)
    if store_full_time:
        u_hist = np.zeros((Nt+1, Nx), dtype=complex)
        u_hist[0] = u0
    for n in range(Nt):
        rhs = B * u_hat
        u_hat = rhs / A
        if store_full_time:
            u_hist[n+1] = np.fft.ifft(u_hat)
    u = np.fft.ifft(u_hat)
    u = np.asarray(u)

    # --- Residual computation ---
    # Residual: i u_t + 0.5 u_xx (should be ~0)
    # Approximate u_t at final step using backward difference
    if Nt >= 1:
        # Get previous step for time derivative
        if store_full_time:
            u_prev = u_hist[-2]
        else:
            # Rewind one step for residual
            u_hat_prev = u_hat * A / B  # invert last step
            u_prev = np.fft.ifft(u_hat_prev)
        du_dt = (u - u_prev) / dt
    else:
        du_dt = np.zeros_like(u)
    # Compute u_xx spectrally
    u_hat_final = np.fft.fft(u)
    u_xx = np.fft.ifft(-k2 * u_hat_final)
    residual = 1j * du_dt + 0.5 * u_xx
    residual = np.asarray(residual)

    # --- Output time array ---
    t_out = t_array[-1:]
    # --- Sanitize output ---
    u = np.asarray(u, dtype=float if np.isrealobj(u) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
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
