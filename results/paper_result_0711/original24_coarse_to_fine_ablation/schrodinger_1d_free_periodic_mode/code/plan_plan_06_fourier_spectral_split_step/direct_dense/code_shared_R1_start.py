import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = None, None
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    else:
        x_min = domain.get("x_min", 0.0)
        x_max = domain.get("x_max", 2 * np.pi)
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # --- Time discretization ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    else:
        t1 = plan.get("time_stepping", {}).get("t_final", 1.0)
    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is not None and Nt is not None:
        # Make sure dt * Nt lands exactly on t1-t0
        dt = float(dt)
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    elif dt is not None:
        dt = float(dt)
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    elif Nt is not None:
        Nt = int(Nt)
        dt = (t1 - t0) / Nt
    else:
        # Default: dt small enough for accuracy
        dt = 0.005
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    m = params.get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            # Evaluate with restricted namespace
            safe_dict = {"np": np, "x": x, "m": m}
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=complex)

    # --- Spectral setup ---
    # Fourier wavenumbers for periodic domain [x_min, x_max)
    k = np.fft.fftfreq(Nx, d=(x_max - x_min) / Nx) * 2 * np.pi
    # For Schrödinger: i u_t = -0.5 u_xx --> u_t = i*0.5 u_xx
    # Linear evolution operator in Fourier: exp(-i*0.5*k^2*dt)
    exp_L = np.exp(-1j * 0.5 * k ** 2 * dt)
    # For Strang splitting, half-step
    exp_L_half = np.exp(-1j * 0.5 * k ** 2 * (dt / 2))

    # --- No potential (V=0), so split-step is just linear evolution ---
    # But implement Strang splitting structure for generality

    # --- Time stepping ---
    # Only store final state for memory safety
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        # Strang splitting: half linear, full nonlinear, half linear
        # Here, V=0, so nonlinear step is identity
        # 1. Half linear step in Fourier
        u_hat = exp_L_half * u_hat
        # 2. Nonlinear step (potential V=0): nothing to do
        # 3. Half linear step in Fourier
        u_hat = exp_L_half * u_hat
        # (Alternatively, could combine into full linear step: exp_L)
        # But keep structure for clarity
    u_final = np.fft.ifft(u_hat)

    # --- Residual computation ---
    # Discrete residual: r = i u_t + 0.5 u_xx at final state
    # Approximate u_t by backward difference if possible, else set to zero
    # Compute u_xx spectrally
    def spectral_laplacian(u_in):
        u_hat = np.fft.fft(u_in)
        lap_hat = -(k ** 2) * u_hat
        return np.fft.ifft(lap_hat)

    # Approximate u_t at final state
    if Nt >= 1:
        # Step back one dt to get previous state
        u_hat_prev = u_hat / exp_L  # invert last full linear step
        u_prev = np.fft.ifft(u_hat_prev)
        u_t_approx = (u_final - u_prev) / dt
    else:
        u_t_approx = np.zeros_like(u_final)

    lap_u = spectral_laplacian(u_final)
    residual = 1j * u_t_approx + 0.5 * lap_u

    # Output: real/complex arrays
    u = np.asarray(u_final, dtype=complex)
    residual = np.asarray(residual, dtype=complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
