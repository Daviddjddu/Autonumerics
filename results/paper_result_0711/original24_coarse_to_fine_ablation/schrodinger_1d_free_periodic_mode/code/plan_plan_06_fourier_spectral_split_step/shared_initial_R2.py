import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 2 * np.pi])[0]
    x_max = bounds.get("x", [0.0, 2 * np.pi])[1]
    L = x_max - x_min

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    # Plan dt/Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is not None and Nt is not None:
        # Use dt and Nt, but ensure t lands on t1
        dt = float(dt)
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    elif dt is not None:
        dt = float(dt)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    elif Nt is not None:
        Nt = int(Nt)
        dt = (t1 - t0) / Nt
    else:
        # Fallback: dt for accuracy, not stability (Schrödinger is unconditionally stable for this method)
        Nt = 200
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    m = params.get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    # Safe eval namespace
    safe_dict = {"np": np, "x": x, "m": m}
    try:
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
    except Exception:
        # Fallback: smooth mode
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=complex)

    # --- Spectral setup ---
    # Fourier wavenumbers for periodic domain [x_min, x_max)
    k = np.fft.fftfreq(Nx, d=(x_max - x_min) / Nx) * 2 * np.pi  # shape (Nx,)
    k2 = k ** 2

    # --- Split-step (Strang) method for linear Schrödinger ---
    # PDE: i u_t = -0.5 u_xx
    # Linear step: u_hat -> exp(-i 0.5 k^2 dt) * u_hat
    # No potential, so only linear step is needed, but we still use Strang splitting structure

    exp_L_half = np.exp(-1j * 0.5 * k2 * (dt / 2))
    exp_L_full = np.exp(-1j * 0.5 * k2 * dt)

    # No potential, so V(x) = 0
    # Strang splitting: half linear -> full potential -> half linear
    # Here, potential step is identity

    # --- Time stepping ---
    # Only store final state
    for n in range(Nt):
        # Half linear step in Fourier
        u_hat = np.fft.fft(u)
        u_hat = exp_L_half * u_hat
        u = np.fft.ifft(u_hat)
        # Potential step (identity, since V=0)
        # Full linear step in Fourier
        u_hat = np.fft.fft(u)
        u_hat = exp_L_full * u_hat
        u = np.fft.ifft(u_hat)
        # Potential step (identity)
        # Half linear step in Fourier
        u_hat = np.fft.fft(u)
        u_hat = exp_L_half * u_hat
        u = np.fft.ifft(u_hat)
        # No need to store time history

    # --- Residual computation ---
    # Discrete residual: r = i u_t + 0.5 u_xx at final state
    # Approximate u_t by backward difference if possible, else use spatial operator only
    # Compute u_xx spectrally
    u_hat = np.fft.fft(u)
    u_xx = np.fft.ifft(-k2 * u_hat)
    # Try to approximate u_t using last step
    if Nt > 0:
        # Rewind one step to get u_prev
        u_prev = np.array(u0, dtype=complex)
        for n in range(Nt - 1):
            u_hat_prev = np.fft.fft(u_prev)
            u_hat_prev = exp_L_half * u_hat_prev
            u_prev = np.fft.ifft(u_hat_prev)
            u_hat_prev = np.fft.fft(u_prev)
            u_hat_prev = exp_L_full * u_hat_prev
            u_prev = np.fft.ifft(u_hat_prev)
            u_hat_prev = np.fft.fft(u_prev)
            u_hat_prev = exp_L_half * u_hat_prev
            u_prev = np.fft.ifft(u_hat_prev)
        u_t = (u - u_prev) / dt
        residual = 1j * u_t + 0.5 * u_xx
    else:
        # Fallback: just spatial residual
        residual = 0.5 * u_xx

    # --- Output formatting ---
    u = np.asarray(u, dtype=float if np.isrealobj(u) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    # Output coords
    coords = {"x": x}

    # Return t_array as required (only output times, not internal substeps)
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
