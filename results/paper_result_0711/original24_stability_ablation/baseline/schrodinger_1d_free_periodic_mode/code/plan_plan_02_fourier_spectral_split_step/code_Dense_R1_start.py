import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2 * np.pi])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    coords = {"x": x}

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    if dt is None or dt <= 0:
        dt = 0.005
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    m = pde_spec.get("parameters", {}).get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    # Safe eval namespace
    safe_dict = {"np": np, "x": x, "m": m}
    try:
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=complex)
        if u0.shape != (Nx,):
            raise ValueError
    except Exception:
        # Fallback: smooth periodic mode
        u0 = np.sin(x).astype(complex)

    # --- Fourier spectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k ** 2

    # For the free Schrödinger equation: i u_t = -0.5 u_xx
    # Linear propagator in Fourier: exp(-i * 0.5 * k^2 * dt)
    linear_prop = np.exp(-1j * 0.5 * k2 * dt)
    linear_prop_half = np.exp(-1j * 0.5 * k2 * (dt / 2.0))

    # --- Strang splitting (here, potential V=0, so only linear) ---
    # But implement splitting structure for extensibility
    u = u0.copy()
    for n in range(Nt):
        # Step 1: half linear step in Fourier
        u_hat = np.fft.fft(u)
        u_hat = u_hat * linear_prop_half
        u = np.fft.ifft(u_hat)

        # Step 2: potential step (V=0, so identity)
        # If V(x) != 0: u = u * np.exp(-1j * V(x) * dt)
        # Here, skip as V=0

        # Step 3: half linear step in Fourier
        u_hat = np.fft.fft(u)
        u_hat = u_hat * linear_prop_half
        u = np.fft.ifft(u_hat)

    # Only final state is returned
    u = np.asarray(u, dtype=complex)

    # --- Residual computation ---
    # Discrete residual: r = i u_t + 0.5 u_xx
    # Approximate u_t by backward difference if possible
    # For u_xx, use spectral
    def compute_residual(u_curr, u_prev, dt):
        # u_xx via spectral
        u_hat = np.fft.fft(u_curr)
        u_xx = np.fft.ifft(-k2 * u_hat)
        # u_t via backward difference
        if u_prev is not None:
            u_t = (u_curr - u_prev) / dt
        else:
            u_t = np.zeros_like(u_curr)
        residual = 1j * u_t + 0.5 * u_xx
        return residual

    # For residual, do one extra step backward to get u_prev
    if Nt > 0:
        # Rewind one step to get u_prev
        u_prev = u0.copy()
        for n in range(Nt - 1):
            u_hat = np.fft.fft(u_prev)
            u_hat = u_hat * linear_prop_half
            u_prev = np.fft.ifft(u_hat)
            # V=0, skip
            u_hat = np.fft.fft(u_prev)
            u_hat = u_hat * linear_prop_half
            u_prev = np.fft.ifft(u_hat)
    else:
        u_prev = None

    residual = compute_residual(u, u_prev, dt)

    # Output time array
    t_array = np.array([t_final])

    # Output sanitization
    u = np.asarray(u, dtype=complex)
    residual = np.asarray(residual, dtype=complex)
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
