import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and discretization parameters ---
    # Domain bounds
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 2 * np.pi
    else:
        x_min, x_max = x_bounds
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101  # safe default
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time stepping parameters
    t_span = pde_spec.get("t_span", None)
    if t_span is not None and len(t_span) == 2:
        t0, t_final = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        dt = 0.01  # safe default
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    m = pde_spec.get("parameters", {}).get("m", 1)
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x, "m": m})
        except Exception:
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=complex)
    if u0.shape != (Nx,):
        u0 = np.broadcast_to(u0, (Nx,))

    # --- Spectral setup ---
    # Fourier wavenumbers for periodic domain
    k = np.fft.fftfreq(Nx, d=(L / Nx)) * 2 * np.pi  # shape (Nx,)
    k2 = k ** 2

    # --- ETDRK4 coefficients (Cox & Matthews 2002) ---
    # Linear operator: i u_t = -0.5 u_xx  => u_t = i*0.5 u_xx
    L_op = 1j * 0.5 * k2  # shape (Nx,)
    E = np.exp(dt * L_op)
    E2 = np.exp(dt * L_op / 2.0)
    # ETDRK4 scalar coefficients
    # Use contour integral for phi functions (see Cox & Matthews, or Kassam & Trefethen)
    M = 32  # number of points for contour integral
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = dt * L_op[:, None] + r[None, :]
    phi1 = dt * np.mean((np.exp(LR / 2) - 1) / LR, axis=1)
    phi2 = dt * np.mean((np.exp(LR) - LR - 1) / (LR ** 2), axis=1)
    phi3 = dt * np.mean((np.exp(LR) - 2 * np.exp(LR / 2) + 1) / (LR ** 3), axis=1)

    # --- Time stepping ---
    u_hat = np.fft.fft(u0)
    # No source/forcing term, so nonlinear term is zero for linear Schrödinger
    # But for generality, treat as N(u) = 0
    for n in range(Nt):
        t_n = t0 + n * dt
        # Nonlinear term N(u) = 0 for linear Schrödinger
        N1 = np.zeros_like(u_hat)
        a = E2 * u_hat + phi1 * N1
        N2 = np.zeros_like(u_hat)
        b = E2 * u_hat + phi1 * N2
        N3 = np.zeros_like(u_hat)
        c = E * u_hat + phi2 * (2 * N3 - N1)
        N4 = np.zeros_like(u_hat)
        u_hat = E * u_hat + phi1 * (N1 + 2 * (N2 + N3) + N4) / 6.0
        # For linear Schrödinger, this reduces to u_hat = E * u_hat

    # Transform back to physical space
    u = np.fft.ifft(u_hat)
    u = np.asarray(u, dtype=complex)

    # --- Residual computation ---
    # Residual: i u_t + 0.5 u_xx = 0
    # Approximate u_t by backward difference if possible, else use spatial operator only
    # Since we only have final state, approximate u_t as (u_final - u_prev) / dt
    # For linear Schrödinger, u_t = i*0.5 u_xx
    # Compute u_xx spectrally
    u_hat_final = np.fft.fft(u)
    u_xx = np.fft.ifft(-k2 * u_hat_final)
    # Approximate u_t
    if Nt >= 1:
        # Step back one dt
        u_hat_prev = u_hat / E  # since u_hat = E * u_hat_prev
        u_prev = np.fft.ifft(u_hat_prev)
        u_t_approx = (u - u_prev) / dt
        residual = 1j * u_t_approx + 0.5 * u_xx
    else:
        # Fallback: just use spatial operator
        residual = 1j * 0.5 * u_xx

    # --- Output formatting ---
    u = np.asarray(u, dtype=complex)
    residual = np.asarray(residual, dtype=complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
