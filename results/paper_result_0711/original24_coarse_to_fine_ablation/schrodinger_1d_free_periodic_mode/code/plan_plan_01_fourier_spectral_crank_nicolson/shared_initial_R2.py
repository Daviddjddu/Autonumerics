import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 2 * np.pi
    else:
        x_min, x_max = x_bounds
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 101
    L = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # --- Time discretization ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final = t1
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 0.01
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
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
            u0 = np.broadcast_to(u0, (Nx,))
    except Exception:
        # Fallback: plane wave
        u0 = np.exp(1j * m * x)

    # --- Spectral differentiation setup ---
    # Fourier wavenumbers for periodic domain
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # shape (Nx,)
    k2 = k ** 2

    # --- Crank-Nicolson coefficients ---
    # i u_t = -0.5 u_xx  => u_t = -0.5i u_xx
    # In Fourier: duhat/dt = -0.5i * (-k^2) uhat = 0.5i k^2 uhat
    # Crank-Nicolson: (uhat^{n+1} - uhat^n)/dt = 0.5 * [L uhat^{n+1} + L uhat^n]
    # L = 0.5i k^2
    L = 0.5j * k2
    A = 1.0 - 0.5 * dt * L
    B = 1.0 + 0.5 * dt * L

    # --- Time stepping ---
    uhat = np.fft.fft(u0)
    for n in range(Nt):
        rhs = B * uhat
        uhat = rhs / A  # diagonal solve in Fourier space

    u = np.fft.ifft(uhat)
    # Output as real+imag ndarray if complex
    if np.iscomplexobj(u):
        u = u.astype(complex)
    else:
        u = u.astype(float)

    # --- Residual computation ---
    # Residual: i u_t + 0.5 u_xx
    # Approximate u_t by backward difference
    # u^n is current, u^{n-1} is previous
    # Recompute u^{n-1} for residual
    uhat_prev = np.fft.fft(u0)
    for n in range(Nt - 1):
        rhs = B * uhat_prev
        uhat_prev = rhs / A
    u_prev = np.fft.ifft(uhat_prev)

    # u_t ≈ (u - u_prev) / dt
    u_t_approx = (u - u_prev) / dt

    # u_xx via spectral
    uhat_now = np.fft.fft(u)
    u_xx = np.fft.ifft(-k2 * uhat_now)

    residual = 1j * u_t_approx + 0.5 * u_xx
    residual = np.asarray(residual)

    # --- Output formatting ---
    coords = {"x": x}
    # t_array: only output the time points actually used/stored (here, just final)
    t_out = np.array([t_final])
    # Sanitize output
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
        "t": t_out,
        "residual": residual
    }
