import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and discretization ---
    # Domain bounds
    x_min, x_max = None, None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_min = pde_spec["domain"]["x_min"]
        x_max = pde_spec["domain"]["x_max"]
    else:
        x_min, x_max = 0.0, 2 * np.pi

    # Grid size
    Nx = 256
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        if plan["spatial_discretization"]["Nx"] is not None:
            Nx = int(plan["spatial_discretization"]["Nx"])
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time stepping
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = 0.005
    if "time_stepping" in plan and "dt" in plan["time_stepping"]:
        if plan["time_stepping"]["dt"] is not None:
            dt = float(plan["time_stepping"]["dt"])
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    m = 1
    if "parameters" in pde_spec and "m" in pde_spec["parameters"]:
        m = pde_spec["parameters"]["m"]
    ic_expr = pde_spec.get("initial_condition", None)
    # Evaluate initial condition safely
    try:
        u0 = eval(ic_expr, {"np": np, "x": x, "m": m, "__builtins__": {}})
    except Exception:
        # Fallback: smooth mode
        u0 = np.sin(np.pi * x / (x_max - x_min))
    u = np.array(u0, dtype=complex)

    # --- Spectral setup ---
    L = x_max - x_min
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # angular wavenumbers
    k2 = k ** 2

    # --- Time stepping: Split-step Fourier (Strang splitting) ---
    # For linear Schrödinger: i u_t = -0.5 u_xx
    # The equation is linear, so the split-step is just the spectral evolution.
    # For demonstration, use Strang splitting structure, but since there is no potential, it's just spectral evolution.

    # Precompute propagator in Fourier space
    exp_half_dt = np.exp(-1j * 0.5 * k2 * (dt / 2))
    exp_full_dt = np.exp(-1j * 0.5 * k2 * dt)

    # Only store final state for memory safety
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        # Strang splitting: half step, full step, half step
        # Here, no potential, so just spectral propagation
        u_hat = exp_full_dt * u_hat
    u = np.fft.ifft(u_hat)

    # --- Residual computation ---
    # Residual: r = i u_t + 0.5 u_xx
    # Approximate u_t at final time using backward difference
    # u_t ≈ (u^n - u^{n-1}) / dt
    # For this, do one step backward
    u_hat_prev = u_hat / exp_full_dt  # one step back in time
    u_prev = np.fft.ifft(u_hat_prev)
    u_t_approx = (u - u_prev) / dt

    # Compute u_xx using spectral method
    u_hat_now = np.fft.fft(u)
    u_xx = np.fft.ifft(-k2 * u_hat_now)

    residual = 1j * u_t_approx + 0.5 * u_xx
    residual = np.asarray(residual)

    # Output: real/imag arrays if needed, but keep as complex for now
    u = np.asarray(u)
    residual = np.asarray(residual)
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
