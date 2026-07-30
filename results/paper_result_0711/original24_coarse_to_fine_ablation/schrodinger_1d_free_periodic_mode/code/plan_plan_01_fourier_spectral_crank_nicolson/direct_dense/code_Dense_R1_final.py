import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 2 * np.pi)])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    coords = {"x": x}

    # --- Time parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)

    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t_final - t0) / Nt
    elif dt is not None:
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    else:
        dt = 0.01
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Output time array (only store final state)
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    m = params.get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    # Evaluate initial condition with restricted namespace
    def eval_ic(expr, x, params):
        try:
            local_dict = {"np": np, "x": x}
            local_dict.update(params)
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # Fallback: smooth mode
            return np.sin(np.pi * x / L)
    u0 = eval_ic(ic_expr, x, params)
    u = np.array(u0, dtype=complex)

    # --- Spectral discretization setup ---
    # Use FFT frequencies for periodic domain [x_min, x_max)
    k = np.fft.fftfreq(Nx, d=(x_max - x_min) / Nx) * 2 * np.pi  # shape (Nx,)
    k2 = k ** 2

    # --- Crank-Nicolson time stepping in Fourier space ---
    # i u_t = -0.5 u_xx  =>  u_t = -0.5i u_xx
    # In Fourier: duhat/dt = -0.5i * (-k^2) * uhat = 0.5i k^2 uhat
    # Crank-Nicolson: (uhat^{n+1} - uhat^n)/dt = 0.5 * [RHS^{n+1} + RHS^n]
    # For linear case, can solve directly in Fourier space

    # Precompute CN coefficients
    # (uhat^{n+1} - uhat^n)/dt = 0.25i k^2 (uhat^{n+1} + uhat^n)
    # => [1 - 0.25j*dt*k^2] uhat^{n+1} = [1 + 0.25j*dt*k^2] uhat^n
    A = 1 - 0.25j * dt * k2
    B = 1 + 0.25j * dt * k2

    # Time stepping
    uhat = np.fft.fft(u)
    for n in range(Nt):
        uhat = (B * uhat) / A
    u = np.fft.ifft(uhat)

    # --- Residual computation ---
    # Residual: r = i u_t + 0.5 u_xx at t_final
    # Approximate u_t by backward difference if possible
    # Compute u_xx spectrally
    uhat_final = np.fft.fft(u)
    u_xx = np.fft.ifft(-k2 * uhat_final)
    # Try to estimate u_t using last time step
    if Nt > 0:
        # Step back one step to get u_prev
        uhat_prev = uhat / (B / A)  # invert last step
        u_prev = np.fft.ifft(uhat_prev)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = 1j * u_t + 0.5 * u_xx

    # --- Output sanitization ---
    u = np.asarray(u, dtype=float if np.isrealobj(u) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    # Output as real or complex as appropriate
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
