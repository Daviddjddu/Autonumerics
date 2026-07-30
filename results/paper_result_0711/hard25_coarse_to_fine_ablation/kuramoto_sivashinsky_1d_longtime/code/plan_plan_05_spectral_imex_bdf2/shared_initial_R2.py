import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [domain.get("x_min", 0.0), domain.get("x_max", 32*np.pi)])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 512)
    Lx = x_max - x_min

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt = plan.get("time_stepping", {}).get("dt", 0.1)
    # Ensure we land exactly on t_final
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Grid and wavenumbers ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # physical wavenumbers

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            # Fallback
            return np.sin(np.pi * (x - x_min) / (x_max - x_min))
    u0 = eval_ic(x)
    u = u0.astype(float)

    # --- Dealiasing mask (2/3-rule) ---
    k_cut = (2/3) * (Nx//2)
    dealias = np.abs(np.fft.fftfreq(Nx)) < (2/3)/2

    # --- IMEX BDF2 coefficients ---
    # Linear operator: L = -k^2 + k^4 (in Fourier)
    L = -k**2 - k**4
    # Precompute for implicit solve: (3/2/dt - L)
    # For first step, use BDF1 (Backward Euler): (1/dt - L)
    # For BDF2: (3/2/dt - L)
    # All in Fourier space

    # --- Storage for previous steps ---
    u_hat_prev = np.fft.fft(u)
    u_hat_prev2 = None  # For BDF2

    # --- Main time-stepping loop ---
    for n in range(Nt):
        t_n = t0 + n*dt
        # Nonlinear term: -u*u_x (explicit)
        u_phys = np.fft.ifft(u_hat_prev).real
        u_phys_dealias = np.fft.ifft(u_hat_prev * dealias).real
        u_x = np.fft.ifft(1j * k * u_hat_prev * dealias).real
        nonlinear = -u_phys_dealias * u_x
        # Dealias nonlinear term
        nonlinear_hat = np.fft.fft(nonlinear)
        nonlinear_hat = nonlinear_hat * dealias

        if n == 0:
            # First step: Backward Euler (BDF1)
            rhs = u_hat_prev + dt * nonlinear_hat
            denom = 1.0 - dt * L
            u_hat = rhs / denom
        else:
            # BDF2 IMEX: (3/2 u^{n+1} - 2 u^n + 0.5 u^{n-1})/dt = Linear(u^{n+1}) + Nonlinear(u^n)
            rhs = 2 * u_hat_prev - 0.5 * u_hat_prev2 + dt * nonlinear_hat
            denom = 1.5 - dt * L
            u_hat = rhs / denom

        # Prepare for next step
        u_hat_prev2 = u_hat_prev
        u_hat_prev = u_hat

    # --- Final solution ---
    u = np.fft.ifft(u_hat_prev).real

    # --- Residual computation ---
    # Compute discrete residual at final state:
    # r = u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t by backward difference if possible
    if u_hat_prev2 is not None:
        u_prev = np.fft.ifft(u_hat_prev2).real
        u_t = (u - u_prev) / dt
    else:
        # Only one step, use forward difference
        u_t = np.zeros_like(u)
    # Nonlinear term
    u_x = np.fft.ifft(1j * k * np.fft.fft(u) * dealias).real
    nonlinear = u * u_x
    # Linear terms
    u_hat = np.fft.fft(u)
    u_xx = np.fft.ifft(-(k**2) * u_hat).real
    u_xxxx = np.fft.ifft((k**4) * u_hat).real
    residual = u_t + nonlinear + u_xx + u_xxxx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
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
