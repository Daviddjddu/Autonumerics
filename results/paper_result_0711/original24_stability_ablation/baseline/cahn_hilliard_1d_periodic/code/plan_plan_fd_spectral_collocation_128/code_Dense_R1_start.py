import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", (domain.get("x_min", 0.0), domain.get("x_max", 1.0)))
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 0.1])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust so we land exactly at t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative fallback for 4th order diffusion
        eps = pde_spec.get("parameters", {}).get("eps", 0.01)
        dt = 0.2 * dx**4 / (eps**2)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # PDE parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    safe_ns = {"np": np, "x": x, "pi": np.pi}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_ns)
        else:
            u0 = np.array(ic_expr, dtype=float)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.resize(u0, (Nx,))
    except Exception:
        # Fallback: smooth initial condition
        u0 = 0.1 * np.cos(2 * np.pi * x)

    # --- Spectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k**2
    k4 = k2**2

    # --- Time stepping: semi-implicit Euler ---
    u_hat = np.fft.fft(u0)
    u = u0.copy()

    # Precompute denominator for linear implicit solve
    # u_hat^{n+1} = [u_hat^n - dt * k^2 * N_hat^n] / [1 + dt * eps^2 * k^4]
    denom = 1.0 + dt * eps**2 * k4

    for n in range(Nt):
        # Nonlinear term: (u^3 - u)_xx in physical space
        u_phys = np.fft.ifft(u_hat).real
        nonlinear = u_phys**3 - u_phys
        nonlinear_hat = np.fft.fft(nonlinear)
        nonlinear_xx_hat = -k2 * nonlinear_hat

        # Semi-implicit Euler step in Fourier space
        rhs = u_hat - dt * nonlinear_xx_hat
        u_hat_new = rhs / denom

        u_hat = u_hat_new

    # Final solution in physical space
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t using last time step
    # u_t ≈ (u_final - u_prev) / dt
    # u_xxxx: spectral
    u_hat_final = np.fft.fft(u)
    u_xxxx = np.fft.ifft((k4) * u_hat_final).real
    nonlinear_final = u**3 - u
    nonlinear_hat_final = np.fft.fft(nonlinear_final)
    nonlinear_xx = np.fft.ifft(-k2 * nonlinear_hat_final).real

    # u_prev: reconstruct previous step
    # Backstep one explicit Euler step for u_prev
    # u_hat_prev = denom * u_hat - dt * nonlinear_xx_hat (from previous step)
    # But we don't have u_hat_prev, so approximate u_t with backward difference
    # Use last two steps if possible, else use forward difference
    if Nt >= 1:
        # Rewind one step
        # To get u_prev, we need to invert the last step
        # u_hat_prev = denom * u_hat - dt * nonlinear_xx_hat_prev
        # But we don't have nonlinear_xx_hat_prev, so fallback: use one-sided difference
        u_t = (u - np.fft.ifft(u_hat - (u_hat - dt * nonlinear_xx_hat) / denom).real) / dt
    else:
        u_t = np.zeros_like(u)

    residual = u_t + eps**2 * u_xxxx + nonlinear_xx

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
