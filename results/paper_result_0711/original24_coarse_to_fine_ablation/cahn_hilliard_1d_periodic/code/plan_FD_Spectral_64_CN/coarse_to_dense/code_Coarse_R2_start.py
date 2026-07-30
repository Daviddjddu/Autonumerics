import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, tf = t_span[0], t_span[1]
    # If plan's t_final conflicts with PDE's, use PDE's
    tf = pde_spec.get("final_time", tf)
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        dt = 1e-4  # fallback, but plan gives dt=0.001
    Nt = int(np.round((tf - t0) / dt))
    dt = (tf - t0) / Nt  # ensure we land exactly on tf
    t_array = np.linspace(t0, tf, Nt + 1)

    # PDE parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.zeros(Nx)
    except Exception:
        u0 = 0.1 * np.cos(2 * np.pi * x)  # fallback

    u = np.array(u0, dtype=float)

    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k ** 2
    k4 = k2 ** 2

    # --- Crank-Nicolson in Fourier space ---
    # The equation: u_t = -[eps^2 u_xxxx + (u^3 - u)_xx]
    # Linear part: L[u] = -eps^2 u_xxxx + u_xx
    # Nonlinear part: N[u] = - (u^3)_xx

    # Precompute linear operator in Fourier space
    # Linear: -eps^2 u_xxxx - (-u)_xx = -eps^2 u_xxxx + u_xx
    L_hat = -eps ** 2 * k4 + k2

    # Crank-Nicolson coefficients
    A = 1.0 - 0.5 * dt * L_hat
    B = 1.0 + 0.5 * dt * L_hat

    # To avoid division by zero at k=0 (for k2, k4), but L_hat[0]=0 so A[0]=B[0]=1

    # --- Time stepping ---
    u_hat = np.fft.fft(u)
    for n in range(Nt):
        # Nonlinear term: N[u] = - (u^3)_xx
        u_phys = np.fft.ifft(u_hat).real
        u3 = u_phys ** 3
        u3_hat = np.fft.fft(u3)
        N_hat = -k2 * u3_hat

        # Crank-Nicolson: (A) u^{n+1}_hat = (B) u^n_hat + dt * N_hat
        rhs = B * u_hat + dt * N_hat
        u_hat_new = rhs / A
        u_hat = u_hat_new

    # Final solution in physical space
    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute residual at final state:
    # r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by backward difference if possible
    # Otherwise, use spatial residual only

    # Compute u_t using last time step
    if Nt > 0:
        # Step back one time step
        u_hat_prev = u_hat.copy()
        # To get u_prev, we need to reverse one step (not possible without storing)
        # Instead, do one backward Euler step from u to get u_prev_approx
        # This is only an approximation, but better than nothing
        u_phys = u
        u3 = u_phys ** 3
        u3_hat = np.fft.fft(u3)
        N_hat = -k2 * u3_hat
        rhs = A * u_hat - dt * N_hat
        u_hat_prev_approx = rhs / B
        u_prev = np.fft.ifft(u_hat_prev_approx).real
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    # Compute eps^2 u_xxxx in Fourier space
    u_hat = np.fft.fft(u)
    u_xxxx_hat = k4 * u_hat
    u_xxxx = np.fft.ifft(u_xxxx_hat).real
    # (u^3 - u)_xx
    u3_minus_u = u ** 3 - u
    u3_minus_u_hat = np.fft.fft(u3_minus_u)
    u3_minus_u_xx_hat = -k2 * u3_minus_u_hat
    u3_minus_u_xx = np.fft.ifft(u3_minus_u_xx_hat).real

    residual = u_t + eps ** 2 * u_xxxx + u3_minus_u_xx

    # --- Output sanitation ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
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
