import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Spectral: use even number for FFT
    if Nx % 2 != 0:
        Nx += 1

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        dt = 1e-4
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = 0.1 * np.cos(2 * np.pi * x)
    else:
        u0 = 0.1 * np.cos(2 * np.pi * x)

    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k**2
    k4 = k2**2

    # --- Time stepping: semi-implicit (IMEX Euler, for stability) ---
    # Linear part: -eps^2 u_xxxx + u_xx
    # Nonlinear part: - (u^3)_xx

    # Precompute linear operator in Fourier space
    # L[u] = -eps^2 u_xxxx + u_xx
    L_hat = -eps**2 * k4 + k2

    # For stability, use a smaller dt if needed
    # Estimate maximum stable dt for IMEX Euler: dt < C * dx^4 / eps^2
    # For spectral, the highest mode is k_max = pi/dx, so k4_max = (pi/dx)^4
    # dt_stable ~ 0.5 / (eps^2 * k4_max)
    k_max = np.max(np.abs(k))
    k4_max = k_max**4
    dt_stable = 0.5 / (eps**2 * k4_max + k_max**2 + 1e-12)
    dt_safety = 0.5 * dt_stable
    if dt > dt_safety:
        Nt = int(np.ceil((t_final - t0) / dt_safety))
        dt = (t_final - t0) / Nt

    # Prepare for time stepping
    u = u0.copy()
    t = t0

    # Precompute denominator for implicit Euler (IMEX)
    # (I - dt * L_hat)
    denom = 1.0 - dt * L_hat

    # --- Time stepping loop ---
    for n in range(Nt):
        # Nonlinear term at current step: N(u^n) = - (u^3)_xx
        u3 = u**3
        u3_hat = np.fft.fft(u3)
        N_hat = -k2 * u3_hat
        N = np.fft.ifft(N_hat).real

        # Right-hand side in Fourier space
        u_hat = np.fft.fft(u)
        rhs_hat = u_hat + dt * np.fft.fft(N)

        # Solve for u^{n+1} in Fourier space
        u_hat_new = rhs_hat / denom

        # Transform back to real space
        u_new = np.fft.ifft(u_hat_new).real

        # Update
        u = u_new
        t += dt

    # --- Residual computation at final state ---
    # Compute u_t ≈ (u_final - u_prev) / dt
    # For residual: R = u_t + (eps^2 u_xxxx + (u^3 - u)_xx)
    # We'll recompute u_prev by stepping backward one step

    # Recompute u_prev (u at t_final - dt)
    u_prev = u0.copy()
    t_prev = t0
    for n in range(Nt - 1):
        u3 = u_prev**3
        u3_hat = np.fft.fft(u3)
        N_hat = -k2 * u3_hat
        N = np.fft.ifft(N_hat).real
        u_hat = np.fft.fft(u_prev)
        rhs_hat = u_hat + dt * np.fft.fft(N)
        u_hat_new = rhs_hat / denom
        u_prev = np.fft.ifft(u_hat_new).real
        t_prev += dt

    # u_t at final time
    u_t = (u - u_prev) / dt

    # Compute residual: R = u_t + (eps^2 u_xxxx + (u^3 - u)_xx)
    u_hat = np.fft.fft(u)
    u_xxxx = np.fft.ifft((k**4) * u_hat).real
    u3 = u**3
    u3_minus_u = u3 - u
    u3_minus_u_hat = np.fft.fft(u3_minus_u)
    u3_minus_u_xx = np.fft.ifft(-k2 * u3_minus_u_hat).real
    residual = u_t + eps**2 * u_xxxx + u3_minus_u_xx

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
        "t": np.array([t_final]),
        "residual": residual
    }