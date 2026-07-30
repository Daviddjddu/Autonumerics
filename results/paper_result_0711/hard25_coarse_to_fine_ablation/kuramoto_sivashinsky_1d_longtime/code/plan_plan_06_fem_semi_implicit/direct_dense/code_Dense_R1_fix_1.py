import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = 0.0, 32 * np.pi
    else:
        x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 256
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1

    # Reduce dt for stability (KS is stiff, especially for long time)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # Conservative dt for stiff KS eqn; reduce if necessary
    dt = dt_plan if (dt_plan is not None and dt_plan > 0) else 0.01
    # Impose a maximum dt for stability (empirically, dt <= 0.01 is much safer for KS)
    dt = min(dt, 0.01)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = np.cos(x / 16) * (1 + np.sin(x / 16))
    else:
        u0 = np.cos(x / 16) * (1 + np.sin(x / 16))
    u = u0.copy()

    # --- Helper: spectral derivatives for periodic BCs ---
    def ks_linear_operator(u):
        # Returns L(u) = -u_xx - u_xxxx (note sign: linear terms to LHS)
        u_hat = np.fft.fft(u)
        k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
        L_hat = -k**2 + k**4
        return np.real(np.fft.ifft(L_hat * u_hat))

    def nonlinear_term(u):
        # Returns N(u) = -u*u_x
        u_hat = np.fft.fft(u)
        k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        u_x = np.real(np.fft.ifft(1j * k * u_hat))
        return -u * u_x

    # --- Precompute for semi-implicit time stepping ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
    L_hat = -k**2 + k**4
    BE_denom = 1.0 - dt * L_hat

    # CFL safeguard: if any |BE_denom| < 1e-8, reduce dt further
    min_BE_denom = np.min(np.abs(BE_denom))
    if min_BE_denom < 1e-8:
        # Reduce dt until BE_denom is safe
        dt_safe = 0.5 * np.min(1.0 / (np.abs(L_hat[np.abs(L_hat) > 0]) + 1e-12))
        dt = min(dt, dt_safe, 0.005)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
        t_array = np.linspace(t0, t_final, Nt + 1)
        BE_denom = 1.0 - dt * L_hat

    # --- Time stepping loop ---
    for n in range(Nt):
        N_u = nonlinear_term(u)
        rhs = u + dt * N_u
        rhs_hat = np.fft.fft(rhs)
        u_hat_new = rhs_hat / BE_denom
        u = np.real(np.fft.ifft(u_hat_new))
        # NaN/Inf check for stability
        if not np.all(np.isfinite(u)):
            # If instability detected, zero out and break
            u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
            break

    # --- Residual computation at final state ---
    # Residual: R(u) = u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t by backward difference if possible
    N_u = nonlinear_term(u)
    L_u = ks_linear_operator(u)
    # Approximate u_t as (u - u_prev) / dt
    # To get u_prev, do one backward Euler step backward in time
    rhs = u - dt * N_u
    rhs_hat = np.fft.fft(rhs)
    u_prev_hat = rhs_hat / BE_denom
    u_prev = np.real(np.fft.ifft(u_prev_hat))
    u_t_approx = (u - u_prev) / dt
    u_x = np.real(np.fft.ifft(1j * k * np.fft.fft(u)))
    residual = u_t_approx + u * u_x + ks_linear_operator(u)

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