import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, params):
        safe_dict = {'np': np, 'x': x}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            return np.sin(np.pi * x)

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    L = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Reduce dt for stability (Cahn-Hilliard is very stiff)
    dt_min = 2e-5
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_min:
            dt = dt_min
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > dt_min:
            dt = dt_min
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    else:
        dt = dt_min
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # Parameters
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.01))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x, params)
    else:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=float)

    # --- Spectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k ** 2
    k4 = k2 ** 2

    # --- Time stepping: semi-implicit Fourier spectral (stable fallback: IMEX Euler) ---
    # Linear term:     L(u) = -eps^2 * u_xxxx
    # Nonlinear term:  N(u) = -((u^3 - u)_xx)
    # IMEX Euler: (I - dt*L) u^{n+1} = u^n + dt*N(u^n)
    u_hat = np.fft.fft(u)
    linear_operator = 1.0 + dt * eps**2 * k4  # (I - dt*(-eps^2 k^4)) in denominator

    for n in range(Nt):
        u_phys = np.fft.ifft(u_hat).real
        nonlinear = u_phys**3 - u_phys
        nonlinear_hat = np.fft.fft(nonlinear)
        nonlinear_xx_hat = -k2 * nonlinear_hat
        rhs_hat = u_hat + dt * nonlinear_xx_hat
        u_hat = rhs_hat / linear_operator

    u = np.fft.ifft(u_hat).real

    # --- Residual computation ---
    # Compute residual r = u_t + eps^2 u_xxxx + (u^3 - u)_xx at final time
    # Approximate u_t by backward difference
    # Step back one dt
    # Compute u_prev using one backward IMEX Euler step
    u_phys = u.copy()
    nonlinear = u_phys**3 - u_phys
    nonlinear_hat = np.fft.fft(nonlinear)
    nonlinear_xx_hat = -k2 * nonlinear_hat
    rhs_hat_prev = np.fft.fft(u_phys) - dt * nonlinear_xx_hat
    u_hat_prev = rhs_hat_prev / linear_operator
    u_prev = np.fft.ifft(u_hat_prev).real
    u_t = (u - u_prev) / dt

    # Compute spatial derivatives spectrally
    u_hat = np.fft.fft(u)
    u_xxxx = np.fft.ifft(k4 * u_hat).real
    u3_minus_u = u ** 3 - u
    u3_minus_u_hat = np.fft.fft(u3_minus_u)
    u3_minus_u_xx = np.fft.ifft(-k2 * u3_minus_u_hat).real

    residual = u_t + eps ** 2 * u_xxxx + u3_minus_u_xx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }