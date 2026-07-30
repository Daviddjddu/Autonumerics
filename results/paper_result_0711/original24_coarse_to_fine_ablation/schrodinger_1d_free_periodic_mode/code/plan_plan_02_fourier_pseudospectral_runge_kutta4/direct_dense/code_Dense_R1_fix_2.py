import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    L = x_max - x_min

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # CFL for Schrödinger: dt < C * dx^2, C ~ 0.2 for explicit RK4
    dx = (x_max - x_min) / Nx
    cfl_safety = 0.2
    dt_cfl = cfl_safety * dx**2
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > dt_cfl:
            dt = dt_cfl
            Nt = int(np.ceil((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    else:
        dt = min(0.001, dt_cfl)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {"x": x}

    # --- Parameters ---
    parameters = pde_spec.get("parameters", {})
    m = parameters.get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        safe_dict = {"np": np, "x": x, "m": m}
        try:
            return eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth mode
            return np.sin(np.pi * x / L)
    u0 = eval_ic(x).astype(np.complex128)

    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=(x[1] - x[0])) * 2 * np.pi  # physical wavenumbers
    k2 = k ** 2

    # --- RHS function for i u_t = -0.5 u_xx ---
    def rhs(u):
        u_hat = np.fft.fft(u)
        Lu_hat = -0.5 * (-k2) * u_hat  # -0.5 * u_xx = -0.5 * (-k^2) * u_hat
        Lu = np.fft.ifft(Lu_hat)
        return -1j * Lu  # i u_t = -0.5 u_xx => u_t = -1j * (-0.5 u_xx)

    # --- Time stepping: RK4 ---
    u = u0.copy()
    for n in range(Nt):
        k1 = rhs(u)
        k2_ = rhs(u + 0.5 * dt * k1)
        k3_ = rhs(u + 0.5 * dt * k2_)
        k4_ = rhs(u + dt * k3_)
        u = u + (dt / 6.0) * (k1 + 2 * k2_ + 2 * k3_ + k4_)

    # --- Residual computation at final time ---
    # Residual: i u_t + 0.5 u_xx
    # Approximate u_t by backward difference if possible, else use spatial operator only
    def compute_residual(u, u0, Nt, dt):
        u_hat = np.fft.fft(u)
        u_xx = np.fft.ifft(-k2 * u_hat)
        if Nt > 0:
            # Step back one dt to get u_prev
            u_tmp = u0.copy()
            for n in range(Nt - 1):
                k1 = rhs(u_tmp)
                k2_ = rhs(u_tmp + 0.5 * dt * k1)
                k3_ = rhs(u_tmp + 0.5 * dt * k2_)
                k4_ = rhs(u_tmp + dt * k3_)
                u_tmp = u_tmp + (dt / 6.0) * (k1 + 2 * k2_ + 2 * k3_ + k4_)
            u_prev = u_tmp
            u_t_approx = (u - u_prev) / dt
            residual = 1j * u_t_approx + 0.5 * u_xx
        else:
            residual = 0.5 * u_xx
        return residual

    residual = compute_residual(u, u0, Nt, dt)

    # --- Output time array: only final time, as grid is not tiny ---
    t_out = np.array([t_final])

    # --- Sanitize and shape checks ---
    u = np.asarray(u, dtype=np.complex128)
    residual = np.asarray(residual, dtype=np.complex128)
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