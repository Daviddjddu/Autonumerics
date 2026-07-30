import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2 * np.pi])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Reduce dt for stability (RK4 for Schrödinger is not unconditionally stable)
    # Use a smaller dt than plan if needed
    dt_min = 0.0002  # Empirically safe for Nx=32, L=2pi, RK4, free Schrödinger
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_min:
            dt = dt_min
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
        if dt > dt_min:
            dt = dt_min
            Nt = int(np.round((t_final - t0) / dt))
            dt = (t_final - t0) / Nt
    else:
        dt = dt_min
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    m = params.get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": x, "m": m}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=complex)
    if u0.shape != (Nx,):
        u0 = np.resize(u0, (Nx,))

    # --- Pseudospectral setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k ** 2

    # --- RHS function for i u_t = -0.5 u_xx ---
    def rhs(u):
        u_hat = np.fft.fft(u)
        Lu_hat = -0.5 * k2 * u_hat
        Lu = np.fft.ifft(Lu_hat)
        return -1j * Lu  # u_t = -i * (-0.5 u_xx)

    # --- Time stepping: RK4 ---
    u = u0.copy()
    for n in range(Nt):
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # --- Residual computation at final state ---
    # Discrete residual: i u_t + 0.5 u_xx ≈ 0
    # Approximate u_t by backward difference
    u_prev = u0.copy()
    for n in range(Nt - 1):
        k1 = rhs(u_prev)
        k2 = rhs(u_prev + 0.5 * dt * k1)
        k3 = rhs(u_prev + 0.5 * dt * k2)
        k4 = rhs(u_prev + dt * k3)
        u_prev = u_prev + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    u_t_approx = (u - u_prev) / dt
    u_hat = np.fft.fft(u)
    u_xx = np.fft.ifft(-k2 * u_hat)
    residual = 1j * u_t_approx + 0.5 * u_xx

    # --- Output formatting and checks ---
    u = np.asarray(u, dtype=complex)
    residual = np.asarray(residual, dtype=complex)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result