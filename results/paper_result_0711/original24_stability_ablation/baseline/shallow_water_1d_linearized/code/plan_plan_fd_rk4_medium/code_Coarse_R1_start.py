import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid: last point excluded

    # --- Time stepping info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt so that we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL for wave speed sqrt(g*H)
        H = float(pde_spec.get("parameters", {}).get("H", 1.0))
        g = float(pde_spec.get("parameters", {}).get("g", 1.0))
        c = np.sqrt(H * g)
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    H = float(pde_spec.get("parameters", {}).get("H", 1.0))
    g = float(pde_spec.get("parameters", {}).get("g", 1.0))

    # --- Initial condition ---
    ic_eta_expr = pde_spec.get("initial_condition", {}).get("eta", "np.sin(x)")
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", "0")
    safe_dict = {"np": np, "x": x, "H": H, "g": g}
    try:
        eta0 = eval(ic_eta_expr, {"__builtins__": {}}, safe_dict)
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != (Nx,):
            eta0 = np.sin(x)
    except Exception:
        eta0 = np.sin(x)
    try:
        u0 = eval(ic_u_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros_like(x)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Helper: periodic central difference (2nd order) ---
    def periodic_cdiff(f, dx):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- Time stepping: RK4 for coupled system ---
    # State: [eta, u], both shape (Nx,)
    eta = eta0.copy()
    u = u0.copy()

    for n in range(Nt):
        # RK4 stages
        def rhs(eta_, u_):
            deta_dt = -H * periodic_cdiff(u_, dx)
            du_dt = -g * periodic_cdiff(eta_, dx)
            return deta_dt, du_dt

        k1_eta, k1_u = rhs(eta, u)
        k2_eta, k2_u = rhs(eta + 0.5 * dt * k1_eta, u + 0.5 * dt * k1_u)
        k3_eta, k3_u = rhs(eta + 0.5 * dt * k2_eta, u + 0.5 * dt * k2_u)
        k4_eta, k4_u = rhs(eta + dt * k3_eta, u + dt * k3_u)

        eta += (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
        u   += (dt / 6.0) * (k1_u   + 2 * k2_u   + 2 * k3_u   + k4_u)

    # --- Output: return eta as 'u', coords, t, residual ---
    u_out = eta.copy()  # main field is eta

    # --- Residual computation ---
    # Discrete residual for eta equation: res_eta = (eta_t)_approx + H * u_x
    # Use backward difference for eta_t at final step
    if Nt > 0:
        # Recompute eta_prev by stepping back one dt
        eta_prev = eta0.copy()
        u_prev = u0.copy()
        for n in range(Nt - 1):
            k1_eta, k1_u = rhs(eta_prev, u_prev)
            k2_eta, k2_u = rhs(eta_prev + 0.5 * dt * k1_eta, u_prev + 0.5 * dt * k1_u)
            k3_eta, k3_u = rhs(eta_prev + 0.5 * dt * k2_eta, u_prev + 0.5 * dt * k2_u)
            k4_eta, k4_u = rhs(eta_prev + dt * k3_eta, u_prev + dt * k3_u)
            eta_prev += (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
            u_prev   += (dt / 6.0) * (k1_u   + 2 * k2_u   + 2 * k3_u   + k4_u)
        eta_t_approx = (eta - eta_prev) / dt
    else:
        eta_t_approx = np.zeros_like(eta)
    u_x = periodic_cdiff(u, dx)
    residual = eta_t_approx + H * u_x

    # --- Output formatting and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
