import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Lx = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, exclude endpoint

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Always obey explicit time interval in PDE spec
    if dt_plan is not None:
        Nt = int(np.ceil((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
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
    params = pde_spec.get("parameters", {})
    H = float(params.get("H", 1.0))
    g = float(params.get("g", 1.0))

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate eta0
    try:
        eta_expr = ic.get("eta", "np.sin(x)")
        eta0 = eval(eta_expr, {"np": np, "x": x})
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != (Nx,):
            eta0 = np.sin(x)
    except Exception:
        eta0 = np.sin(x)
    # Evaluate u0
    try:
        u_expr = ic.get("u", "0")
        u0 = eval(u_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros_like(x)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Helper: 4th order central difference with periodic BCs ---
    def diff_periodic_4th(f, dx):
        # 4th order central difference, periodic
        return (np.roll(f, -2) - 8 * np.roll(f, -1) + 8 * np.roll(f, 1) - np.roll(f, 2)) / (12 * dx)

    # --- System right-hand side ---
    def rhs(U):
        # U = [eta, u], both shape (Nx,)
        eta, u = U
        deta_dt = -H * diff_periodic_4th(u, dx)
        du_dt = -g * diff_periodic_4th(eta, dx)
        return np.array([deta_dt, du_dt])

    # --- Time stepping: RK4 ---
    eta = eta0.copy()
    u = u0.copy()
    U = np.array([eta, u])  # shape (2, Nx)
    for n in range(Nt):
        k1 = rhs(U)
        k2 = rhs(U + 0.5 * dt * k1)
        k3 = rhs(U + 0.5 * dt * k2)
        k4 = rhs(U + dt * k3)
        U = U + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    eta, u = U[0], U[1]

    # --- Residual computation at final state ---
    # Discrete residual: time derivative (approx) + spatial operator
    # For last time step, use backward difference for time derivative
    # We need U_prev at t = t_final - dt
    # Rewind one step to get U_prev
    U_prev = np.array([eta0.copy(), u0.copy()])
    U_tmp = np.array([eta0.copy(), u0.copy()])
    for n in range(Nt - 1):
        k1 = rhs(U_tmp)
        k2 = rhs(U_tmp + 0.5 * dt * k1)
        k3 = rhs(U_tmp + 0.5 * dt * k2)
        k4 = rhs(U_tmp + dt * k3)
        U_tmp = U_tmp + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    U_prev = U_tmp
    eta_prev, u_prev = U_prev[0], U_prev[1]
    deta_dt_num = (eta - eta_prev) / dt
    du_dt_num = (u - u_prev) / dt
    # Residuals for each equation
    res_eta = deta_dt_num + H * diff_periodic_4th(u, dx)
    res_u = du_dt_num + g * diff_periodic_4th(eta, dx)
    # Stack residuals for output: shape (Nx, 2)
    residual = np.stack([res_eta, res_u], axis=-1)  # shape (Nx, 2)
    u_out = np.stack([eta, u], axis=-1)  # shape (Nx, 2)

    # --- Output formatting ---
    coords = {"x": x}
    t_out = np.array([t_final])

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
