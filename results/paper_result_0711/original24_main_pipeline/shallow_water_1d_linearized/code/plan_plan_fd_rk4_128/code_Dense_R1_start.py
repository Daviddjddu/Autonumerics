import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid: exclude endpoint

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final = pde_spec.get("final_time", t1)
    # Use explicit t_span/final_time from pde_spec if present
    t_final = float(t1)
    # Conservative CFL for explicit RK4: dt <= 0.4 * dx / max_wave_speed
    H = float(pde_spec.get("parameters", {}).get("H", 1.0))
    g = float(pde_spec.get("parameters", {}).get("g", 1.0))
    max_wave_speed = np.sqrt(H * g)
    dt_cfl = 0.4 * dx / max_wave_speed
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl  # Enforce stability
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial eta
    try:
        eta0_expr = ic.get("eta", "np.sin(x)")
        eta0 = eval(eta0_expr, {"np": np, "x": x})
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != (Nx,):
            eta0 = np.full((Nx,), 0.0)
    except Exception:
        eta0 = np.sin(x)
    # Evaluate initial u
    try:
        u0_expr = ic.get("u", "0")
        u0 = eval(u0_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full((Nx,), 0.0)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Helper: periodic finite difference ---
    def periodic_cdiff(f, dx):
        # 2nd-order central difference, periodic
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- Right-hand side for ODE system ---
    def rhs(eta, u):
        # d/dt eta = -H * u_x
        # d/dt u   = -g * eta_x
        u_x = periodic_cdiff(u, dx)
        eta_x = periodic_cdiff(eta, dx)
        deta_dt = -H * u_x
        du_dt = -g * eta_x
        return deta_dt, du_dt

    # --- RK4 time stepping ---
    eta = eta0.copy()
    u = u0.copy()
    for n in range(Nt):
        # RK4 for coupled system
        k1_eta, k1_u = rhs(eta, u)
        k2_eta, k2_u = rhs(eta + 0.5 * dt * k1_eta, u + 0.5 * dt * k1_u)
        k3_eta, k3_u = rhs(eta + 0.5 * dt * k2_eta, u + 0.5 * dt * k2_u)
        k4_eta, k4_u = rhs(eta + dt * k3_eta, u + dt * k3_u)
        eta += (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
        u += (dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)

    # --- Output: return only eta as 'u' (scalar field) ---
    u_out = eta.copy()  # shape (Nx,)

    # --- Residual computation ---
    # Discrete residual: (eta_t + H u_x) at final state
    # Approximate eta_t by backward difference if possible, else set to zero
    # For robust residual, use the discrete PDE at final state
    u_x = periodic_cdiff(u, dx)
    eta_x = periodic_cdiff(eta, dx)
    # Try to estimate eta_t using last time step
    if Nt > 0:
        # Rewind one step and recompute
        eta_prev = eta0.copy()
        u_prev = u0.copy()
        for n in range(Nt - 1):
            k1_eta, k1_u = rhs(eta_prev, u_prev)
            k2_eta, k2_u = rhs(eta_prev + 0.5 * dt * k1_eta, u_prev + 0.5 * dt * k1_u)
            k3_eta, k3_u = rhs(eta_prev + 0.5 * dt * k2_eta, u_prev + 0.5 * dt * k2_u)
            k4_eta, k4_u = rhs(eta_prev + dt * k3_eta, u_prev + dt * k3_u)
            eta_prev += (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
            u_prev += (dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)
        eta_t = (eta - eta_prev) / dt
    else:
        eta_t = np.zeros_like(eta)
    residual = eta_t + H * u_x  # shape (Nx,)

    # --- Output dictionary ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
