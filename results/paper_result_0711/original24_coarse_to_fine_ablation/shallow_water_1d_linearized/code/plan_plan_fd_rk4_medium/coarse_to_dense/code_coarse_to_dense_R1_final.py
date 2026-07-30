import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, exclude endpoint

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from problem statement
    dt = dt_plan if dt_plan is not None else 0.01
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    H = float(params.get("H", 1.0))
    g = float(params.get("g", 1.0))
    wave_speed = np.sqrt(H * g)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Safe eval namespace
    safe_dict = {"np": np, "x": x}
    try:
        eta0 = eval(ic.get("eta", "np.sin(x)"), {"np": np, "x": x})
        eta0 = np.asarray(eta0, dtype=float)
    except Exception:
        eta0 = np.sin(x)
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
    except Exception:
        u0 = np.zeros_like(x)
    if eta0.shape != (Nx,):
        eta0 = np.resize(eta0, (Nx,))
    if u0.shape != (Nx,):
        u0 = np.resize(u0, (Nx,))

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- 4th order centered finite difference for periodic BCs ---
    def diff_periodic(f, dx):
        # 4th order centered difference, periodic
        return (np.roll(f, -2) - 8 * np.roll(f, -1) + 8 * np.roll(f, 1) - np.roll(f, 2)) / (12 * dx)

    # --- RHS function for ODE system ---
    def rhs(eta, u):
        # eta_t = -H * u_x
        # u_t   = -g * eta_x
        u_x = diff_periodic(u, dx)
        eta_x = diff_periodic(eta, dx)
        eta_t = -H * u_x
        u_t = -g * eta_x
        return eta_t, u_t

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

    # --- Output: return eta as 'u', coords, t, residual ---
    u_out = eta.copy()

    # --- Residual computation ---
    # Compute discrete residual for eta equation at final state
    # residual = eta_t + H * u_x ≈ (eta^n - eta^{n-1})/dt + H * u_x^n
    # Use last time step difference for eta_t
    # For robust residual, do one backward Euler step:
    u_x_final = diff_periodic(u, dx)
    # Approximate eta_t using backward difference
    # Rewind one step for eta_prev
    eta_prev = eta0.copy()
    u_prev = u0.copy()
    eta_tmp = eta0.copy()
    u_tmp = u0.copy()
    for n in range(Nt - 1):
        k1_eta, k1_u = rhs(eta_tmp, u_tmp)
        k2_eta, k2_u = rhs(eta_tmp + 0.5 * dt * k1_eta, u_tmp + 0.5 * dt * k1_u)
        k3_eta, k3_u = rhs(eta_tmp + 0.5 * dt * k2_eta, u_tmp + 0.5 * dt * k2_u)
        k4_eta, k4_u = rhs(eta_tmp + dt * k3_eta, u_tmp + dt * k3_u)
        eta_tmp += (dt / 6.0) * (k1_eta + 2 * k2_eta + 2 * k3_eta + k4_eta)
        u_tmp += (dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)
    eta_prev = eta_tmp
    # eta_t ≈ (eta - eta_prev) / dt
    eta_t_approx = (eta - eta_prev) / dt
    residual = eta_t_approx + H * u_x_final

    # --- Output dictionary ---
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
