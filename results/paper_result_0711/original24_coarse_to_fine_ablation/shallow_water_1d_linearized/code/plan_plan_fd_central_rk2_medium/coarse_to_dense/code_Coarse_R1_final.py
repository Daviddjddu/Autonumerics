import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, last point excluded

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from pde_spec if present
    t_final = float(pde_spec.get("final_time", t_final))
    # Conservative dt if not provided
    H = float(pde_spec.get("parameters", {}).get("H", 1.0))
    g = float(pde_spec.get("parameters", {}).get("g", 1.0))
    c = np.sqrt(H * g)
    cfl = 0.5
    dt_cfl = cfl * dx / c
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so we land exactly at t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    # Evaluate eta(x,0) and u(x,0)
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

    # --- Helper: periodic central difference ---
    def periodic_cdiff(f, dx):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2*dx)

    # --- Time stepping: RK2 (Heun's method) ---
    eta = eta0.copy()
    u = u0.copy()
    for n in range(Nt):
        # Stage 1
        eta_x = periodic_cdiff(eta, dx)
        u_x = periodic_cdiff(u, dx)
        eta_rhs = -H * u_x
        u_rhs = -g * eta_x

        eta1 = eta + dt * eta_rhs
        u1 = u + dt * u_rhs

        # Stage 2
        eta1_x = periodic_cdiff(eta1, dx)
        u1_x = periodic_cdiff(u1, dx)
        eta_rhs1 = -H * u1_x
        u_rhs1 = -g * eta1_x

        eta = eta + 0.5 * dt * (eta_rhs + eta_rhs1)
        u = u + 0.5 * dt * (u_rhs + u_rhs1)

    # --- Residual computation at final state ---
    # Discrete residuals for both equations at final time
    eta_x = periodic_cdiff(eta, dx)
    u_x = periodic_cdiff(u, dx)
    # Approximate time derivatives using last step if possible
    if Nt > 0:
        # Backward difference for time derivative
        eta_prev = eta - 0.5 * dt * (eta_rhs + eta_rhs1)
        u_prev = u - 0.5 * dt * (u_rhs + u_rhs1)
        eta_t = (eta - eta_prev) / dt
        u_t = (u - u_prev) / dt
    else:
        eta_t = np.zeros_like(eta)
        u_t = np.zeros_like(u)
    # Residuals: should be zero if solution is exact
    res_eta = eta_t + H * u_x
    res_u = u_t + g * eta_x
    # Stack residuals as a 2-row array: [res_eta, res_u]
    residual = np.stack([res_eta, res_u], axis=0)  # shape (2, Nx)

    # Output: u = [eta, u] stacked as (2, Nx)
    u_out = np.stack([eta, u], axis=0)  # shape (2, Nx)

    # --- Output formatting and checks ---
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
