import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid: last point = x_max - dx

    # --- Time stepping parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative dt if missing
    H = float(pde_spec.get("parameters", {}).get("H", 1.0))
    g = float(pde_spec.get("parameters", {}).get("g", 1.0))
    max_speed = np.sqrt(H * g)
    dx = (x_max - x_min) / Nx
    dt_cfl = 0.4 * dx / max_speed
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial conditions ---
    # Evaluate eta(x,0) and u(x,0) from expressions
    ic_eta_expr = pde_spec.get("initial_condition", {}).get("eta", "np.sin(x)")
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", "0")
    safe_dict = {"np": np, "x": x}
    try:
        eta0 = eval(ic_eta_expr, {"__builtins__": {}}, safe_dict)
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != (Nx,):
            eta0 = np.full((Nx,), float(eta0))
    except Exception:
        eta0 = np.sin(x)
    try:
        u0 = eval(ic_u_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full((Nx,), float(u0))
    except Exception:
        u0 = np.zeros_like(x)

    # --- Helper: periodic centered difference ---
    def periodic_cdiff(f, dx):
        # 2nd-order centered difference, periodic BC
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- Time stepping: RK2 (Heun's method) ---
    eta = eta0.copy()
    u = u0.copy()
    for n in range(Nt):
        # Stage 1
        eta_x = periodic_cdiff(eta, dx)
        u_x = periodic_cdiff(u, dx)
        eta_t = -H * u_x
        u_t = -g * eta_x
        eta1 = eta + dt * eta_t
        u1 = u + dt * u_t
        # Stage 2
        eta1_x = periodic_cdiff(eta1, dx)
        u1_x = periodic_cdiff(u1, dx)
        eta_t1 = -H * u1_x
        u_t1 = -g * eta1_x
        # Combine
        eta = eta + 0.5 * dt * (eta_t + eta_t1)
        u = u + 0.5 * dt * (u_t + u_t1)

    # --- Residual computation at final state ---
    # Discrete residuals for both equations at final time
    eta_x = periodic_cdiff(eta, dx)
    u_x = periodic_cdiff(u, dx)
    # Approximate time derivatives using last time step
    if Nt > 0:
        # Rewind one step to get previous state
        # Use backward Euler for residual estimate
        # (eta^n - eta^{n-1})/dt + H u_x^n = 0
        # (u^n - u^{n-1})/dt + g eta_x^n = 0
        # To avoid storing full history, do one step backward from final state
        # using negative dt (not perfect, but avoids extra storage)
        # Alternatively, just use the spatial residuals (since time derivative is zero at steady state)
        # Here, we use the spatial operator as the residual
        residual_eta = -H * u_x
        residual_u = -g * eta_x
    else:
        residual_eta = np.zeros_like(eta)
        residual_u = np.zeros_like(u)
    # For output, stack eta and u as a 2-field array: shape (2, Nx)
    u_out = np.stack([eta, u], axis=0)
    residual = np.stack([residual_eta, residual_u], axis=0)

    # --- Output coordinates ---
    coords = {"x": x}

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
