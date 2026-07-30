import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # Ensure x_min, x_max, y_min, y_max are floats, not lists
    x_bound = bounds.get("x", None)
    y_bound = bounds.get("y", None)
    if x_bound is not None and isinstance(x_bound, (list, tuple)) and len(x_bound) == 2:
        x_min, x_max = float(x_bound[0]), float(x_bound[1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))
    if y_bound is not None and isinstance(y_bound, (list, tuple)) and len(y_bound) == 2:
        y_min, y_max = float(y_bound[0]), float(y_bound[1])
    else:
        y_min = float(domain.get("y_min", 0.0))
        y_max = float(domain.get("y_max", 1.0))
    # Grid sizes
    spatial = plan.get("spatial_discretization", {})
    Nx = int(spatial.get("Nx", 64))
    Ny = int(spatial.get("Ny", 64))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # --- Time info ---
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t_span = pde_spec["t_span"]
        if isinstance(t_span, (list, tuple)) and len(t_span) == 2:
            t0, t1 = float(t_span[0]), float(t_span[1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    # Stability: dt <= dx^2/(4*nu)
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))
    dx2 = min(dx, dy)**2
    dt_stable = dx2 / (4 * nu)
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_stable)
    else:
        dt = min(0.0005, dt_stable)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    # --- Initial condition ---
    initial_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0}
    if isinstance(initial_expr, str):
        try:
            u0 = eval(initial_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                u0 = np.resize(u0, (Nx, Ny))
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    # --- Laplacian with periodic BCs ---
    def laplacian(u):
        return (
            (np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)) / dy**2
        )
    # --- RHS function for ODE system ---
    def rhs(u):
        return nu * laplacian(u)
    # --- RK4 time stepping ---
    u = u0.copy()
    u_prev = u0.copy()
    for n in range(Nt):
        t = t_array[n]
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u_next = u + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        if n == Nt - 1:
            u_prev = u.copy()
        u = u_next
    # --- Residual computation ---
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx - rhs(u)
    # --- Output sanitation ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }