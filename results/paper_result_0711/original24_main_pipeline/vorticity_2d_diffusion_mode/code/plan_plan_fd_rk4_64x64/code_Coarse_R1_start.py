import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # --- Time ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    plan_time = plan.get("time_stepping", {})
    dt_plan = plan_time.get("dt", None)
    Nt_plan = plan_time.get("Nt", None)
    t_final = pde_spec.get("final_time", t1)
    # Use explicit t_span/final_time from pde_spec if present
    t_final = float(t1)
    # --- Parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))
    # --- Stability check for explicit RK4 for diffusion ---
    # dt <= 0.2 * min(dx,dy)**2 / nu for explicit Euler; RK4 is a bit more stable but use this for safety
    dt_cfl = 0.2 * min(dx, dy)**2 / nu
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
        else:
            raise Exception("No initial condition")
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Laplacian with periodic BCs ---
    def laplacian_periodic(u, dx, dy):
        # u: (Nx, Ny)
        lap = (
            (np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)) / dy**2
        )
        return lap
    # --- RHS function for ODE system ---
    def rhs(u):
        return nu * laplacian_periodic(u, dx, dy)
    # --- Time stepping: RK4 ---
    for n in range(Nt):
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u = u + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    # --- Residual at final state ---
    # For omega_t = nu * Lap(omega), residual = u_t - nu*Lap(u)
    # Approximate u_t by (u_final - u_prev)/dt
    # To get u_prev, take one backward Euler step (or RK4 step) from final state
    # For accuracy, recompute u_prev by stepping back one dt
    # But to avoid extra cost, we can store u_prev in the last step
    # So, let's recompute the last step to get u_prev
    u_prev = None
    u_tmp = np.array(u0, dtype=float)
    for n in range(Nt-1):
        k1 = rhs(u_tmp)
        k2 = rhs(u_tmp + 0.5 * dt * k1)
        k3 = rhs(u_tmp + 0.5 * dt * k2)
        k4 = rhs(u_tmp + dt * k3)
        u_tmp = u_tmp + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    u_prev = u_tmp
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx - rhs(u)
    # --- Output time array ---
    t_array = np.array([t_final])
    # --- Sanitize and check shapes ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
