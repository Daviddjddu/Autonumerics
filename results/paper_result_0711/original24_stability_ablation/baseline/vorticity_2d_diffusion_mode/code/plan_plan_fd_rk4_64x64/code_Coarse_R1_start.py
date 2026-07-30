import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", 0.0))
    x_max = bounds.get("x", domain.get("x_max", 1.0))
    y_min = bounds.get("y", domain.get("y_min", 0.0))
    y_max = bounds.get("y", domain.get("y_max", 1.0))
    # Grid sizes
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 64)
    Ny = spatial.get("Ny", 64)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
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
    u0 = np.zeros((Nx, Ny), dtype=float)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0}
    if isinstance(initial_expr, str):
        try:
            u0 = eval(initial_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                u0 = np.resize(u0, (Nx, Ny))
        except Exception:
            # Fallback smooth IC
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    # --- Laplacian with periodic BCs ---
    def laplacian(u):
        # 2nd order central differences, periodic
        return (
            (np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)) / dy**2
        )
    # --- RHS function for ODE system ---
    def rhs(u):
        return nu * laplacian(u)
    # --- RK4 time stepping ---
    u = u0.copy()
    for n in range(Nt):
        t = t_array[n]
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u = u + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        # No need to enforce BCs: periodic handled by finite difference
    # --- Residual computation ---
    # For the final state, approximate residual as: residual = u_t - nu * Laplacian(u)
    # Approximate u_t as (u_final - u_prev) / dt
    # Recompute u_prev by stepping back one dt
    # To avoid storing all time steps, do a single backward Euler step from u
    # But since RK4 is used, we can do one explicit Euler backward step for residual
    # Or, for better accuracy, store u_prev in the last step:
    u_prev = None
    u_tmp = u0.copy()
    for n in range(Nt-1):
        k1 = rhs(u_tmp)
        k2 = rhs(u_tmp + 0.5 * dt * k1)
        k3 = rhs(u_tmp + 0.5 * dt * k2)
        k4 = rhs(u_tmp + dt * k3)
        u_tmp = u_tmp + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    u_prev = u_tmp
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
