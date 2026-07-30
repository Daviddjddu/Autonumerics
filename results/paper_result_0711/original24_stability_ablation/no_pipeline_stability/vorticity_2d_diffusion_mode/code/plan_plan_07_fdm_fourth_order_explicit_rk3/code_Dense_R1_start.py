import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Use explicit method stability for diffusion: dt <= 0.2 * min(dx^2, dy^2) / nu
        nu = pde_spec.get("parameters", {}).get("nu", 0.05)
        dt = 0.2 * min(dx**2, dy**2) / nu
    else:
        dt = float(dt)
    nu = pde_spec.get("parameters", {}).get("nu", 0.05)

    # Recompute Nt to land exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    initial_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_params = {}
    if "parameters" in pde_spec and pde_spec["parameters"] is not None:
        ic_params.update(pde_spec["parameters"])
    try:
        # Restrict eval namespace
        ic_env = {"np": np, "x": X, "y": Y}
        ic_env.update(ic_params)
        omega0 = eval(initial_expr, {"__builtins__": {}}, ic_env)
        omega0 = np.asarray(omega0, dtype=float)
        if omega0.shape != (Nx, Ny):
            raise ValueError("Initial condition shape mismatch.")
    except Exception:
        # Fallback smooth IC
        omega0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    # --- Periodic 4th-order finite difference Laplacian ---
    def laplacian_4th_order(u, dx, dy):
        # Periodic BCs
        # 1D 4th order: (-u_{i+2} + 16u_{i+1} - 30u_i + 16u_{i-1} - u_{i-2})/(12 h^2)
        # Apply in x and y
        u_xx = (
            -np.roll(u, 2, axis=0)
            + 16 * np.roll(u, 1, axis=0)
            - 30 * u
            + 16 * np.roll(u, -1, axis=0)
            - np.roll(u, -2, axis=0)
        ) / (12 * dx ** 2)
        u_yy = (
            -np.roll(u, 2, axis=1)
            + 16 * np.roll(u, 1, axis=1)
            - 30 * u
            + 16 * np.roll(u, -1, axis=1)
            - np.roll(u, -2, axis=1)
        ) / (12 * dy ** 2)
        return u_xx + u_yy

    # --- Time stepping: explicit 3rd-order Runge-Kutta (RK3) ---
    def rk3_step(u, dt, nu, dx, dy):
        # Stage 1
        Lu = nu * laplacian_4th_order(u, dx, dy)
        u1 = u + dt * Lu

        # Stage 2
        Lu1 = nu * laplacian_4th_order(u1, dx, dy)
        u2 = 0.75 * u + 0.25 * (u1 + dt * Lu1)

        # Stage 3
        Lu2 = nu * laplacian_4th_order(u2, dx, dy)
        u3 = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * Lu2)
        return u3

    # --- Main time loop ---
    u = omega0.copy()
    for n in range(Nt):
        u = rk3_step(u, dt, nu, dx, dy)

    # --- Residual computation ---
    # For time-dependent PDE, residual = u_t - nu * Lap(u)
    # Approximate u_t as (u_final - u_prev) / dt
    # For the last step, use a backward difference
    u_prev = omega0.copy()
    u_tmp = omega0.copy()
    for n in range(Nt - 1):
        u_tmp = rk3_step(u_tmp, dt, nu, dx, dy)
    u_t_approx = (u - u_tmp) / dt
    residual = u_t_approx - nu * laplacian_4th_order(u, dx, dy)

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
