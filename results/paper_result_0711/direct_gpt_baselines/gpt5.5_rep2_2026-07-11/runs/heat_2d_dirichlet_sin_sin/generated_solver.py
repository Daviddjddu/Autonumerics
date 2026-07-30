import numpy as np

def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    alpha = float(params.get("alpha", 0.1))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x0, x1 = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y0, y1 = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x0, x1, y0, y1 = float(x0), float(x1), float(y0), float(y1)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.1)])
    t0, tf = float(t_span[0]), float(pde_spec.get("final_time", t_span[-1]))

    nx = int(plan.get("nx", 81)) if isinstance(plan, dict) else 81
    ny = int(plan.get("ny", 81)) if isinstance(plan, dict) else 81
    nx = max(nx, 5)
    ny = max(ny, 5)

    x = np.linspace(x0, x1, nx)
    y = np.linspace(y0, y1, ny)
    dx = (x1 - x0) / (nx - 1)
    dy = (y1 - y0) / (ny - 1)

    inv_h2_sum = 1.0 / dx**2 + 1.0 / dy**2
    dt_stable = 0.45 / (2.0 * alpha * inv_h2_sum) if alpha > 0 else (tf - t0)
    if dt_stable <= 0 or not np.isfinite(dt_stable):
        dt_stable = tf - t0

    nt = max(1, int(np.ceil((tf - t0) / dt_stable)))
    t = np.linspace(t0, tf, nt + 1)
    dt = (tf - t0) / nt

    X, Y = np.meshgrid(x, y, indexing="xy")

    ic = pde_spec.get("initial_condition", "0.0")
    safe_env = {
        "np": np,
        "x": X,
        "y": Y,
        "t": t0,
        "pi": np.pi,
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "sqrt": np.sqrt,
    }
    try:
        u0 = eval(ic, {"__builtins__": {}}, safe_env)
        if np.isscalar(u0):
            u0 = np.full((ny, nx), float(u0), dtype=float)
        else:
            u0 = np.asarray(u0, dtype=float)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    if u0.shape != (ny, nx):
        u0 = np.broadcast_to(u0, (ny, nx)).astype(float).copy()

    bc = pde_spec.get("boundary_conditions", {})
    bc_type = str(bc.get("type", "dirichlet")).lower()
    bc_values = bc.get("values", {})
    dirichlet_value = float(bc_values.get("u", 0.0)) if isinstance(bc_values, dict) else 0.0

    def apply_bc(a):
        if bc_type == "dirichlet":
            a[0, :] = dirichlet_value
            a[-1, :] = dirichlet_value
            a[:, 0] = dirichlet_value
            a[:, -1] = dirichlet_value
        return a

    u = np.empty((nt + 1, ny, nx), dtype=float)
    u[0] = apply_bc(u0.copy())

    rx = alpha * dt / dx**2
    ry = alpha * dt / dy**2

    for n in range(nt):
        un = u[n]
        unew = un.copy()
        unew[1:-1, 1:-1] = (
            un[1:-1, 1:-1]
            + rx * (un[1:-1, 2:] - 2.0 * un[1:-1, 1:-1] + un[1:-1, :-2])
            + ry * (un[2:, 1:-1] - 2.0 * un[1:-1, 1:-1] + un[:-2, 1:-1])
        )
        u[n + 1] = apply_bc(unew)

    residual = np.zeros_like(u)

    for n in range(nt):
        lap = np.zeros((ny, nx), dtype=float)
        lap[1:-1, 1:-1] = (
            (u[n, 1:-1, 2:] - 2.0 * u[n, 1:-1, 1:-1] + u[n, 1:-1, :-2]) / dx**2
            + (u[n, 2:, 1:-1] - 2.0 * u[n, 1:-1, 1:-1] + u[n, :-2, 1:-1]) / dy**2
        )
        residual[n, 1:-1, 1:-1] = (
            (u[n + 1, 1:-1, 1:-1] - u[n, 1:-1, 1:-1]) / dt
            - alpha * lap[1:-1, 1:-1]
        )

    lap_last = np.zeros((ny, nx), dtype=float)
    lap_last[1:-1, 1:-1] = (
        (u[-1, 1:-1, 2:] - 2.0 * u[-1, 1:-1, 1:-1] + u[-1, 1:-1, :-2]) / dx**2
        + (u[-1, 2:, 1:-1] - 2.0 * u[-1, 1:-1, 1:-1] + u[-1, :-2, 1:-1]) / dy**2
    )
    residual[-1, 1:-1, 1:-1] = (
        (u[-1, 1:-1, 1:-1] - u[-2, 1:-1, 1:-1]) / dt
        - alpha * lap_last[1:-1, 1:-1]
    )

    if bc_type == "dirichlet":
        residual[:, 0, :] = u[:, 0, :] - dirichlet_value
        residual[:, -1, :] = u[:, -1, :] - dirichlet_value
        residual[:, :, 0] = u[:, :, 0] - dirichlet_value
        residual[:, :, -1] = u[:, :, -1] - dirichlet_value

    return {
        "u": u,
        "coords": {
            "t": t,
            "x": x,
            "y": y,
        },
        "t": t,
        "residual": residual,
    }
