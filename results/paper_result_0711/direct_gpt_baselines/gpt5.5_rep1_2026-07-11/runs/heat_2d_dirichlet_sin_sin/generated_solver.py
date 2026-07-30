import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only finite-difference solver for the supplied 2D heat equation problem.

    Returns
    -------
    dict with:
        u        : ndarray, shape (nt+1, nx, ny)
        coords   : dict containing x, y, t arrays
        residual : ndarray, same shape as u
    """
    if pde_spec is None:
        pde_spec = {}

    params = pde_spec.get("parameters", {})
    alpha = float(params.get("alpha", 0.1))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_min, y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_min), float(x_max)
    y_min, y_max = float(y_min), float(y_max)

    if "final_time" in pde_spec:
        t0 = float(pde_spec.get("t_span", [0.0, pde_spec["final_time"]])[0])
        tf = float(pde_spec["final_time"])
    else:
        t_span = pde_spec.get("t_span", [0.0, 0.1])
        t0, tf = float(t_span[0]), float(t_span[1])

    # Grid choice. 81x81 gives a modest, stable, reasonably accurate solve.
    nx = int(plan.get("nx", 81)) if isinstance(plan, dict) else 81
    ny = int(plan.get("ny", 81)) if isinstance(plan, dict) else 81
    nx = max(nx, 5)
    ny = max(ny, 5)

    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    dx = (x_max - x_min) / (nx - 1)
    dy = (y_max - y_min) / (ny - 1)

    # Explicit Euler stability for 2D heat:
    # alpha*dt*(1/dx^2 + 1/dy^2) <= 1/2.
    # Use a safety factor below the limit and choose nt so tf is hit exactly.
    duration = tf - t0
    if duration < 0:
        raise ValueError("Final time must be greater than or equal to initial time.")

    if duration == 0.0:
        nt = 0
        dt = 0.0
    else:
        stable_dt = 0.45 / (alpha * (1.0 / dx**2 + 1.0 / dy**2)) if alpha > 0 else duration
        nt = int(np.ceil(duration / stable_dt))
        nt = max(nt, 1)
        dt = duration / nt

    t = np.linspace(t0, tf, nt + 1)

    X, Y = np.meshgrid(x, y, indexing="ij")

    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)*np.sin(np.pi*y)")
    safe_ns = {
        "np": np,
        "x": X,
        "y": Y,
        "X": X,
        "Y": Y,
        "pi": np.pi,
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "sqrt": np.sqrt,
    }

    try:
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_ns)
        if np.isscalar(u0):
            u0 = np.full((nx, ny), float(u0), dtype=float)
        else:
            u0 = np.asarray(u0, dtype=float)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    if u0.shape != (nx, ny):
        try:
            u0 = np.broadcast_to(u0, (nx, ny)).astype(float).copy()
        except Exception:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    bc = pde_spec.get("boundary_conditions", {})
    bc_values = bc.get("values", {})
    bc_val = float(bc_values.get("u", 0.0))

    u0[0, :] = bc_val
    u0[-1, :] = bc_val
    u0[:, 0] = bc_val
    u0[:, -1] = bc_val

    u = np.empty((nt + 1, nx, ny), dtype=float)
    u[0] = u0

    if nt > 0:
        rx = alpha * dt / dx**2
        ry = alpha * dt / dy**2

        for n in range(nt):
            un = u[n]
            unew = u[n + 1]

            unew[:, :] = un
            unew[1:-1, 1:-1] = (
                un[1:-1, 1:-1]
                + rx * (un[2:, 1:-1] - 2.0 * un[1:-1, 1:-1] + un[:-2, 1:-1])
                + ry * (un[1:-1, 2:] - 2.0 * un[1:-1, 1:-1] + un[1:-1, :-2])
            )

            unew[0, :] = bc_val
            unew[-1, :] = bc_val
            unew[:, 0] = bc_val
            unew[:, -1] = bc_val

    residual = np.zeros_like(u)

    # PDE residual in the interior.  Use the same forward-time, centered-space
    # operator used by the explicit update for n=0,...,nt-1.
    if nt > 0:
        lap = (
            (u[:-1, 2:, 1:-1] - 2.0 * u[:-1, 1:-1, 1:-1] + u[:-1, :-2, 1:-1]) / dx**2
            + (u[:-1, 1:-1, 2:] - 2.0 * u[:-1, 1:-1, 1:-1] + u[:-1, 1:-1, :-2]) / dy**2
        )
        residual[:-1, 1:-1, 1:-1] = (
            (u[1:, 1:-1, 1:-1] - u[:-1, 1:-1, 1:-1]) / dt - alpha * lap
        )

        # For the final time slice, use a backward-time residual.
        lap_final = (
            (u[-1, 2:, 1:-1] - 2.0 * u[-1, 1:-1, 1:-1] + u[-1, :-2, 1:-1]) / dx**2
            + (u[-1, 1:-1, 2:] - 2.0 * u[-1, 1:-1, 1:-1] + u[-1, 1:-1, :-2]) / dy**2
        )
        residual[-1, 1:-1, 1:-1] = (
            (u[-1, 1:-1, 1:-1] - u[-2, 1:-1, 1:-1]) / dt - alpha * lap_final
        )

    # Boundary residuals measure boundary-condition satisfaction.
    residual[:, 0, :] = u[:, 0, :] - bc_val
    residual[:, -1, :] = u[:, -1, :] - bc_val
    residual[:, :, 0] = u[:, :, 0] - bc_val
    residual[:, :, -1] = u[:, :, -1] - bc_val

    return {
        "u": u,
        "coords": {
            "x": x,
            "y": y,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
