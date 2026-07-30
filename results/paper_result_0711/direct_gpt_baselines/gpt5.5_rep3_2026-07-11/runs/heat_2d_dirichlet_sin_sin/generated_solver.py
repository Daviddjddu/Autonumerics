import numpy as np

def solve_pde(pde_spec, plan):
    pde_spec = {} if pde_spec is None else pde_spec
    plan = {} if plan is None else plan

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})

    x_min = float(bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0])
    x_max = float(bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1])
    y_min = float(bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0])
    y_max = float(bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1])

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    params = pde_spec.get("parameters", {})
    alpha = float(params.get("alpha", 1.0))

    grid_plan = plan.get("grid", {}) if isinstance(plan.get("grid", {}), dict) else {}
    nx = int(grid_plan.get("nx", plan.get("nx", 65) if isinstance(plan, dict) else 65))
    ny = int(grid_plan.get("ny", plan.get("ny", 65) if isinstance(plan, dict) else 65))
    nx = max(nx, 5)
    ny = max(ny, 5)

    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")

    hx = (x_max - x_min) / (nx - 1)
    hy = (y_max - y_min) / (ny - 1)

    safe_np_names = {
        "np": np,
        "pi": np.pi,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "log": np.log,
        "abs": np.abs,
        "minimum": np.minimum,
        "maximum": np.maximum,
    }

    def eval_expr(expr, t_value=0.0, u_value=None):
        if expr is None:
            return np.zeros((nx, ny), dtype=float)
        if isinstance(expr, (int, float, np.number)):
            return np.full((nx, ny), float(expr), dtype=float)
        if isinstance(expr, np.ndarray):
            arr = np.asarray(expr, dtype=float)
            if arr.shape == ():
                return np.full((nx, ny), float(arr), dtype=float)
            if arr.shape == (nx, ny):
                return arr.copy()
            return np.broadcast_to(arr, (nx, ny)).astype(float).copy()
        if isinstance(expr, str):
            env = dict(safe_np_names)
            env.update(params)
            env.update({
                "x": X,
                "y": Y,
                "X": X,
                "Y": Y,
                "t": float(t_value),
            })
            if u_value is not None:
                env["u"] = u_value
            val = eval(expr, {"__builtins__": {}}, env)
            arr = np.asarray(val, dtype=float)
            if arr.shape == ():
                return np.full((nx, ny), float(arr), dtype=float)
            if arr.shape == (nx, ny):
                return arr.copy()
            return np.broadcast_to(arr, (nx, ny)).astype(float).copy()
        return np.zeros((nx, ny), dtype=float)

    bc_spec = pde_spec.get("boundary_conditions", {})
    bc_type = str(bc_spec.get("type", "dirichlet")).lower()
    bc_values = bc_spec.get("values", {})
    if isinstance(bc_values, dict):
        bc_u = bc_values.get("u", 0.0)
    else:
        bc_u = bc_values

    def boundary_field(t_value):
        return eval_expr(bc_u, t_value=t_value)

    def apply_boundary(arr, t_value):
        if bc_type == "dirichlet":
            b = boundary_field(t_value)
            arr[0, :] = b[0, :]
            arr[-1, :] = b[-1, :]
            arr[:, 0] = b[:, 0]
            arr[:, -1] = b[:, -1]
        return arr

    ic_expr = pde_spec.get("initial_condition", 0.0)
    u0 = eval_expr(ic_expr, t_value=t0)
    u0 = apply_boundary(u0, t0)

    duration = tf - t0
    if duration < 0:
        raise ValueError("final_time must be greater than or equal to initial time")

    if duration == 0.0:
        t = np.array([t0], dtype=float)
        u = u0[None, :, :]
    else:
        if alpha > 0.0:
            dt_stable = 0.45 / (alpha * (1.0 / hx**2 + 1.0 / hy**2))
        else:
            dt_stable = duration

        ts_plan = plan.get("time_stepping", {}) if isinstance(plan.get("time_stepping", {}), dict) else {}
        requested_dt = ts_plan.get("dt", plan.get("dt", None) if isinstance(plan, dict) else None)
        if requested_dt is not None:
            dt_stable = min(dt_stable, float(requested_dt))

        nsteps = max(1, int(np.ceil(duration / dt_stable)))
        t = np.linspace(t0, tf, nsteps + 1)
        t[-1] = tf

        u = np.zeros((nsteps + 1, nx, ny), dtype=float)
        u[0] = u0

        source_terms = pde_spec.get("source_terms", {})
        source_expr = None
        if isinstance(source_terms, dict) and len(source_terms) > 0:
            for key in ("source", "forcing", "f", "q", "s"):
                if key in source_terms:
                    source_expr = source_terms[key]
                    break
            if source_expr is None:
                source_expr = next(iter(source_terms.values()))

        inv_hx2 = 1.0 / hx**2
        inv_hy2 = 1.0 / hy**2

        for n in range(nsteps):
            dt = t[n + 1] - t[n]
            un = u[n]
            unew = un.copy()

            lap = (
                (un[2:, 1:-1] - 2.0 * un[1:-1, 1:-1] + un[:-2, 1:-1]) * inv_hx2
                + (un[1:-1, 2:] - 2.0 * un[1:-1, 1:-1] + un[1:-1, :-2]) * inv_hy2
            )

            rhs = alpha * lap
            if source_expr is not None:
                src = eval_expr(source_expr, t_value=t[n], u_value=un)
                rhs = rhs + src[1:-1, 1:-1]

            unew[1:-1, 1:-1] = un[1:-1, 1:-1] + dt * rhs
            unew = apply_boundary(unew, t[n + 1])
            u[n + 1] = unew

    residual = np.zeros_like(u)
    inv_hx2 = 1.0 / hx**2
    inv_hy2 = 1.0 / hy**2

    source_terms = pde_spec.get("source_terms", {})
    source_expr = None
    if isinstance(source_terms, dict) and len(source_terms) > 0:
        for key in ("source", "forcing", "f", "q", "s"):
            if key in source_terms:
                source_expr = source_terms[key]
                break
        if source_expr is None:
            source_expr = next(iter(source_terms.values()))

    nt = u.shape[0]
    for n in range(nt):
        if nt == 1:
            dudt = np.zeros((nx, ny), dtype=float)
        elif n == 0:
            dudt = (u[1] - u[0]) / (t[1] - t[0])
        elif n == nt - 1:
            dudt = (u[-1] - u[-2]) / (t[-1] - t[-2])
        else:
            dudt = (u[n + 1] - u[n - 1]) / (t[n + 1] - t[n - 1])

        lap_n = np.zeros((nx, ny), dtype=float)
        lap_n[1:-1, 1:-1] = (
            (u[n, 2:, 1:-1] - 2.0 * u[n, 1:-1, 1:-1] + u[n, :-2, 1:-1]) * inv_hx2
            + (u[n, 1:-1, 2:] - 2.0 * u[n, 1:-1, 1:-1] + u[n, 1:-1, :-2]) * inv_hy2
        )

        src_n = np.zeros((nx, ny), dtype=float)
        if source_expr is not None:
            src_n = eval_expr(source_expr, t_value=t[n], u_value=u[n])

        residual[n, 1:-1, 1:-1] = dudt[1:-1, 1:-1] - alpha * lap_n[1:-1, 1:-1] - src_n[1:-1, 1:-1]

        if bc_type == "dirichlet":
            b = boundary_field(t[n])
            residual[n, 0, :] = u[n, 0, :] - b[0, :]
            residual[n, -1, :] = u[n, -1, :] - b[-1, :]
            residual[n, :, 0] = u[n, :, 0] - b[:, 0]
            residual[n, :, -1] = u[n, :, -1] - b[:, -1]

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
