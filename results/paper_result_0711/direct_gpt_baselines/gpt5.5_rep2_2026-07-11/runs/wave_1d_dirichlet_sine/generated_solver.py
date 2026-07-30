import numpy as np

def solve_pde(pde_spec, plan):
    def _get_param(name, default=None):
        return pde_spec.get("parameters", {}).get(name, default)

    def _safe_eval(expr, x_val=None, t_val=None, extra=None):
        if expr is None:
            return 0.0
        if not isinstance(expr, str):
            return expr
        ns = {"np": np}
        ns.update(pde_spec.get("parameters", {}))
        if x_val is not None:
            ns["x"] = x_val
        if t_val is not None:
            ns["t"] = t_val
        if extra:
            ns.update(extra)
        return eval(expr, {"__builtins__": {}}, ns)

    def _broadcast_to_shape(value, shape):
        arr = np.asarray(value, dtype=float)
        if arr.shape == shape:
            return arr.copy()
        if arr.shape == ():
            return np.full(shape, float(arr), dtype=float)
        return np.broadcast_to(arr, shape).astype(float).copy()

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = float(bounds["x"][0]), float(bounds["x"][1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))

    if "t_span" in pde_spec:
        t0, tf = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    else:
        t0 = 0.0
        tf = float(pde_spec.get("final_time", 1.0))

    c = float(_get_param("c", 1.0))

    user_nx = None
    if isinstance(plan, dict):
        user_nx = plan.get("nx", None)
        if user_nx is None and isinstance(plan.get("grid", None), dict):
            user_nx = plan["grid"].get("nx", None)

    nx = int(user_nx) if user_nx is not None else 401
    nx = max(nx, 5)

    x = np.linspace(x_min, x_max, nx)
    dx = (x_max - x_min) / (nx - 1)

    c_abs = max(abs(c), 1.0e-14)
    cfl = 0.9
    if isinstance(plan, dict):
        cfl = float(plan.get("cfl", plan.get("CFL", cfl)))
    dt_nominal = cfl * dx / c_abs

    total_time = tf - t0
    if total_time <= 0:
        nsteps = 0
        t = np.array([t0], dtype=float)
        dt = 0.0
    else:
        nsteps = int(np.ceil(total_time / dt_nominal))
        nsteps = max(nsteps, 1)
        dt = total_time / nsteps
        t = np.linspace(t0, tf, nsteps + 1)
        t[-1] = tf

    nt = len(t)
    u = np.zeros((nt, nx), dtype=float)

    ic = pde_spec.get("initial_condition", {})
    disp_expr = ic.get("displacement", ic.get("u", ic.get("u(x,0)", "0")))
    vel_expr = ic.get("velocity", ic.get("u_t", ic.get("ut", "0")))

    u[0, :] = _broadcast_to_shape(_safe_eval(disp_expr, x_val=x, t_val=t0), (nx,))
    v0 = _broadcast_to_shape(_safe_eval(vel_expr, x_val=x, t_val=t0), (nx,))

    bc = pde_spec.get("boundary_conditions", {})
    bc_values = bc.get("values", {}) if isinstance(bc, dict) else {}

    left_expr = "0"
    right_expr = "0"

    for key, val in bc_values.items():
        k = str(key).replace(" ", "")
        if "left" in k.lower() or k.startswith("u(0,") or k.startswith("u(0.0,"):
            left_expr = val
        elif "right" in k.lower() or k.startswith("u(1,") or k.startswith("u(1.0,"):
            right_expr = val
        elif k.startswith("u(") and "," in k:
            inside = k[k.find("(") + 1:k.find(",")]
            try:
                xpos = float(inside)
                if abs(xpos - x_min) <= 1.0e-12 * max(1.0, abs(x_min)):
                    left_expr = val
                elif abs(xpos - x_max) <= 1.0e-12 * max(1.0, abs(x_max)):
                    right_expr = val
            except Exception:
                pass

    def _bc_left(time_value):
        return float(np.asarray(_safe_eval(left_expr, x_val=x_min, t_val=time_value), dtype=float))

    def _bc_right(time_value):
        return float(np.asarray(_safe_eval(right_expr, x_val=x_max, t_val=time_value), dtype=float))

    def _apply_dirichlet(row_index):
        u[row_index, 0] = _bc_left(t[row_index])
        u[row_index, -1] = _bc_right(t[row_index])

    source_terms = pde_spec.get("source_terms", {})
    source_expr = None
    if isinstance(source_terms, dict) and len(source_terms) > 0:
        for preferred in ("source", "forcing", "f", "rhs"):
            if preferred in source_terms:
                source_expr = source_terms[preferred]
                break
        if source_expr is None:
            source_expr = next(iter(source_terms.values()))

    def _source(x_values, time_value):
        if source_expr is None:
            return np.zeros_like(np.asarray(x_values, dtype=float), dtype=float)
        return _broadcast_to_shape(_safe_eval(source_expr, x_val=x_values, t_val=time_value), np.asarray(x_values).shape)

    _apply_dirichlet(0)

    if nt >= 2:
        r2 = (c * dt / dx) ** 2
        u[1, 1:-1] = (
            u[0, 1:-1]
            + dt * v0[1:-1]
            + 0.5 * r2 * (u[0, 2:] - 2.0 * u[0, 1:-1] + u[0, :-2])
            + 0.5 * dt * dt * _source(x[1:-1], t0)
        )
        _apply_dirichlet(1)

        for n in range(1, nt - 1):
            u[n + 1, 1:-1] = (
                2.0 * u[n, 1:-1]
                - u[n - 1, 1:-1]
                + r2 * (u[n, 2:] - 2.0 * u[n, 1:-1] + u[n, :-2])
                + dt * dt * _source(x[1:-1], t[n])
            )
            _apply_dirichlet(n + 1)

    residual = np.zeros_like(u)

    if nt == 1:
        u_xx = np.zeros_like(u)
        if nx >= 3:
            u_xx[:, 1:-1] = (u[:, 2:] - 2.0 * u[:, 1:-1] + u[:, :-2]) / (dx * dx)
        if nx >= 4:
            u_xx[:, 0] = (2.0 * u[:, 0] - 5.0 * u[:, 1] + 4.0 * u[:, 2] - u[:, 3]) / (dx * dx)
            u_xx[:, -1] = (2.0 * u[:, -1] - 5.0 * u[:, -2] + 4.0 * u[:, -3] - u[:, -4]) / (dx * dx)
        X = x[None, :]
        source_grid = _source(X, t0)
        residual = -c * c * u_xx - _broadcast_to_shape(source_grid, u.shape)
    else:
        u_xx = np.zeros_like(u)
        if nx >= 3:
            u_xx[:, 1:-1] = (u[:, 2:] - 2.0 * u[:, 1:-1] + u[:, :-2]) / (dx * dx)
        if nx >= 4:
            u_xx[:, 0] = (2.0 * u[:, 0] - 5.0 * u[:, 1] + 4.0 * u[:, 2] - u[:, 3]) / (dx * dx)
            u_xx[:, -1] = (2.0 * u[:, -1] - 5.0 * u[:, -2] + 4.0 * u[:, -3] - u[:, -4]) / (dx * dx)
        elif nx >= 2:
            u_xx[:, 0] = u_xx[:, 1]
            u_xx[:, -1] = u_xx[:, -2]

        u_tt = np.zeros_like(u)
        if nt >= 3:
            u_tt[1:-1, :] = (u[2:, :] - 2.0 * u[1:-1, :] + u[:-2, :]) / (dt * dt)
        if nt >= 4:
            u_tt[0, :] = (2.0 * u[0, :] - 5.0 * u[1, :] + 4.0 * u[2, :] - u[3, :]) / (dt * dt)
            u_tt[-1, :] = (2.0 * u[-1, :] - 5.0 * u[-2, :] + 4.0 * u[-3, :] - u[-4, :]) / (dt * dt)
        elif nt == 3:
            u_tt[0, :] = u_tt[1, :]
            u_tt[2, :] = u_tt[1, :]
        elif nt == 2:
            u_tt[:, :] = 0.0

        T_grid = t[:, None]
        X_grid = x[None, :]
        if source_expr is None:
            source_grid = np.zeros_like(u)
        else:
            source_grid = _broadcast_to_shape(_safe_eval(source_expr, x_val=X_grid, t_val=T_grid), u.shape)

        residual = u_tt - c * c * u_xx - source_grid

    return {
        "u": u,
        "coords": {"x": x, "t": t},
        "t": t,
        "residual": residual,
    }
