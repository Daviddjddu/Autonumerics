import numpy as np


def solve_pde(pde_spec, plan):
    params = dict(pde_spec.get("parameters", {}) or {})

    domain = pde_spec.get("domain", {}) or {}
    bounds = domain.get("bounds", {}) or {}
    if "x" in bounds:
        x_min, x_max = float(bounds["x"][0]), float(bounds["x"][1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))

    params.setdefault("x_min", x_min)
    params.setdefault("x_max", x_max)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))
    total_time = tf - t0

    c = float(params.get("c", 1.0))
    length = x_max - x_min

    requested_intervals = None
    if isinstance(plan, dict):
        for key in ("nx_intervals", "n_x_intervals", "N_x_intervals"):
            if key in plan:
                requested_intervals = int(plan[key])
                break
        if requested_intervals is None:
            for key in ("nx", "n_x", "N_x"):
                if key in plan:
                    requested_intervals = int(plan[key]) - 1
                    break

    if requested_intervals is None:
        requested_intervals = 400

    n_intervals = max(20, int(requested_intervals))
    nx = n_intervals + 1
    x = np.linspace(x_min, x_max, nx, dtype=float)
    dx = (x_max - x_min) / n_intervals

    if total_time == 0.0:
        nt = 0
        dt = 0.0
        t = np.array([t0], dtype=float)
    else:
        target_cfl = 0.9
        if abs(c) > 0.0:
            dt_target = target_cfl * dx / abs(c)
        else:
            dt_target = abs(total_time) / 1000.0
        nt = max(2, int(np.ceil(abs(total_time) / dt_target)))
        dt = total_time / nt
        t = np.linspace(t0, tf, nt + 1, dtype=float)

    def _eval_expr(expr, x_val=None, t_val=None):
        if expr is None:
            return 0.0
        if isinstance(expr, (int, float, np.number)):
            return float(expr)

        namespace = {
            "np": np,
            "numpy": np,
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
            "where": np.where,
        }
        namespace.update(params)
        if x_val is not None:
            namespace["x"] = x_val
        if t_val is not None:
            namespace["t"] = t_val
        return eval(str(expr), {"__builtins__": {}}, namespace)

    def _to_shape(value, shape):
        arr = np.asarray(value, dtype=float)
        if arr.shape == ():
            return np.full(shape, float(arr), dtype=float)
        return np.broadcast_to(arr, shape).astype(float, copy=True)

    initial_condition = pde_spec.get("initial_condition", {}) or {}
    displacement_expr = initial_condition.get("displacement", initial_condition.get("u", "0"))
    velocity_expr = initial_condition.get("velocity", initial_condition.get("u_t", "0"))

    u0 = _to_shape(_eval_expr(displacement_expr, x_val=x, t_val=t0), (nx,))
    v0 = _to_shape(_eval_expr(velocity_expr, x_val=x, t_val=t0), (nx,))

    boundary_conditions = pde_spec.get("boundary_conditions", {}) or {}
    bc_values = boundary_conditions.get("values", {}) or {}

    def _coordinate_from_bc_key(key):
        if not isinstance(key, str):
            return None
        left = key.find("(")
        right = key.find(")", left + 1)
        if left < 0 or right < 0:
            return None
        inside = key[left + 1:right]
        first = inside.split(",")[0].strip()
        if not first:
            return None
        try:
            val = _eval_expr(first)
            return float(np.asarray(val, dtype=float))
        except Exception:
            return None

    def _find_dirichlet_expr(side):
        target = x_min if side == "left" else x_max
        for key, val in bc_values.items():
            pos = _coordinate_from_bc_key(key)
            if pos is not None and abs(pos - target) <= 1e-12 * (1.0 + abs(target)):
                return val

        side_words = ("left", "x_min", "xmin") if side == "left" else ("right", "x_max", "xmax")
        for key, val in bc_values.items():
            low = str(key).lower()
            if any(word in low for word in side_words):
                return val

        return "0"

    left_bc_expr = _find_dirichlet_expr("left")
    right_bc_expr = _find_dirichlet_expr("right")

    left_bc = _to_shape(_eval_expr(left_bc_expr, x_val=x_min, t_val=t), (nt + 1,))
    right_bc = _to_shape(_eval_expr(right_bc_expr, x_val=x_max, t_val=t), (nt + 1,))

    source_terms = pde_spec.get("source_terms", {}) or {}
    source_is_empty = False
    if source_terms is None:
        source_is_empty = True
    elif isinstance(source_terms, dict) and len(source_terms) == 0:
        source_is_empty = True
    elif isinstance(source_terms, (list, tuple)) and len(source_terms) == 0:
        source_is_empty = True

    def _source_raw(x_val, t_val):
        if source_is_empty:
            return 0.0
        if isinstance(source_terms, str):
            return _eval_expr(source_terms, x_val=x_val, t_val=t_val)
        if isinstance(source_terms, (int, float, np.number)):
            return float(source_terms)
        total = 0.0
        if isinstance(source_terms, dict):
            for _, val in source_terms.items():
                if val is None:
                    continue
                if isinstance(val, dict):
                    expr = val.get("expression", val.get("value", val.get("expr", None)))
                    if expr is None:
                        continue
                    total = total + _eval_expr(expr, x_val=x_val, t_val=t_val)
                else:
                    total = total + _eval_expr(val, x_val=x_val, t_val=t_val)
        elif isinstance(source_terms, (list, tuple)):
            for val in source_terms:
                total = total + _eval_expr(val, x_val=x_val, t_val=t_val)
        return total

    def _source_values(t_values, x_values):
        tv = np.atleast_1d(np.asarray(t_values, dtype=float))
        xv = np.atleast_1d(np.asarray(x_values, dtype=float))
        if source_is_empty:
            return np.zeros((tv.size, xv.size), dtype=float)
        val = _source_raw(xv[None, :], tv[:, None])
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            return np.full((tv.size, xv.size), float(arr), dtype=float)
        return np.broadcast_to(arr, (tv.size, xv.size)).astype(float, copy=True)

    u = np.empty((nt + 1, nx), dtype=float)
    u[0, :] = u0
    u[0, 0] = left_bc[0]
    u[0, -1] = right_bc[0]

    if nt >= 1:
        lap0 = (u[0, 2:] - 2.0 * u[0, 1:-1] + u[0, :-2]) / (dx * dx)
        src0 = _source_values(np.array([t[0]]), x[1:-1])[0]
        u[1, 1:-1] = (
            u[0, 1:-1]
            + dt * v0[1:-1]
            + 0.5 * dt * dt * (c * c * lap0 + src0)
        )
        u[1, 0] = left_bc[1]
        u[1, -1] = right_bc[1]

    if nt >= 2:
        cfl2 = (c * dt / dx) ** 2
        for n in range(1, nt):
            src = _source_values(np.array([t[n]]), x[1:-1])[0]
            u[n + 1, 1:-1] = (
                2.0 * u[n, 1:-1]
                - u[n - 1, 1:-1]
                + cfl2 * (u[n, 2:] - 2.0 * u[n, 1:-1] + u[n, :-2])
                + dt * dt * src
            )
            u[n + 1, 0] = left_bc[n + 1]
            u[n + 1, -1] = right_bc[n + 1]

    residual = np.zeros_like(u)

    if nt >= 2:
        residual[1:-1, 1:-1] = (
            (u[2:, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / (dt * dt)
            - c * c * (u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2]) / (dx * dx)
        )
        if not source_is_empty:
            residual[1:-1, 1:-1] -= _source_values(t[1:-1], x[1:-1])

        residual[0, 1:-1] = (
            (u[2, 1:-1] - 2.0 * u[1, 1:-1] + u[0, 1:-1]) / (dt * dt)
            - c * c * (u[0, 2:] - 2.0 * u[0, 1:-1] + u[0, :-2]) / (dx * dx)
            - _source_values(np.array([t[0]]), x[1:-1])[0]
        )
        residual[-1, 1:-1] = (
            (u[-1, 1:-1] - 2.0 * u[-2, 1:-1] + u[-3, 1:-1]) / (dt * dt)
            - c * c * (u[-1, 2:] - 2.0 * u[-1, 1:-1] + u[-1, :-2]) / (dx * dx)
            - _source_values(np.array([t[-1]]), x[1:-1])[0]
        )

    residual[:, 0] = u[:, 0] - left_bc
    residual[:, -1] = u[:, -1] - right_bc

    return {
        "u": u,
        "coords": {
            "x": x,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
