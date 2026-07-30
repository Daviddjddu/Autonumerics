import numpy as np

def solve_pde(pde_spec, plan):
    if plan is None:
        plan = {}

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = float(bounds["x"][0]), float(bounds["x"][1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[1]))

    params = dict(pde_spec.get("parameters", {}))

    def _safe_eval(expr, x=None, t=None):
        if expr is None:
            return 0.0
        if isinstance(expr, (int, float, np.number)):
            return expr
        local = {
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
        local.update(params)
        if x is not None:
            local["x"] = x
        if t is not None:
            local["t"] = t
        return eval(str(expr), {"__builtins__": {}}, local)

    c = float(_safe_eval(params.get("c", 1.0)))
    c_abs = abs(c)

    nx = int(plan.get("nx", plan.get("num_x", 401)))
    nx = max(nx, 5)

    x = np.linspace(x_min, x_max, nx)
    dx = (x_max - x_min) / (nx - 1)

    target_cfl = float(plan.get("cfl", 0.5))
    target_cfl = min(max(target_cfl, 0.05), 0.9)

    if c_abs > 0.0:
        nt = int(np.ceil((tf - t0) * c_abs / (target_cfl * dx)))
    else:
        nt = int(plan.get("nt", 1000))
    nt = max(nt, 1)

    dt = (tf - t0) / nt
    t = np.linspace(t0, tf, nt + 1)
    t[-1] = tf

    r = c * dt / dx
    r2 = r * r

    ic = pde_spec.get("initial_condition", {})
    displacement_expr = ic.get("displacement", ic.get("u", "0"))
    velocity_expr = ic.get("velocity", ic.get("u_t", "0"))

    def _as_array(value, shape):
        arr = np.asarray(value, dtype=float)
        if arr.shape == ():
            return np.full(shape, float(arr), dtype=float)
        return np.broadcast_to(arr, shape).astype(float).copy()

    u0 = _as_array(_safe_eval(displacement_expr, x=x, t=t0), x.shape)
    v0 = _as_array(_safe_eval(velocity_expr, x=x, t=t0), x.shape)

    bc = pde_spec.get("boundary_conditions", {})
    bc_type = str(bc.get("type", "")).lower()
    bc_values = bc.get("values", {}) or {}

    left_bc_expr = None
    right_bc_expr = None

    if "dirichlet" in bc_type:
        for key, val in bc_values.items():
            key_s = str(key).replace(" ", "")
            loc = None
            if "(" in key_s and ")" in key_s:
                inside = key_s[key_s.find("(") + 1:key_s.find(")")]
                first_arg = inside.split(",")[0]
                try:
                    loc = float(_safe_eval(first_arg, x=0.0, t=0.0))
                except Exception:
                    loc = None
            if loc is not None:
                if abs(loc - x_min) <= 1e-10 * max(1.0, abs(x_max - x_min)):
                    left_bc_expr = val
                elif abs(loc - x_max) <= 1e-10 * max(1.0, abs(x_max - x_min)):
                    right_bc_expr = val

    if left_bc_expr is None and "dirichlet" in bc_type:
        left_bc_expr = 0.0
    if right_bc_expr is None and "dirichlet" in bc_type:
        right_bc_expr = 0.0

    def _bc_scalar(expr, xb, tt):
        val = _safe_eval(expr, x=xb, t=tt)
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            return float(arr)
        return float(arr.reshape(-1)[0])

    def _apply_dirichlet(arr, tt):
        if "dirichlet" in bc_type:
            arr[0] = _bc_scalar(left_bc_expr, x_min, tt)
            arr[-1] = _bc_scalar(right_bc_expr, x_max, tt)

    source_terms = pde_spec.get("source_terms", {}) or {}
    source_expr = None
    if isinstance(source_terms, dict) and len(source_terms) > 0:
        for k in ("source", "forcing", "f", "rhs"):
            if k in source_terms:
                source_expr = source_terms[k]
                break
        if source_expr is None:
            source_expr = next(iter(source_terms.values()))

    def _source_array(tt):
        if source_expr is None:
            return np.zeros_like(x)
        return _as_array(_safe_eval(source_expr, x=x, t=tt), x.shape)

    u = np.zeros((nt + 1, nx), dtype=float)
    u[0, :] = u0
    _apply_dirichlet(u[0, :], t[0])

    if nt >= 1:
        f0 = _source_array(t[0])
        u[1, 1:-1] = (
            u[0, 1:-1]
            + dt * v0[1:-1]
            + 0.5 * r2 * (u[0, 2:] - 2.0 * u[0, 1:-1] + u[0, :-2])
            + 0.5 * dt * dt * f0[1:-1]
        )
        _apply_dirichlet(u[1, :], t[1])

    for n in range(1, nt):
        fn = _source_array(t[n])
        u[n + 1, 1:-1] = (
            2.0 * u[n, 1:-1]
            - u[n - 1, 1:-1]
            + r2 * (u[n, 2:] - 2.0 * u[n, 1:-1] + u[n, :-2])
            + dt * dt * fn[1:-1]
        )
        _apply_dirichlet(u[n + 1, :], t[n + 1])

    residual = np.zeros_like(u)

    if nt >= 2:
        for n in range(1, nt):
            fn = _source_array(t[n])
            utt = (u[n + 1, 1:-1] - 2.0 * u[n, 1:-1] + u[n - 1, 1:-1]) / (dt * dt)
            uxx = (u[n, 2:] - 2.0 * u[n, 1:-1] + u[n, :-2]) / (dx * dx)
            residual[n, 1:-1] = utt - c * c * uxx - fn[1:-1]

    if "dirichlet" in bc_type:
        for n in range(nt + 1):
            residual[n, 0] = u[n, 0] - _bc_scalar(left_bc_expr, x_min, t[n])
            residual[n, -1] = u[n, -1] - _bc_scalar(right_bc_expr, x_max, t[n])

    return {
        "u": u,
        "coords": {
            "x": x,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
