import numpy as np

def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {}) or {}
    alpha = float(params.get("alpha", 1.0))

    domain = pde_spec.get("domain", {}) or {}
    bounds = domain.get("bounds", {}) or {}
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    else:
        x_min = domain.get("x_min", 0.0)
        x_max = domain.get("x_max", 1.0)
    x_min = float(x_min)
    x_max = float(x_max)

    if "t_span" in pde_spec:
        t0, tf = pde_spec["t_span"]
    else:
        t0 = 0.0
        tf = pde_spec.get("final_time", 1.0)
    t0 = float(t0)
    tf = float(pde_spec.get("final_time", tf))

    nx = int((plan or {}).get("nx", 257))
    nx = max(nx, 5)
    x = np.linspace(x_min, x_max, nx)
    dx = (x_max - x_min) / (nx - 1)

    target_dt = float((plan or {}).get("dt", 5.0e-4))
    nt = int((plan or {}).get("nt", max(1, int(np.ceil((tf - t0) / target_dt)))))
    nt = max(nt, 1)
    t = np.linspace(t0, tf, nt + 1)
    dt = (tf - t0) / nt

    theta = 0.5

    def _safe_eval(expr, x_values, t_value=None):
        local = {"np": np, "x": x_values, "t": t_value}
        local.update(params)
        val = eval(expr, {"__builtins__": {}}, local)
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            arr = np.full_like(x_values, float(arr), dtype=float)
        return arr.astype(float, copy=False)

    ic_expr = pde_spec.get("initial_condition", "0.0")
    u0 = _safe_eval(ic_expr, x, t0)

    source_terms = pde_spec.get("source_terms", {}) or {}

    def _source_at(t_value):
        if not source_terms:
            return np.zeros_like(x)

        if isinstance(source_terms, str):
            return _safe_eval(source_terms, x, t_value)

        total = np.zeros_like(x)
        if isinstance(source_terms, dict):
            for key, val in source_terms.items():
                if val is None:
                    continue
                if isinstance(val, str):
                    total += _safe_eval(val, x, t_value)
                elif np.isscalar(val):
                    total += float(val)
        elif isinstance(source_terms, (list, tuple)):
            for val in source_terms:
                if isinstance(val, str):
                    total += _safe_eval(val, x, t_value)
                elif np.isscalar(val):
                    total += float(val)
        return total

    def _lap_neumann(v):
        lap = np.empty_like(v)
        inv_dx2 = 1.0 / (dx * dx)
        lap[1:-1] = (v[:-2] - 2.0 * v[1:-1] + v[2:]) * inv_dx2
        lap[0] = 2.0 * (v[1] - v[0]) * inv_dx2
        lap[-1] = 2.0 * (v[-2] - v[-1]) * inv_dx2
        return lap

    def _solve_tridiagonal(lower, diag, upper, rhs):
        n = diag.size
        a = lower.copy()
        b = diag.copy()
        c = upper.copy()
        d = rhs.copy()

        for i in range(1, n):
            m = a[i - 1] / b[i - 1]
            b[i] -= m * c[i - 1]
            d[i] -= m * d[i - 1]

        sol = np.empty_like(d)
        sol[-1] = d[-1] / b[-1]
        for i in range(n - 2, -1, -1):
            sol[i] = (d[i] - c[i] * sol[i + 1]) / b[i]
        return sol

    gamma = theta * alpha * dt / (dx * dx)
    beta = (1.0 - theta) * alpha * dt / (dx * dx)

    lower = np.full(nx - 1, -gamma, dtype=float)
    diag = np.full(nx, 1.0 + 2.0 * gamma, dtype=float)
    upper = np.full(nx - 1, -gamma, dtype=float)
    upper[0] = -2.0 * gamma
    lower[-1] = -2.0 * gamma

    def _apply_B(v):
        out = np.empty_like(v)
        out[1:-1] = (1.0 - 2.0 * beta) * v[1:-1] + beta * (v[:-2] + v[2:])
        out[0] = (1.0 - 2.0 * beta) * v[0] + 2.0 * beta * v[1]
        out[-1] = (1.0 - 2.0 * beta) * v[-1] + 2.0 * beta * v[-2]
        return out

    u = np.empty((nt + 1, nx), dtype=float)
    u[0] = u0

    for n in range(nt):
        f_n = _source_at(t[n])
        f_np1 = _source_at(t[n + 1])
        rhs = _apply_B(u[n]) + dt * ((1.0 - theta) * f_n + theta * f_np1)
        u[n + 1] = _solve_tridiagonal(lower, diag, upper, rhs)

    residual = np.zeros_like(u)
    for n in range(nt):
        f_avg = (1.0 - theta) * _source_at(t[n]) + theta * _source_at(t[n + 1])
        lap_avg = (1.0 - theta) * _lap_neumann(u[n]) + theta * _lap_neumann(u[n + 1])
        residual[n + 1] = (u[n + 1] - u[n]) / dt - alpha * lap_avg - f_avg
    if nt >= 1:
        residual[0] = residual[1]

    coords = {"x": x, "t": t}
    return {"u": u, "coords": coords, "t": t, "residual": residual}
