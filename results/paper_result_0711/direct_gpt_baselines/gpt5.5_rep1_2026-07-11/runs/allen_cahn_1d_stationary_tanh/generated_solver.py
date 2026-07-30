import numpy as np


def solve_pde(pde_spec, plan):
    def _safe_eval(expr, x=None, t=None, params=None):
        if expr is None:
            return None
        if isinstance(expr, (int, float, np.integer, np.floating)):
            return float(expr)
        params = {} if params is None else dict(params)
        env = {
            "__builtins__": {},
        }
        loc = {
            "np": np,
            "x": x,
            "t": t,
            "pi": np.pi,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "tanh": np.tanh,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "abs": np.abs,
            "minimum": np.minimum,
            "maximum": np.maximum,
        }
        loc.update(params)
        return eval(expr, env, loc)

    def _as_float(val):
        arr = np.asarray(val)
        if arr.shape == ():
            return float(arr)
        return float(arr.ravel()[0])

    def _solve_tridiagonal(a, b, c, d):
        n = b.size
        if n == 0:
            return np.empty(0, dtype=float)
        cp = np.empty(max(n - 1, 0), dtype=float)
        dp = np.empty(n, dtype=float)

        denom = b[0]
        if abs(denom) < 1e-300:
            denom = 1e-300 if denom >= 0 else -1e-300
        if n > 1:
            cp[0] = c[0] / denom
        dp[0] = d[0] / denom

        for i in range(1, n):
            denom = b[i] - a[i - 1] * cp[i - 1]
            if abs(denom) < 1e-300:
                denom = 1e-300 if denom >= 0 else -1e-300
            if i < n - 1:
                cp[i] = c[i] / denom
            dp[i] = (d[i] - a[i - 1] * dp[i - 1]) / denom

        x = np.empty(n, dtype=float)
        x[-1] = dp[-1]
        for i in range(n - 2, -1, -1):
            x[i] = dp[i] - cp[i] * x[i + 1]
        return x

    params = dict(pde_spec.get("parameters", {}))
    eps = float(params.get("eps", 0.05))
    eps2 = eps * eps

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = float(bounds["x"][0]), float(bounds["x"][1])
    else:
        x_min = float(domain.get("x_min", -1.0))
        x_max = float(domain.get("x_max", 1.0))

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))
    if tf < t0:
        raise ValueError("final_time must be greater than or equal to the initial time")

    length = x_max - x_min
    if length <= 0:
        raise ValueError("Invalid spatial domain")

    target_dx = min(length / 400.0, eps / 20.0 if eps > 0 else length / 400.0)
    if target_dx <= 0:
        target_dx = length / 400.0
    n_intervals = int(np.ceil(length / target_dx))
    n_intervals = max(200, n_intervals)
    n_intervals = min(1600, n_intervals)
    x = np.linspace(x_min, x_max, n_intervals + 1)
    dx = x[1] - x[0]
    nx = x.size

    if tf == t0:
        nsteps = 0
        t = np.array([t0], dtype=float)
        dt = 0.0
    else:
        target_dt = min(1.0e-3, max(1.0e-5, 0.04 * max(eps, dx)))
        nsteps = max(1, int(np.ceil((tf - t0) / target_dt)))
        t = np.linspace(t0, tf, nsteps + 1)
        dt = (tf - t0) / nsteps

    bc = pde_spec.get("boundary_conditions", {})
    bc_values = bc.get("values", {})

    left_expr = None
    right_expr = None
    for key, value in bc_values.items():
        k = str(key).replace(" ", "")
        if k.startswith("x="):
            try:
                kval = float(k.split("=", 1)[1])
                if abs(kval - x_min) <= abs(kval - x_max):
                    left_expr = value
                else:
                    right_expr = value
            except Exception:
                pass

    if left_expr is None:
        left_expr = bc_values.get("x=-1", bc_values.get("left", None))
    if right_expr is None:
        right_expr = bc_values.get("x=1", bc_values.get("right", None))

    init_expr = pde_spec.get("initial_condition", None)

    def left_bc(tt):
        if left_expr is None:
            if init_expr is not None:
                return _as_float(_safe_eval(init_expr, x=x_min, t=tt, params=params))
            return 0.0
        return _as_float(_safe_eval(left_expr, x=x_min, t=tt, params=params))

    def right_bc(tt):
        if right_expr is None:
            if init_expr is not None:
                return _as_float(_safe_eval(init_expr, x=x_max, t=tt, params=params))
            return 0.0
        return _as_float(_safe_eval(right_expr, x=x_max, t=tt, params=params))

    u = np.empty((nsteps + 1, nx), dtype=float)

    if init_expr is None:
        u0 = np.zeros_like(x)
    else:
        u0_val = _safe_eval(init_expr, x=x, t=t0, params=params)
        u0 = np.asarray(u0_val, dtype=float)
        if u0.shape == ():
            u0 = np.full_like(x, float(u0))
        else:
            u0 = np.broadcast_to(u0, x.shape).astype(float).copy()

    u0[0] = left_bc(t0)
    u0[-1] = right_bc(t0)
    u[0] = u0

    m = nx - 2
    dx2 = dx * dx

    def nonlinear_F(v, old, left, right, step_dt):
        dxx = np.empty_like(v)
        if v.size == 1:
            dxx[0] = (left - 2.0 * v[0] + right) / dx2
        else:
            dxx[0] = (left - 2.0 * v[0] + v[1]) / dx2
            dxx[1:-1] = (v[:-2] - 2.0 * v[1:-1] + v[2:]) / dx2
            dxx[-1] = (v[-2] - 2.0 * v[-1] + right) / dx2
        return v - step_dt * (eps2 * dxx + v - v ** 3) - old

    if nsteps > 0 and m > 0:
        r = eps2 * dt / dx2
        lower = -r * np.ones(m - 1, dtype=float)
        upper = -r * np.ones(m - 1, dtype=float)

        for n in range(1, nsteps + 1):
            tn = t[n]
            left = left_bc(tn)
            right = right_bc(tn)
            old = u[n - 1, 1:-1].copy()
            v = old.copy()

            for _ in range(25):
                F = nonlinear_F(v, old, left, right, dt)
                normF = np.max(np.abs(F)) if F.size else 0.0
                if normF < 1.0e-12:
                    break

                diag = 1.0 + 2.0 * r - dt * (1.0 - 3.0 * v * v)
                delta = _solve_tridiagonal(lower, diag, upper, -F)

                if np.max(np.abs(delta)) < 1.0e-13 * (1.0 + np.max(np.abs(v))):
                    v = v + delta
                    break

                alpha = 1.0
                accepted = False
                for _ls in range(12):
                    trial = v + alpha * delta
                    F_trial = nonlinear_F(trial, old, left, right, dt)
                    norm_trial = np.max(np.abs(F_trial)) if F_trial.size else 0.0
                    if norm_trial <= (1.0 - 1.0e-4 * alpha) * normF or norm_trial < 1.0e-12:
                        v = trial
                        accepted = True
                        break
                    alpha *= 0.5

                if not accepted:
                    v = v + alpha * delta

            u[n, 0] = left
            u[n, -1] = right
            u[n, 1:-1] = v

    elif nsteps > 0:
        for n in range(1, nsteps + 1):
            u[n, 0] = left_bc(t[n])
            if nx > 1:
                u[n, -1] = right_bc(t[n])

    def rhs_full(row):
        rhs = np.zeros_like(row)
        if row.size > 2:
            dxx = (row[:-2] - 2.0 * row[1:-1] + row[2:]) / dx2
            rhs[1:-1] = eps2 * dxx + row[1:-1] - row[1:-1] ** 3
        return rhs

    residual = np.zeros_like(u)
    if nsteps > 0:
        rhs0 = rhs_full(u[0])
        residual[0, 1:-1] = (u[1, 1:-1] - u[0, 1:-1]) / dt - rhs0[1:-1]

        for n in range(1, nsteps + 1):
            rhsn = rhs_full(u[n])
            residual[n, 1:-1] = (u[n, 1:-1] - u[n - 1, 1:-1]) / dt - rhsn[1:-1]

    for n in range(nsteps + 1):
        residual[n, 0] = u[n, 0] - left_bc(t[n])
        residual[n, -1] = u[n, -1] - right_bc(t[n])

    coords = {"x": x, "t": t}
    return {"u": u, "coords": coords, "t": t, "residual": residual}
