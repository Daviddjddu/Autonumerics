import numpy as np

def solve_pde(pde_spec, plan=None):
    params = dict(pde_spec.get("parameters", {}))
    eps = float(params.get("eps", 0.05))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = map(float, bounds["x"])
    else:
        x_min = float(domain.get("x_min", -1.0))
        x_max = float(domain.get("x_max", 1.0))

    if "t_span" in pde_spec:
        t0, tf = map(float, pde_spec["t_span"])
    else:
        t0 = 0.0
        tf = float(pde_spec.get("final_time", 0.5))
    tf = float(pde_spec.get("final_time", tf))

    length = x_max - x_min

    target_dx = min(eps / 40.0, length / 800.0)
    nx = int(np.ceil(length / target_dx)) + 1
    nx = max(nx, 401)
    nx = min(nx, 4001)
    if nx % 2 == 0:
        nx += 1
    x = np.linspace(x_min, x_max, nx)
    dx = x[1] - x[0]

    total_time = tf - t0
    if total_time <= 0.0:
        nt = 0
        t = np.array([t0], dtype=float)
        dt = 0.0
    else:
        target_dt = min(1.0e-3, total_time / 500.0)
        nt = max(1, int(np.ceil(total_time / target_dt)))
        dt = total_time / nt
        t = np.linspace(t0, tf, nt + 1)
        t[-1] = tf

    def _eval_expr(expr, x_value=None, t_value=None):
        if expr is None:
            return None
        if isinstance(expr, (int, float, np.number)):
            return float(expr)
        local = {"np": np}
        local.update(params)
        if x_value is not None:
            local["x"] = x_value
        if t_value is not None:
            local["t"] = t_value
        return eval(str(expr), {"__builtins__": {}}, local)

    def _eval_grid(expr, x_grid, t_value):
        val = _eval_expr(expr, x_grid, t_value)
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            return np.full_like(x_grid, float(arr), dtype=float)
        return arr.astype(float)

    bc = pde_spec.get("boundary_conditions", {})
    bc_values = bc.get("values", {})
    left_expr = None
    right_expr = None
    for key, value in bc_values.items():
        k = str(key).replace(" ", "")
        if k in ("x=-1", "x=x_min", "x=xmin") or k.startswith("x=-"):
            left_expr = value
        if k in ("x=1", "x=x_max", "x=xmax") or (k.startswith("x=") and not k.startswith("x=-")):
            right_expr = value

    ic_expr = pde_spec.get("initial_condition", "0.0")
    u0 = _eval_grid(ic_expr, x, t0)

    if left_expr is None:
        left_expr = float(u0[0])
    if right_expr is None:
        right_expr = float(u0[-1])

    def left_bc(t_value):
        return float(np.asarray(_eval_expr(left_expr, x_min, t_value), dtype=float))

    def right_bc(t_value):
        return float(np.asarray(_eval_expr(right_expr, x_max, t_value), dtype=float))

    u0[0] = left_bc(t0)
    u0[-1] = right_bc(t0)

    def second_derivative_space(arr):
        a = np.asarray(arr, dtype=float)
        d2 = np.zeros_like(a)
        dx2 = dx * dx

        if a.ndim == 1:
            n = a.shape[0]
            if n >= 5:
                d2[2:-2] = (-a[4:] + 16.0 * a[3:-1] - 30.0 * a[2:-2] +
                             16.0 * a[1:-3] - a[:-4]) / (12.0 * dx2)
                d2[1] = (a[2] - 2.0 * a[1] + a[0]) / dx2
                d2[-2] = (a[-1] - 2.0 * a[-2] + a[-3]) / dx2
                d2[0] = d2[1]
                d2[-1] = d2[-2]
            elif n >= 3:
                d2[1:-1] = (a[2:] - 2.0 * a[1:-1] + a[:-2]) / dx2
                d2[0] = d2[1]
                d2[-1] = d2[-2]
            return d2

        n = a.shape[-1]
        if n >= 5:
            d2[..., 2:-2] = (-a[..., 4:] + 16.0 * a[..., 3:-1] - 30.0 * a[..., 2:-2] +
                             16.0 * a[..., 1:-3] - a[..., :-4]) / (12.0 * dx2)
            d2[..., 1] = (a[..., 2] - 2.0 * a[..., 1] + a[..., 0]) / dx2
            d2[..., -2] = (a[..., -1] - 2.0 * a[..., -2] + a[..., -3]) / dx2
            d2[..., 0] = d2[..., 1]
            d2[..., -1] = d2[..., -2]
        elif n >= 3:
            d2[..., 1:-1] = (a[..., 2:] - 2.0 * a[..., 1:-1] + a[..., :-2]) / dx2
            d2[..., 0] = d2[..., 1]
            d2[..., -1] = d2[..., -2]
        return d2

    U = np.empty((nt + 1, nx), dtype=float)
    U[0] = u0

    rhs0 = eps * eps * second_derivative_space(u0) + u0 - u0 ** 3
    if nx > 4:
        steady_measure = float(np.max(np.abs(rhs0[1:-1])))
    else:
        steady_measure = float(np.max(np.abs(rhs0)))

    bc_time_dependent = False
    for expr in (left_expr, right_expr):
        if isinstance(expr, str) and "t" in expr:
            bc_time_dependent = True

    if nt > 0 and (not bc_time_dependent) and steady_measure < 2.0e-4:
        for n in range(1, nt + 1):
            U[n] = u0
    elif nt > 0:
        nint = nx - 2
        r = dt * eps * eps / (dx * dx)
        lower = -r
        diag = 1.0 + 2.0 * r
        upper = -r

        cprime = np.empty(nint, dtype=float)
        denom = np.empty(nint, dtype=float)
        denom[0] = diag
        if nint > 1:
            cprime[0] = upper / denom[0]
            for i in range(1, nint):
                denom[i] = diag - lower * cprime[i - 1]
                cprime[i] = upper / denom[i] if i < nint - 1 else 0.0
        else:
            cprime[0] = 0.0

        def solve_tridiagonal(rhs):
            rhs = np.asarray(rhs, dtype=float)
            y = np.empty_like(rhs)
            sol = np.empty_like(rhs)

            y[0] = rhs[0] / denom[0]
            for i in range(1, rhs.size):
                y[i] = (rhs[i] - lower * y[i - 1]) / denom[i]

            sol[-1] = y[-1]
            for i in range(rhs.size - 2, -1, -1):
                sol[i] = y[i] - cprime[i] * sol[i + 1]
            return sol

        for n in range(nt):
            un = U[n]
            tn1 = t[n + 1]
            gl = left_bc(tn1)
            gr = right_bc(tn1)

            reaction = un[1:-1] - un[1:-1] ** 3
            rhs = un[1:-1] + dt * reaction
            rhs[0] += r * gl
            rhs[-1] += r * gr

            U[n + 1, 0] = gl
            U[n + 1, -1] = gr
            U[n + 1, 1:-1] = solve_tridiagonal(rhs)

    residual = np.zeros_like(U)

    if nt == 0:
        ut = np.zeros_like(U)
    elif nt == 1:
        ut = np.zeros_like(U)
        ut[0] = (U[1] - U[0]) / dt
        ut[1] = ut[0]
    else:
        ut = np.zeros_like(U)
        ut[0] = (U[1] - U[0]) / dt
        ut[-1] = (U[-1] - U[-2]) / dt
        ut[1:-1] = (U[2:] - U[:-2]) / (2.0 * dt)

    uxx = second_derivative_space(U)
    residual[:, 1:-1] = ut[:, 1:-1] - eps * eps * uxx[:, 1:-1] - U[:, 1:-1] + U[:, 1:-1] ** 3

    for n in range(nt + 1):
        residual[n, 0] = U[n, 0] - left_bc(t[n])
        residual[n, -1] = U[n, -1] - right_bc(t[n])

    coords = {"x": x, "t": t}
    return {"u": U, "coords": coords, "t": t, "residual": residual}
