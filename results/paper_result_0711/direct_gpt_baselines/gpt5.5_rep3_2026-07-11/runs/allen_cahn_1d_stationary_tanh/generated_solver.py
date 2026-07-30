import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only finite-difference solver for the 1D Allen-Cahn equation

        u_t = eps^2 u_xx + u - u^3

    with Dirichlet boundary conditions.

    Returns
    -------
    dict with:
        "u"        : array, shape (nt, nx)
        "coords"   : {"x": x, "t": t}
        "t"        : t
        "residual" : array, shape (nt, nx)
    """

    def _get_param(name, default=None):
        return pde_spec.get("parameters", {}).get(name, default)

    def _safe_eval(expr, local_vars):
        allowed = {
            "np": np,
            "sqrt": np.sqrt,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "tanh": np.tanh,
            "exp": np.exp,
            "log": np.log,
            "pi": np.pi,
            "abs": np.abs,
            "minimum": np.minimum,
            "maximum": np.maximum,
        }
        allowed.update(local_vars)
        return eval(expr, {"__builtins__": {}}, allowed)

    def _as_float(v, local_vars):
        if isinstance(v, str):
            return float(np.asarray(_safe_eval(v, local_vars)))
        return float(v)

    def _thomas_solve(a, b, c, d):
        """
        Solve tridiagonal system with lower diag a, main diag b, upper diag c.
        a, c have length n-1, b and d have length n.
        """
        n = len(b)
        if n == 0:
            return np.empty(0, dtype=float)
        cp = np.empty(n - 1, dtype=float)
        dp = np.empty(n, dtype=float)
        bp0 = b[0]
        if n > 1:
            cp[0] = c[0] / bp0
        dp[0] = d[0] / bp0

        for i in range(1, n):
            denom = b[i] - a[i - 1] * cp[i - 1]
            if i < n - 1:
                cp[i] = c[i] / denom
            dp[i] = (d[i] - a[i - 1] * dp[i - 1]) / denom

        x = np.empty(n, dtype=float)
        x[-1] = dp[-1]
        for i in range(n - 2, -1, -1):
            x[i] = dp[i] - cp[i] * x[i + 1]
        return x

    eps = float(_get_param("eps", 0.05))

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

    length = x_max - x_min

    # Grid choice: fine enough to resolve the Allen-Cahn interface of width O(eps).
    # Keep the implementation lightweight and robust.
    points_per_eps = 8.0
    dx_target = eps / points_per_eps if eps > 0 else length / 400.0
    nx = int(np.ceil(length / dx_target)) + 1
    nx = max(nx, 201)
    nx = min(nx, 1201)

    x = np.linspace(x_min, x_max, nx)
    dx = x[1] - x[0]

    # Stable IMEX time step:
    # diffusion is backward Euler, reaction is explicit.
    # Reaction derivative can be as large as about 1 near u=0; dt below is conservative.
    if tf > t0:
        dt_target = min(1.0e-3, 0.2 * dx / max(eps, 1.0e-14), 0.05)
        nt_steps = max(1, int(np.ceil((tf - t0) / dt_target)))
    else:
        nt_steps = 0

    t = np.linspace(t0, tf, nt_steps + 1)
    dt = (tf - t0) / nt_steps if nt_steps > 0 else 0.0

    local_vars = {"x": x, "t": t0, "eps": eps}

    ic_expr = pde_spec.get("initial_condition", "0.0")
    if isinstance(ic_expr, str):
        u0 = np.asarray(_safe_eval(ic_expr, local_vars), dtype=float)
        if u0.shape == ():
            u0 = np.full(nx, float(u0))
    else:
        u0 = np.asarray(ic_expr, dtype=float)
        if u0.shape == ():
            u0 = np.full(nx, float(u0))

    if u0.shape[0] != nx:
        u0 = np.interp(x, np.linspace(x_min, x_max, len(u0)), u0)

    bc = pde_spec.get("boundary_conditions", {})
    bc_values = bc.get("values", {})

    left_expr = bc_values.get("x=-1", bc_values.get("x=x_min", bc_values.get("left", None)))
    right_expr = bc_values.get("x=1", bc_values.get("x=x_max", bc_values.get("right", None)))

    if left_expr is None:
        left_val = float(u0[0])
    else:
        left_val = _as_float(left_expr, {"x": x_min, "t": t0, "eps": eps})

    if right_expr is None:
        right_val = float(u0[-1])
    else:
        right_val = _as_float(right_expr, {"x": x_max, "t": t0, "eps": eps})

    u = np.empty((nt_steps + 1, nx), dtype=float)
    u[0] = u0
    u[0, 0] = left_val
    u[0, -1] = right_val

    nint = nx - 2

    if nt_steps > 0 and nint > 0:
        r = dt * eps * eps / (dx * dx)

        lower = -r * np.ones(nint - 1, dtype=float)
        diag = (1.0 + 2.0 * r) * np.ones(nint, dtype=float)
        upper = -r * np.ones(nint - 1, dtype=float)

        for n in range(nt_steps):
            tn1 = t[n + 1]

            if left_expr is None:
                gL = left_val
            else:
                gL = _as_float(left_expr, {"x": x_min, "t": tn1, "eps": eps})

            if right_expr is None:
                gR = right_val
            else:
                gR = _as_float(right_expr, {"x": x_max, "t": tn1, "eps": eps})

            un = u[n]
            interior = un[1:-1]

            rhs = interior + dt * (interior - interior ** 3)

            rhs[0] += r * gL
            rhs[-1] += r * gR

            sol = _thomas_solve(lower, diag, upper, rhs)

            u[n + 1, 0] = gL
            u[n + 1, 1:-1] = sol
            u[n + 1, -1] = gR

            # Mild clipping prevents explicit reaction overshoots from ever
            # causing numerical overflow, without changing normal solutions.
            np.clip(u[n + 1], -5.0, 5.0, out=u[n + 1])

    residual = np.zeros_like(u)

    if nt_steps == 0:
        ut = np.zeros_like(u)
    else:
        ut = np.empty_like(u)
        if nt_steps == 1:
            ut[0] = (u[1] - u[0]) / dt
            ut[1] = (u[1] - u[0]) / dt
        else:
            ut[0] = (u[1] - u[0]) / (t[1] - t[0])
            ut[-1] = (u[-1] - u[-2]) / (t[-1] - t[-2])
            denom = (t[2:] - t[:-2])[:, None]
            ut[1:-1] = (u[2:] - u[:-2]) / denom

    uxx = np.zeros_like(u)
    if nx >= 3:
        uxx[:, 1:-1] = (u[:, 2:] - 2.0 * u[:, 1:-1] + u[:, :-2]) / (dx * dx)

        # One-sided second-order approximations at boundaries when possible.
        if nx >= 4:
            uxx[:, 0] = (2.0 * u[:, 0] - 5.0 * u[:, 1] + 4.0 * u[:, 2] - u[:, 3]) / (dx * dx)
            uxx[:, -1] = (2.0 * u[:, -1] - 5.0 * u[:, -2] + 4.0 * u[:, -3] - u[:, -4]) / (dx * dx)
        else:
            uxx[:, 0] = uxx[:, 1]
            uxx[:, -1] = uxx[:, -2]

    residual[:, :] = ut - eps * eps * uxx - u + u ** 3

    # At Dirichlet boundaries, report the boundary-condition residual.
    for k, tk in enumerate(t):
        if left_expr is None:
            gL = left_val
        else:
            gL = _as_float(left_expr, {"x": x_min, "t": tk, "eps": eps})

        if right_expr is None:
            gR = right_val
        else:
            gR = _as_float(right_expr, {"x": x_max, "t": tk, "eps": eps})

        residual[k, 0] = u[k, 0] - gL
        residual[k, -1] = u[k, -1] - gR

    return {
        "u": u,
        "coords": {
            "x": x,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
