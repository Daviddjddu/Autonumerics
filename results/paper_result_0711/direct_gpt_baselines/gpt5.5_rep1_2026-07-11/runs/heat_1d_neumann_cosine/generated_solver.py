import numpy as np


def solve_pde(pde_spec, plan=None):
    """
    NumPy-only finite-difference solver for the supplied 1D heat equation with
    homogeneous Neumann boundary conditions.

    Returns:
        {
            "u": ndarray of shape (nt+1, nx),
            "coords": {"x": x, "t": t},
            "t": t,
            "residual": ndarray of shape (nt+1, nx)
        }
    """
    if pde_spec is None:
        raise ValueError("pde_spec must be provided")

    params = pde_spec.get("parameters", {})
    alpha = float(params.get("alpha", 1.0))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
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

    if tf < t0:
        raise ValueError("final time must be >= initial time")

    length = x_max - x_min
    if length <= 0:
        raise ValueError("Invalid spatial domain")

    # Resolution chosen conservatively for this smooth 1D heat problem.
    nx = 201
    dx = length / (nx - 1)
    x = np.linspace(x_min, x_max, nx)

    if tf == t0:
        nt = 0
        t = np.array([t0], dtype=float)
        dt = 0.0
    else:
        # Crank-Nicolson is unconditionally stable; this step size gives a
        # reasonably accurate evolution and ends exactly at final time.
        target_dt = min(5.0e-4, (tf - t0) / 200.0)
        nt = max(1, int(np.ceil((tf - t0) / target_dt)))
        t = np.linspace(t0, tf, nt + 1)
        dt = (tf - t0) / nt

    def _safe_eval(expr, local_vars):
        env = {
            "np": np,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "pi": np.pi,
            "abs": np.abs,
            "minimum": np.minimum,
            "maximum": np.maximum,
            "where": np.where,
            "alpha": alpha,
        }
        env.update(params)
        env.update(local_vars)
        return eval(expr, {"__builtins__": {}}, env)

    ic_expr = pde_spec.get("initial_condition", "0.0")
    u0 = _safe_eval(ic_expr, {"x": x, "t": t0})
    if np.isscalar(u0):
        u0 = np.full(nx, float(u0), dtype=float)
    else:
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (nx,):
            u0 = np.broadcast_to(u0, (nx,)).astype(float).copy()

    u = np.zeros((nt + 1, nx), dtype=float)
    u[0, :] = u0

    def apply_laplacian_neumann(v):
        lap = np.empty_like(v)
        inv_dx2 = 1.0 / (dx * dx)

        lap[1:-1] = (v[:-2] - 2.0 * v[1:-1] + v[2:]) * inv_dx2

        # Homogeneous Neumann via reflected ghost cells:
        # u[-1] = u[1], u[nx] = u[nx-2].
        lap[0] = 2.0 * (v[1] - v[0]) * inv_dx2
        lap[-1] = 2.0 * (v[-2] - v[-1]) * inv_dx2
        return lap

    source_terms = pde_spec.get("source_terms", {}) or {}

    def source_value(x_arr, time_value):
        if not source_terms:
            return np.zeros_like(x_arr, dtype=float)

        expr = None
        for key in ("source", "forcing", "f", "rhs"):
            if key in source_terms:
                expr = source_terms[key]
                break

        if expr is None:
            return np.zeros_like(x_arr, dtype=float)

        val = _safe_eval(str(expr), {"x": x_arr, "t": time_value})
        if np.isscalar(val):
            return np.full_like(x_arr, float(val), dtype=float)
        return np.asarray(val, dtype=float)

    def solve_tridiagonal(lower, diag, upper, rhs):
        n = diag.size
        c = upper.astype(float).copy()
        d = diag.astype(float).copy()
        b = rhs.astype(float).copy()

        for i in range(1, n):
            m = lower[i - 1] / d[i - 1]
            d[i] -= m * c[i - 1]
            b[i] -= m * b[i - 1]

        sol = np.empty(n, dtype=float)
        sol[-1] = b[-1] / d[-1]
        for i in range(n - 2, -1, -1):
            sol[i] = (b[i] - c[i] * sol[i + 1]) / d[i]
        return sol

    if nt > 0:
        theta = 0.5
        r = alpha * dt / (dx * dx)

        lower_A = np.full(nx - 1, -theta * r, dtype=float)
        upper_A = np.full(nx - 1, -theta * r, dtype=float)
        diag_A = np.full(nx, 1.0 + 2.0 * theta * r, dtype=float)

        # Boundary rows use doubled off-diagonal contribution from ghost reflection.
        upper_A[0] = -2.0 * theta * r
        lower_A[-1] = -2.0 * theta * r

        for n in range(nt):
            un = u[n]

            lap_un = apply_laplacian_neumann(un)
            tn = t[n]
            tnp1 = t[n + 1]
            tm = 0.5 * (tn + tnp1)

            # Crank-Nicolson source handling; source is zero for the supplied case.
            src_mid = source_value(x, tm)

            rhs = un + dt * (1.0 - theta) * alpha * lap_un + dt * src_mid

            u[n + 1] = solve_tridiagonal(lower_A, diag_A, upper_A, rhs)

            # Enforce the homogeneous Neumann condition weakly through the stencil;
            # no separate value overwrite is needed.

    residual = np.zeros_like(u)

    if nt > 0:
        theta = 0.5
        for n in range(nt):
            lap_old = apply_laplacian_neumann(u[n])
            lap_new = apply_laplacian_neumann(u[n + 1])
            tm = 0.5 * (t[n] + t[n + 1])
            src_mid = source_value(x, tm)

            step_res = (
                (u[n + 1] - u[n]) / dt
                - alpha * ((1.0 - theta) * lap_old + theta * lap_new)
                - src_mid
            )
            residual[n + 1] = step_res

        residual[0] = u[0] - u0
    else:
        residual[0] = u[0] - u0

    return {
        "u": u,
        "coords": {
            "x": x,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
