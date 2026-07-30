import numpy as np

def solve_pde(pde_spec, plan):
    def _get_float(dct, key, default):
        try:
            return float(dct.get(key, default))
        except Exception:
            return float(default)

    def _eval_initial_condition(expr, x):
        if expr is None:
            return np.zeros_like(x, dtype=float)
        if not isinstance(expr, str):
            arr = np.asarray(expr, dtype=float)
            if arr.shape == x.shape:
                return arr.copy()
            if arr.size == 1:
                return np.full_like(x, float(arr.ravel()[0]), dtype=float)
            return np.interp(x, np.linspace(x[0], x[-1], arr.size), arr.ravel())

        namespace = {
            "np": np,
            "x": x,
            "pi": np.pi,
            "sin": np.sin,
            "cos": np.cos,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "tan": np.tan,
            "tanh": np.tanh,
            "abs": np.abs,
            "minimum": np.minimum,
            "maximum": np.maximum,
        }
        val = eval(expr, {"__builtins__": {}}, namespace)
        val = np.asarray(val, dtype=float)
        if val.shape == ():
            val = np.full_like(x, float(val), dtype=float)
        return val.astype(float, copy=True)

    def _precompute_tridiagonal(lower, diag, upper):
        n = diag.size
        cprime = np.zeros(max(n - 1, 0), dtype=float)
        denom = np.zeros(n, dtype=float)

        denom[0] = diag[0]
        if n > 1:
            cprime[0] = upper[0] / denom[0]
            for i in range(1, n - 1):
                denom[i] = diag[i] - lower[i - 1] * cprime[i - 1]
                cprime[i] = upper[i] / denom[i]
            denom[n - 1] = diag[n - 1] - lower[n - 2] * cprime[n - 2]
        return cprime, denom

    def _solve_tridiagonal_precomputed(lower, cprime, denom, rhs):
        n = rhs.size
        y = np.empty(n, dtype=float)
        xsol = np.empty(n, dtype=float)

        y[0] = rhs[0] / denom[0]
        for i in range(1, n):
            y[i] = (rhs[i] - lower[i - 1] * y[i - 1]) / denom[i]

        xsol[n - 1] = y[n - 1]
        for i in range(n - 2, -1, -1):
            xsol[i] = y[i] - cprime[i] * xsol[i + 1]
        return xsol

    params = pde_spec.get("parameters", {}) if isinstance(pde_spec, dict) else {}
    alpha = _get_float(params, "alpha", 0.1)

    domain = pde_spec.get("domain", {}) if isinstance(pde_spec, dict) else {}
    bounds = domain.get("bounds", {}) if isinstance(domain, dict) else {}
    xb = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    x_min = float(xb[0])
    x_max = float(xb[1])

    if "t_span" in pde_spec:
        t0 = float(pde_spec["t_span"][0])
        tf = float(pde_spec["t_span"][1])
    else:
        t0 = 0.0
        tf = float(pde_spec.get("final_time", 0.2))
    tf = float(pde_spec.get("final_time", tf))

    length = x_max - x_min
    nx = 201
    if length <= 0.0:
        raise ValueError("Invalid spatial domain: x_max must exceed x_min.")

    x = np.linspace(x_min, x_max, nx)
    dx = x[1] - x[0]

    # Crank-Nicolson in time.  The step count is chosen so the final time is
    # represented exactly by construction while keeping a modest diffusion number.
    duration = tf - t0
    if duration < 0.0:
        raise ValueError("Invalid time interval: final time precedes initial time.")
    if duration == 0.0:
        nt = 0
        t = np.array([t0], dtype=float)
        u = _eval_initial_condition(pde_spec.get("initial_condition", None), x)[None, :]
    else:
        target_dt = min(1.0e-4, max(duration / 2000.0, 1.0e-8))
        nt = int(np.ceil(duration / target_dt))
        nt = max(nt, 1)
        t = np.linspace(t0, tf, nt + 1)
        t[-1] = tf
        dt = duration / nt

        u = np.empty((nt + 1, nx), dtype=float)
        u[0, :] = _eval_initial_condition(pde_spec.get("initial_condition", None), x)

        lam = alpha * dt / (dx * dx)

        # Discrete Neumann Laplacian using even ghost reflection:
        # u_xx(0) ~= 2*(u_1-u_0)/dx^2, u_xx(L) ~= 2*(u_{N-2}-u_{N-1})/dx^2.
        lower = np.full(nx - 1, -0.5 * lam, dtype=float)
        upper = np.full(nx - 1, -0.5 * lam, dtype=float)
        diag = np.full(nx, 1.0 + lam, dtype=float)
        if nx > 1:
            upper[0] = -lam
            lower[-1] = -lam

        cprime, denom = _precompute_tridiagonal(lower, diag, upper)

        rhs = np.empty(nx, dtype=float)
        for n in range(nt):
            un = u[n, :]

            rhs[0] = (1.0 - lam) * un[0] + lam * un[1]
            rhs[1:-1] = (
                0.5 * lam * un[:-2]
                + (1.0 - lam) * un[1:-1]
                + 0.5 * lam * un[2:]
            )
            rhs[-1] = lam * un[-2] + (1.0 - lam) * un[-1]

            u[n + 1, :] = _solve_tridiagonal_precomputed(lower, cprime, denom, rhs)

    residual = np.zeros_like(u)
    if u.shape[0] == 1:
        uxx = np.zeros_like(u[0])
        uxx[0] = 2.0 * (u[0, 1] - u[0, 0]) / (dx * dx)
        uxx[1:-1] = (u[0, :-2] - 2.0 * u[0, 1:-1] + u[0, 2:]) / (dx * dx)
        uxx[-1] = 2.0 * (u[0, -2] - u[0, -1]) / (dx * dx)
        residual[0, :] = -alpha * uxx
    else:
        dt = (tf - t0) / nt

        uxx = np.empty_like(u)
        uxx[:, 0] = 2.0 * (u[:, 1] - u[:, 0]) / (dx * dx)
        uxx[:, 1:-1] = (u[:, :-2] - 2.0 * u[:, 1:-1] + u[:, 2:]) / (dx * dx)
        uxx[:, -1] = 2.0 * (u[:, -2] - u[:, -1]) / (dx * dx)

        ut = np.empty_like(u)
        ut[0, :] = (u[1, :] - u[0, :]) / dt
        ut[-1, :] = (u[-1, :] - u[-2, :]) / dt
        if u.shape[0] > 2:
            ut[1:-1, :] = (u[2:, :] - u[:-2, :]) / (2.0 * dt)

        residual = ut - alpha * uxx

    return {
        "u": u,
        "coords": {
            "x": x,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
