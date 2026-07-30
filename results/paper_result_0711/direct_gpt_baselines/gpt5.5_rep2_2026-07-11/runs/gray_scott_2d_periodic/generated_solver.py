import numpy as np


def _plan_value(plan, keys, default=None):
    cur = plan
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _safe_eval_initial_condition(expr, X, Y, params):
    if expr is None:
        return np.zeros_like(X, dtype=float)
    if isinstance(expr, (int, float, np.number)):
        return np.full_like(X, float(expr), dtype=float)

    expr = str(expr)
    safe_globals = {"__builtins__": {}}
    base_env = {
        "np": np,
        "numpy": np,
        "abs": np.abs,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "log": np.log,
        "pi": np.pi,
        "where": np.where,
        "minimum": np.minimum,
        "maximum": np.maximum,
    }
    base_env.update(params)

    try:
        env = dict(base_env)
        env.update({"x": X, "y": Y})
        val = eval(expr, safe_globals, env)
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            return np.full_like(X, float(arr), dtype=float)
        return np.broadcast_to(arr, X.shape).astype(float).copy()
    except Exception:
        def scalar_eval(xx, yy):
            env = dict(base_env)
            env.update({"x": float(xx), "y": float(yy)})
            return float(eval(expr, safe_globals, env))

        return np.vectorize(scalar_eval, otypes=[float])(X, Y)


def solve_pde(pde_spec, plan):
    if plan is None:
        plan = {}

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})

    xb = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    yb = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(xb[0]), float(xb[1])
    y_min, y_max = float(yb[0]), float(yb[1])

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    params = dict(pde_spec.get("parameters", {}))
    D_u = float(params.get("D_u", params.get("Du", 2.0e-5)))
    D_v = float(params.get("D_v", params.get("Dv", 1.0e-5)))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    nx = _plan_value(plan, ("grid", "nx"), None)
    ny = _plan_value(plan, ("grid", "ny"), None)
    if nx is None:
        nx = plan.get("nx", plan.get("N", 96))
    if ny is None:
        ny = plan.get("ny", plan.get("N", nx))
    nx = int(nx)
    ny = int(ny)
    nx = max(nx, 16)
    ny = max(ny, 16)

    Lx = x_max - x_min
    Ly = y_max - y_min
    dx = Lx / nx
    dy = Ly / ny

    x = x_min + dx * np.arange(nx, dtype=float)
    y = y_min + dy * np.arange(ny, dtype=float)
    X, Y = np.meshgrid(x, y, indexing="ij")

    ic = pde_spec.get("initial_condition", {})
    u0_expr = ic.get("u", 1.0)
    v0_expr = ic.get("v", 0.0)

    u0 = _safe_eval_initial_condition(u0_expr, X, Y, params)
    v0 = _safe_eval_initial_condition(v0_expr, X, Y, params)

    requested_dt = _plan_value(plan, ("time_stepping", "dt"), None)
    if requested_dt is None:
        requested_dt = plan.get("dt", None)

    T = tf - t0
    if T < 0:
        raise ValueError("final_time must be greater than or equal to the initial time")

    if T == 0.0:
        nsteps = 0
        dt = 0.0
        t = np.array([t0], dtype=float)
    else:
        if requested_dt is not None:
            target_dt = float(requested_dt)
        else:
            Dmax = max(abs(D_u), abs(D_v), 1.0e-300)
            diffusion_dt = 0.20 / (Dmax * (1.0 / dx**2 + 1.0 / dy**2))
            reaction_scale = max(abs(F), abs(F + k), 1.0)
            reaction_dt = 0.05 / reaction_scale
            target_dt = min(2.5e-3, diffusion_dt, reaction_dt)

        target_dt = max(float(target_dt), 1.0e-12)
        nsteps = int(np.ceil(T / target_dt))
        nsteps = max(nsteps, 1)
        dt = T / nsteps
        t = np.linspace(t0, tf, nsteps + 1, dtype=float)

    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    def laplacian_periodic(a):
        return (
            (np.roll(a, 1, axis=-2) - 2.0 * a + np.roll(a, -1, axis=-2)) * inv_dx2
            + (np.roll(a, 1, axis=-1) - 2.0 * a + np.roll(a, -1, axis=-1)) * inv_dy2
        )

    def rhs(w):
        uu = w[0]
        vv = w[1]
        uv2 = uu * vv * vv
        out = np.empty_like(w)
        out[0] = D_u * laplacian_periodic(uu) - uv2 + F * (1.0 - uu)
        out[1] = D_v * laplacian_periodic(vv) + uv2 - (F + k) * vv
        return out

    sol = np.empty((nsteps + 1, 2, nx, ny), dtype=float)
    state = np.empty((2, nx, ny), dtype=float)
    state[0] = u0
    state[1] = v0
    sol[0] = state

    for n in range(nsteps):
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * dt * k1)
        k3 = rhs(state + 0.5 * dt * k2)
        k4 = rhs(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        sol[n + 1] = state

    residual = np.empty_like(sol)
    if nsteps == 0:
        residual[0] = -rhs(sol[0])
    else:
        for n in range(nsteps + 1):
            if n == 0:
                time_derivative = (sol[1] - sol[0]) / dt
            elif n == nsteps:
                time_derivative = (sol[nsteps] - sol[nsteps - 1]) / dt
            else:
                time_derivative = (sol[n + 1] - sol[n - 1]) / (2.0 * dt)
            residual[n] = time_derivative - rhs(sol[n])

    coords = {
        "t": t,
        "x": x,
        "y": y,
    }

    return {
        "u": sol,
        "coords": coords,
        "t": t,
        "residual": residual,
        "components": np.array(["u", "v"]),
        "method": "periodic second-order finite differences with RK4 time stepping",
    }
