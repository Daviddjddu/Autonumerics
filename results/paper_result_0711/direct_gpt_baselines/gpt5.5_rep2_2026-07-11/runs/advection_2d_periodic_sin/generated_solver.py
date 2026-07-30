import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only solver for the 2D periodic constant-coefficient linear advection
    equation u_t + c_x u_x + c_y u_y = 0.

    Returns
    -------
    dict with keys:
        'u'        : array of shape (nt, nx, ny), full time history
        'coords'   : {'x': x, 'y': y, 't': t}
        't'        : time coordinates, same as coords['t']
        'residual' : array of shape (nt, nx, ny), pointwise PDE residual
    """

    def _get_nested(dct, keys, default=None):
        cur = dct
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    def _safe_eval_expression(expr, x, y, t=0.0, params=None):
        if params is None:
            params = {}
        namespace = {
            "np": np,
            "x": x,
            "y": y,
            "t": t,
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
        namespace.update(params)
        return np.asarray(eval(expr, {"__builtins__": {}}, namespace), dtype=float)

    params = dict(pde_spec.get("parameters", {}))
    cx = float(params.get("c_x", params.get("cx", 0.0)))
    cy = float(params.get("c_y", params.get("cy", 0.0)))

    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [pde_spec.get("domain", {}).get("x_min", 0.0),
                                    pde_spec.get("domain", {}).get("x_max", 1.0)])
    y_min, y_max = bounds.get("y", [pde_spec.get("domain", {}).get("y_min", 0.0),
                                    pde_spec.get("domain", {}).get("y_max", 1.0)])
    x_min = float(x_min)
    x_max = float(x_max)
    y_min = float(y_min)
    y_max = float(y_max)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    plan = {} if plan is None else plan
    nx = int(plan.get("nx", plan.get("grid_size_x", 128)))
    ny = int(plan.get("ny", plan.get("grid_size_y", 128)))
    nx = max(nx, 8)
    ny = max(ny, 8)

    lx = x_max - x_min
    ly = y_max - y_min
    dx = lx / nx
    dy = ly / ny

    x = x_min + dx * np.arange(nx)
    y = y_min + dy * np.arange(ny)
    X, Y = np.meshgrid(x, y, indexing="ij")

    if tf == t0:
        dt = 0.0
        nsteps = 0
    else:
        cfl = float(plan.get("cfl", 0.45))
        adv_rate = abs(cx) / dx + abs(cy) / dy
        if adv_rate <= 0.0:
            nsteps = 1
        else:
            dt_max = cfl / adv_rate
            nsteps = int(np.ceil(abs(tf - t0) / dt_max))
            nsteps = max(nsteps, 1)
        dt = (tf - t0) / nsteps

    t = np.linspace(t0, tf, nsteps + 1)

    ic_expr = pde_spec.get("initial_condition", "0.0")
    u0 = _safe_eval_expression(ic_expr, X, Y, t=t0, params=params)
    if u0.shape == ():
        u0 = np.full((nx, ny), float(u0))
    else:
        u0 = np.broadcast_to(u0, (nx, ny)).astype(float).copy()

    def rhs_upwind(v):
        if cx >= 0.0:
            ux = (v - np.roll(v, 1, axis=0)) / dx
        else:
            ux = (np.roll(v, -1, axis=0) - v) / dx

        if cy >= 0.0:
            uy = (v - np.roll(v, 1, axis=1)) / dy
        else:
            uy = (np.roll(v, -1, axis=1) - v) / dy

        return -cx * ux - cy * uy

    u = np.empty((nsteps + 1, nx, ny), dtype=float)
    u[0] = u0

    for n in range(nsteps):
        un = u[n]

        k1 = rhs_upwind(un)
        u1 = un + dt * k1

        k2 = rhs_upwind(u1)
        u2 = 0.75 * un + 0.25 * (u1 + dt * k2)

        k3 = rhs_upwind(u2)
        u[n + 1] = (1.0 / 3.0) * un + (2.0 / 3.0) * (u2 + dt * k3)

    def deriv_x_periodic(v):
        if nx >= 5:
            return (
                -np.roll(v, -2, axis=-2)
                + 8.0 * np.roll(v, -1, axis=-2)
                - 8.0 * np.roll(v, 1, axis=-2)
                + np.roll(v, 2, axis=-2)
            ) / (12.0 * dx)
        return (np.roll(v, -1, axis=-2) - np.roll(v, 1, axis=-2)) / (2.0 * dx)

    def deriv_y_periodic(v):
        if ny >= 5:
            return (
                -np.roll(v, -2, axis=-1)
                + 8.0 * np.roll(v, -1, axis=-1)
                - 8.0 * np.roll(v, 1, axis=-1)
                + np.roll(v, 2, axis=-1)
            ) / (12.0 * dy)
        return (np.roll(v, -1, axis=-1) - np.roll(v, 1, axis=-1)) / (2.0 * dy)

    residual = np.zeros_like(u)

    if nsteps == 0:
        ut = np.zeros_like(u)
    elif nsteps == 1:
        ut = np.empty_like(u)
        ut[0] = (u[1] - u[0]) / dt
        ut[1] = ut[0]
    else:
        ut = np.empty_like(u)
        ut[0] = (u[1] - u[0]) / (t[1] - t[0])
        ut[-1] = (u[-1] - u[-2]) / (t[-1] - t[-2])
        ut[1:-1] = (u[2:] - u[:-2]) / (t[2:, None, None] - t[:-2, None, None])

    residual = ut + cx * deriv_x_periodic(u) + cy * deriv_y_periodic(u)

    return {
        "u": u,
        "coords": {
            "x": x,
            "y": y,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
