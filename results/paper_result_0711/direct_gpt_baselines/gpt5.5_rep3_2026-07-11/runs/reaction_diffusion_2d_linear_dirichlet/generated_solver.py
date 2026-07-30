import numpy as np

def solve_pde(pde_spec, plan=None):
    if plan is None:
        plan = {}

    params = dict(pde_spec.get("parameters", {}))
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x0, x1 = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y0, y1 = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x0, x1, y0, y1 = float(x0), float(x1), float(y0), float(y1)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    grid_plan = plan.get("grid", {}) if isinstance(plan, dict) else {}
    nx = int(grid_plan.get("nx", plan.get("nx", 65) if isinstance(plan, dict) else 65))
    ny = int(grid_plan.get("ny", plan.get("ny", 65) if isinstance(plan, dict) else 65))
    nx = max(nx, 3)
    ny = max(ny, 3)

    x = np.linspace(x0, x1, nx)
    y = np.linspace(y0, y1, ny)
    dx = (x1 - x0) / (nx - 1)
    dy = (y1 - y0) / (ny - 1)
    X, Y = np.meshgrid(x, y, indexing="ij")

    def _eval_quantity(q, t_value, default=0.0):
        if q is None:
            return np.full((nx, ny), default, dtype=float)
        if isinstance(q, (int, float, np.number)):
            return np.full((nx, ny), float(q), dtype=float)
        if isinstance(q, str):
            env = {
                "np": np,
                "x": X,
                "y": Y,
                "t": t_value,
            }
            env.update(params)
            val = eval(q, {"__builtins__": {}}, env)
            arr = np.asarray(val, dtype=float)
            if arr.shape == ():
                return np.full((nx, ny), float(arr), dtype=float)
            return np.broadcast_to(arr, (nx, ny)).astype(float, copy=False)
        arr = np.asarray(q, dtype=float)
        if arr.shape == ():
            return np.full((nx, ny), float(arr), dtype=float)
        return np.broadcast_to(arr, (nx, ny)).astype(float, copy=False)

    source_terms = pde_spec.get("source_terms", {})

    def _source(t_value):
        if not source_terms:
            return np.zeros((nx, ny), dtype=float)
        if isinstance(source_terms, (str, int, float, np.number)):
            return _eval_quantity(source_terms, t_value, 0.0)
        total = np.zeros((nx, ny), dtype=float)
        if isinstance(source_terms, dict):
            for val in source_terms.values():
                if isinstance(val, dict):
                    continue
                total = total + _eval_quantity(val, t_value, 0.0)
        return total

    bc = pde_spec.get("boundary_conditions", {})
    bc_values = bc.get("values", 0.0)
    if isinstance(bc_values, dict):
        bc_u = bc_values.get("u", 0.0)
    else:
        bc_u = bc_values

    def _bc_field_or_side(side, t_value):
        if isinstance(bc_u, dict):
            aliases = {
                "x_min": ("x_min", "left"),
                "x_max": ("x_max", "right"),
                "y_min": ("y_min", "bottom"),
                "y_max": ("y_max", "top"),
            }
            q = None
            for key in aliases.get(side, (side,)):
                if key in bc_u:
                    q = bc_u[key]
                    break
            if q is None:
                q = 0.0
            return _eval_quantity(q, t_value, 0.0)
        return _eval_quantity(bc_u, t_value, 0.0)

    def _apply_dirichlet(u2, t_value):
        bxmin = _bc_field_or_side("x_min", t_value)
        bxmax = _bc_field_or_side("x_max", t_value)
        bymin = _bc_field_or_side("y_min", t_value)
        bymax = _bc_field_or_side("y_max", t_value)
        u2[0, :] = bxmin[0, :]
        u2[-1, :] = bxmax[-1, :]
        u2[:, 0] = bymin[:, 0]
        u2[:, -1] = bymax[:, -1]
        return u2

    T = tf - t0
    if T < 0:
        raise ValueError("final_time must be greater than or equal to the initial time")

    if T == 0.0:
        nsteps = 0
        dt = 0.0
        t = np.array([t0], dtype=float)
    else:
        inv_h2_sum = 1.0 / dx**2 + 1.0 / dy**2
        if D > 0.0:
            dt_diff = 0.45 * 0.5 / (D * inv_h2_sum)
        else:
            dt_diff = np.inf

        if abs(r) > 0.0:
            dt_react = 0.01 / abs(r)
        else:
            dt_react = np.inf

        dt_target = min(dt_diff, dt_react, T)
        if not np.isfinite(dt_target) or dt_target <= 0.0:
            dt_target = T

        nsteps = int(np.ceil(T / dt_target))
        nsteps = max(nsteps, 1)
        dt = T / nsteps
        t = np.linspace(t0, tf, nsteps + 1)
        t[-1] = tf

    u = np.zeros((nsteps + 1, nx, ny), dtype=float)

    ic = pde_spec.get("initial_condition", 0.0)
    u[0] = _eval_quantity(ic, t0, 0.0)
    _apply_dirichlet(u[0], t0)

    if nsteps > 0:
        idx = np.s_[1:-1, 1:-1]
        for n in range(nsteps):
            un = u[n]
            lap = (
                (un[2:, 1:-1] - 2.0 * un[1:-1, 1:-1] + un[:-2, 1:-1]) / dx**2
                + (un[1:-1, 2:] - 2.0 * un[1:-1, 1:-1] + un[1:-1, :-2]) / dy**2
            )
            src = _source(t[n])
            u[n + 1] = un
            u[n + 1][idx] = un[idx] + dt * (
                D * lap + r * un[idx] + src[idx]
            )
            _apply_dirichlet(u[n + 1], t[n + 1])

    residual = np.zeros_like(u)

    for n in range(nsteps + 1):
        if nsteps == 0:
            dudt = np.zeros((nx, ny), dtype=float)
        elif n == 0:
            dudt = (u[1] - u[0]) / dt
        elif n == nsteps:
            dudt = (u[n] - u[n - 1]) / dt
        else:
            dudt = (u[n + 1] - u[n - 1]) / (2.0 * dt)

        un = u[n]
        lap_full = np.zeros((nx, ny), dtype=float)
        lap_full[1:-1, 1:-1] = (
            (un[2:, 1:-1] - 2.0 * un[1:-1, 1:-1] + un[:-2, 1:-1]) / dx**2
            + (un[1:-1, 2:] - 2.0 * un[1:-1, 1:-1] + un[1:-1, :-2]) / dy**2
        )

        src = _source(t[n])
        residual[n, 1:-1, 1:-1] = (
            dudt[1:-1, 1:-1]
            - D * lap_full[1:-1, 1:-1]
            - r * un[1:-1, 1:-1]
            - src[1:-1, 1:-1]
        )

        bxmin = _bc_field_or_side("x_min", t[n])
        bxmax = _bc_field_or_side("x_max", t[n])
        bymin = _bc_field_or_side("y_min", t[n])
        bymax = _bc_field_or_side("y_max", t[n])
        residual[n, 0, :] = un[0, :] - bxmin[0, :]
        residual[n, -1, :] = un[-1, :] - bxmax[-1, :]
        residual[n, :, 0] = un[:, 0] - bymin[:, 0]
        residual[n, :, -1] = un[:, -1] - bymax[:, -1]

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
