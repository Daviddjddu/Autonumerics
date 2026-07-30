import numpy as np

def solve_pde(pde_spec, plan):
    if plan is None:
        plan = {}

    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", params.get("Du", 2.0e-5)))
    D_v = float(params.get("D_v", params.get("Dv", 1.0e-5)))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_min, y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_min), float(x_max)
    y_min, y_max = float(y_min), float(y_max)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    grid_plan = plan.get("grid", {}) if isinstance(plan.get("grid", {}), dict) else {}
    nx = int(plan.get("nx", grid_plan.get("nx", 128)))
    ny = int(plan.get("ny", grid_plan.get("ny", 128)))
    nx = max(nx, 8)
    ny = max(ny, 8)

    Lx = x_max - x_min
    Ly = y_max - y_min
    dx = Lx / nx
    dy = Ly / ny

    x = x_min + dx * np.arange(nx, dtype=np.float64)
    y = y_min + dy * np.arange(ny, dtype=np.float64)

    def eval_initial(expr, default_value):
        arr = np.empty((nx, ny), dtype=np.float64)
        if expr is None:
            arr.fill(float(default_value))
            return arr
        if isinstance(expr, (int, float)):
            arr.fill(float(expr))
            return arr

        safe_globals = {"__builtins__": {}}
        for i in range(nx):
            xi = float(x[i])
            for j in range(ny):
                yj = float(y[j])
                env = {
                    "x": xi,
                    "y": yj,
                    "t": t0,
                    "abs": abs,
                    "min": min,
                    "max": max,
                    "np": np,
                    "numpy": np,
                    "D_u": D_u,
                    "D_v": D_v,
                    "Du": D_u,
                    "Dv": D_v,
                    "F": F,
                    "k": k,
                }
                try:
                    arr[i, j] = float(eval(str(expr), safe_globals, env))
                except Exception:
                    arr[i, j] = float(default_value)
        return arr

    ic = pde_spec.get("initial_condition", {})
    u0 = eval_initial(ic.get("u", 1.0), 1.0)
    v0 = eval_initial(ic.get("v", 0.0), 0.0)

    T = tf - t0
    if T < 0:
        raise ValueError("Final time must be greater than or equal to initial time.")

    if "nsteps" in plan:
        nsteps = int(plan["nsteps"])
    else:
        Dmax = max(D_u, D_v, 1.0e-300)
        inv_h2_sum = 1.0 / (dx * dx) + 1.0 / (dy * dy)
        dt_diff = 0.20 / (Dmax * inv_h2_sum)
        dt_react = float(plan.get("dt_reaction_limit", 0.005))
        dt_target = min(dt_diff, dt_react, max(T, 1.0e-300))
        nsteps = int(np.ceil(T / dt_target)) if T > 0 else 0

    nsteps = max(nsteps, 0)
    if T > 0 and nsteps < 1:
        nsteps = 1

    dt = T / nsteps if nsteps > 0 else 0.0
    t = np.linspace(t0, tf, nsteps + 1, dtype=np.float64)
    if t.size:
        t[0] = t0
        t[-1] = tf

    def laplacian_periodic(a):
        return (
            (np.roll(a, -1, axis=0) - 2.0 * a + np.roll(a, 1, axis=0)) / (dx * dx)
            + (np.roll(a, -1, axis=1) - 2.0 * a + np.roll(a, 1, axis=1)) / (dy * dy)
        )

    def rhs(uu, vv):
        vv2 = vv * vv
        reaction = uu * vv2
        ru = D_u * laplacian_periodic(uu) - reaction + F * (1.0 - uu)
        rv = D_v * laplacian_periodic(vv) + reaction - (F + k) * vv
        return ru, rv

    sol = np.empty((nsteps + 1, 2, nx, ny), dtype=np.float64)
    sol[0, 0] = u0
    sol[0, 1] = v0

    for n in range(nsteps):
        uu = sol[n, 0]
        vv = sol[n, 1]

        k1u, k1v = rhs(uu, vv)
        k2u, k2v = rhs(uu + 0.5 * dt * k1u, vv + 0.5 * dt * k1v)
        k3u, k3v = rhs(uu + 0.5 * dt * k2u, vv + 0.5 * dt * k2v)
        k4u, k4v = rhs(uu + dt * k3u, vv + dt * k3v)

        sol[n + 1, 0] = uu + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        sol[n + 1, 1] = vv + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

    residual = np.empty_like(sol)

    for n in range(nsteps + 1):
        if nsteps == 0:
            dudt = np.zeros_like(sol[n])
        elif n == 0:
            dudt = (sol[1] - sol[0]) / dt
        elif n == nsteps:
            dudt = (sol[nsteps] - sol[nsteps - 1]) / dt
        else:
            dudt = (sol[n + 1] - sol[n - 1]) / (2.0 * dt)

        ru, rv = rhs(sol[n, 0], sol[n, 1])
        residual[n, 0] = dudt[0] - ru
        residual[n, 1] = dudt[1] - rv

    return {
        "u": sol,
        "coords": {
            "t": t,
            "x": x,
            "y": y,
            "components": np.array(["u", "v"]),
        },
        "residual": residual,
    }
