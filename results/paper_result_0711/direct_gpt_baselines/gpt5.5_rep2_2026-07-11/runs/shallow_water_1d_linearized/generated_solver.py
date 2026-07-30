import numpy as np


def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {}) or {}
    H = float(params.get("H", 1.0))
    g = float(params.get("g", 1.0))

    domain = pde_spec.get("domain", {}) or {}
    bounds = (domain.get("bounds", {}) or {}).get("x", None)
    if bounds is None:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 2.0 * np.pi))
    else:
        x_min = float(bounds[0])
        x_max = float(bounds[1])

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    def _nested_get(dct, keys, default=None):
        cur = dct
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    nx_from_plan = None
    if isinstance(plan, dict):
        nx_from_plan = (
            plan.get("nx", None)
            or plan.get("N", None)
            or plan.get("num_points", None)
            or _nested_get(plan, ["grid", "nx"], None)
            or _nested_get(plan, ["grid", "N"], None)
            or _nested_get(plan, ["space", "nx"], None)
        )

    if nx_from_plan is None:
        nx = 256
    else:
        nx = int(nx_from_plan)
        nx = max(nx, 16)

    length = x_max - x_min
    dx = length / nx
    x = x_min + dx * np.arange(nx)

    wave_speed = np.sqrt(abs(H * g))
    if wave_speed <= 1.0e-14:
        target_dt = abs(tf - t0) if abs(tf - t0) > 0 else 1.0
    else:
        target_dt = 0.25 * dx / wave_speed

    dt_from_plan = None
    if isinstance(plan, dict):
        dt_from_plan = (
            plan.get("dt", None)
            or _nested_get(plan, ["time_stepping", "dt"], None)
            or _nested_get(plan, ["time", "dt"], None)
        )

    if dt_from_plan is not None:
        target_dt = min(float(dt_from_plan), target_dt)

    total_time = tf - t0
    if abs(total_time) == 0.0:
        nsteps = 0
        dt = 0.0
        t = np.array([t0], dtype=float)
    else:
        nsteps = int(np.ceil(abs(total_time) / target_dt))
        nsteps = max(nsteps, 1)
        dt = total_time / nsteps
        t = t0 + dt * np.arange(nsteps + 1, dtype=float)
        t[-1] = tf

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)

    def ddx(a):
        return np.fft.ifft(1j * k * np.fft.fft(a, axis=-1), axis=-1).real

    def eval_expr(expr, t_value=t0, eta=None, vel=None):
        if expr is None:
            return np.zeros_like(x, dtype=float)
        if isinstance(expr, (int, float, np.integer, np.floating)):
            return np.full_like(x, float(expr), dtype=float)
        if isinstance(expr, np.ndarray):
            arr = np.asarray(expr, dtype=float)
            if arr.shape == ():
                return np.full_like(x, float(arr), dtype=float)
            return np.broadcast_to(arr, x.shape).astype(float).copy()

        local_dict = {
            "np": np,
            "x": x,
            "t": t_value,
            "H": H,
            "g": g,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "pi": np.pi,
        }
        for key, value in params.items():
            try:
                local_dict[key] = float(value)
            except Exception:
                local_dict[key] = value
        if eta is not None:
            local_dict["eta"] = eta
        if vel is not None:
            local_dict["u"] = vel
            local_dict["vel"] = vel

        val = eval(str(expr), {"__builtins__": {}}, local_dict)
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            return np.full_like(x, float(arr), dtype=float)
        return np.broadcast_to(arr, x.shape).astype(float).copy()

    ic = pde_spec.get("initial_condition", {}) or {}
    eta0 = eval_expr(ic.get("eta", 0.0), t0)
    vel0 = eval_expr(ic.get("u", 0.0), t0, eta=eta0)

    source_terms = pde_spec.get("source_terms", {}) or {}

    def source_for(component, t_value, eta, vel):
        possible_keys = (
            component,
            component + "_source",
            "source_" + component,
            "S_" + component,
            "forcing_" + component,
            "f_" + component,
        )
        expr = None
        for key in possible_keys:
            if key in source_terms:
                expr = source_terms[key]
                break
        if expr is None:
            return np.zeros_like(x, dtype=float)
        return eval_expr(expr, t_value=t_value, eta=eta, vel=vel)

    def rhs(state, t_value):
        eta = state[0]
        vel = state[1]
        out = np.empty_like(state)
        out[0] = -H * ddx(vel) + source_for("eta", t_value, eta, vel)
        out[1] = -g * ddx(eta) + source_for("u", t_value, eta, vel)
        return out

    state = np.empty((2, nx), dtype=float)
    state[0] = eta0
    state[1] = vel0

    sol_components_first = np.empty((nsteps + 1, 2, nx), dtype=float)
    sol_components_first[0] = state

    for n in range(nsteps):
        tn = t[n]
        k1 = rhs(state, tn)
        k2 = rhs(state + 0.5 * dt * k1, tn + 0.5 * dt)
        k3 = rhs(state + 0.5 * dt * k2, tn + 0.5 * dt)
        k4 = rhs(state + dt * k3, tn + dt)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        sol_components_first[n + 1] = state

    u = np.transpose(sol_components_first, (0, 2, 1)).copy()

    residual = np.empty_like(u)

    if nsteps == 0:
        semi = rhs(sol_components_first[0], t0)
        residual[0, :, 0] = semi[0] + H * ddx(sol_components_first[0, 1])
        residual[0, :, 1] = semi[1] + g * ddx(sol_components_first[0, 0])
    else:
        ddt = np.empty_like(sol_components_first)
        if nsteps == 1:
            slope = (sol_components_first[1] - sol_components_first[0]) / dt
            ddt[0] = slope
            ddt[1] = slope
        else:
            ddt[1:-1] = (sol_components_first[2:] - sol_components_first[:-2]) / (2.0 * dt)
            ddt[0] = (
                -3.0 * sol_components_first[0]
                + 4.0 * sol_components_first[1]
                - sol_components_first[2]
            ) / (2.0 * dt)
            ddt[-1] = (
                3.0 * sol_components_first[-1]
                - 4.0 * sol_components_first[-2]
                + sol_components_first[-3]
            ) / (2.0 * dt)

        eta_all = sol_components_first[:, 0, :]
        vel_all = sol_components_first[:, 1, :]
        eta_x = ddx(eta_all)
        vel_x = ddx(vel_all)

        residual[:, :, 0] = ddt[:, 0, :] + H * vel_x
        residual[:, :, 1] = ddt[:, 1, :] + g * eta_x

        if source_terms:
            for n in range(nsteps + 1):
                s_eta = source_for("eta", t[n], sol_components_first[n, 0], sol_components_first[n, 1])
                s_u = source_for("u", t[n], sol_components_first[n, 0], sol_components_first[n, 1])
                residual[n, :, 0] -= s_eta
                residual[n, :, 1] -= s_u

    return {
        "u": u,
        "coords": {
            "t": t,
            "x": x,
        },
        "t": t,
        "residual": residual,
        "components": np.array(["eta", "u"]),
    }
