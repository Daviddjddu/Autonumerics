import numpy as np


def solve_pde(pde_spec, plan):
    if pde_spec is None:
        pde_spec = {}
    if plan is None:
        plan = {}

    def _nested_get(d, path, default=None):
        cur = d
        for key in path:
            if not isinstance(cur, dict) or key not in cur:
                return default
            cur = cur[key]
        return cur

    def _find_plan_value(keys, default=None):
        if not isinstance(plan, dict):
            return default
        for key in keys:
            if key in plan:
                return plan[key]
        for parent in ("grid", "discretization", "space", "time_stepping", "numerics"):
            sub = plan.get(parent, None)
            if isinstance(sub, dict):
                for key in keys:
                    if key in sub:
                        return sub[key]
        return default

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if isinstance(bounds, dict) and "x" in bounds:
        x_min, x_max = bounds["x"]
    else:
        x_min = domain.get("x_min", 0.0)
        x_max = domain.get("x_max", 2.0 * np.pi)

    x_min = float(x_min)
    x_max = float(x_max)
    L = x_max - x_min
    if not np.isfinite(L) or L <= 0.0:
        raise ValueError("Invalid spatial domain.")

    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0 = float(pde_spec["t_span"][0])
        tf = float(pde_spec["t_span"][1])
    else:
        t0 = 0.0
        tf = float(pde_spec.get("final_time", 1.0))
    tf = float(pde_spec.get("final_time", tf))

    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c_param = float(params.get("c", 1.0))
    wave_speed = abs(c_param)

    nx = _find_plan_value(("nx", "n_x", "N", "num_x", "num_points"), None)
    if nx is None:
        nx = 256
    nx = int(nx)
    nx = max(nx, 16)

    dx = L / nx
    x = x_min + dx * np.arange(nx, dtype=float)

    nt = _find_plan_value(("nt", "n_t", "num_t", "num_steps", "time_steps"), None)
    if nt is None:
        if wave_speed > 0.0:
            cfl = 0.45
            nt = int(np.ceil(max(tf - t0, 0.0) * wave_speed / (cfl * dx)))
            nt = max(nt, 2)
        else:
            nt = 2
    nt = int(nt)
    nt = max(nt, 1)

    t = np.linspace(t0, tf, nt + 1, dtype=float)
    t[-1] = tf

    def _eval_initial(expr, default_value=0.0):
        if expr is None:
            val = default_value
        elif isinstance(expr, str):
            env = {
                "np": np,
                "x": x,
                "pi": np.pi,
                "e": np.e,
            }
            env.update(params)
            for name in (
                "sin", "cos", "tan", "exp", "sqrt", "log", "abs", "maximum",
                "minimum", "where", "sinh", "cosh", "tanh", "arctan2"
            ):
                if hasattr(np, name):
                    env[name] = getattr(np, name)
            val = eval(expr, {"__builtins__": {}}, env)
        else:
            val = expr

        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            return np.full(nx, float(arr), dtype=float)
        return np.broadcast_to(arr, (nx,)).astype(float).copy()

    ic = pde_spec.get("initial_condition", {})
    p0 = _eval_initial(ic.get("p", 0.0), 0.0)
    u0 = _eval_initial(ic.get("u", 0.0), 0.0)

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ik = 1j * k

    sol = np.empty((nt + 1, nx, 2), dtype=float)
    residual = np.empty_like(sol)

    if wave_speed <= 1.0e-15:
        p0_hat = np.fft.fft(p0)
        u0_hat = np.fft.fft(u0)
        p0_x = np.fft.ifft(ik * p0_hat).real
        u0_x_hat = ik * u0_hat
        p0_xx = np.fft.ifft(ik * ik * p0_hat).real

        for n, tn in enumerate(t):
            tau = tn - t0
            p = p0.copy()
            u_vel = u0 - (tau / rho0) * p0_x

            u_x = np.fft.ifft(u0_x_hat).real - (tau / rho0) * p0_xx
            p_t = np.zeros_like(p)
            u_t = -p0_x / rho0

            sol[n, :, 0] = p
            sol[n, :, 1] = u_vel
            residual[n, :, 0] = p_t + (c_param * c_param) * rho0 * u_x
            residual[n, :, 1] = u_t + (1.0 / rho0) * p0_x
    else:
        impedance = rho0 * wave_speed

        w_plus0 = p0 + impedance * u0
        w_minus0 = p0 - impedance * u0

        w_plus_hat0 = np.fft.fft(w_plus0)
        w_minus_hat0 = np.fft.fft(w_minus0)

        for n, tn in enumerate(t):
            tau = tn - t0

            phase_plus = np.exp(-1j * k * wave_speed * tau)
            phase_minus = np.exp(1j * k * wave_speed * tau)

            w_plus_hat = w_plus_hat0 * phase_plus
            w_minus_hat = w_minus_hat0 * phase_minus

            w_plus = np.fft.ifft(w_plus_hat).real
            w_minus = np.fft.ifft(w_minus_hat).real

            w_plus_x = np.fft.ifft(ik * w_plus_hat).real
            w_minus_x = np.fft.ifft(ik * w_minus_hat).real

            w_plus_t = -wave_speed * w_plus_x
            w_minus_t = wave_speed * w_minus_x

            p = 0.5 * (w_plus + w_minus)
            u_vel = (w_plus - w_minus) / (2.0 * impedance)

            p_x = 0.5 * (w_plus_x + w_minus_x)
            u_x = (w_plus_x - w_minus_x) / (2.0 * impedance)

            p_t = 0.5 * (w_plus_t + w_minus_t)
            u_t = (w_plus_t - w_minus_t) / (2.0 * impedance)

            sol[n, :, 0] = p
            sol[n, :, 1] = u_vel
            residual[n, :, 0] = p_t + (c_param * c_param) * rho0 * u_x
            residual[n, :, 1] = u_t + (1.0 / rho0) * p_x

    return {
        "u": sol,
        "coords": {
            "t": t,
            "x": x,
            "component": np.array(["p", "u"])
        },
        "t": t,
        "residual": residual
    }
