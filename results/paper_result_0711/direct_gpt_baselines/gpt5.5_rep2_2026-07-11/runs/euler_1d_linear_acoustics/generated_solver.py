import numpy as np

def solve_pde(pde_spec, plan):
    def _get_nested(dct, keys, default=None):
        cur = dct
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    def _safe_eval(expr, x, t=None, params=None):
        if params is None:
            params = {}
        if expr is None:
            return np.zeros_like(x, dtype=float)
        if isinstance(expr, (int, float, np.integer, np.floating)):
            return np.full_like(x, float(expr), dtype=float)

        env = {
            "np": np,
            "x": x,
            "t": 0.0 if t is None else t,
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
        env.update(params)
        val = eval(str(expr), {"__builtins__": {}}, env)
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            return np.full_like(x, float(arr), dtype=float)
        return np.broadcast_to(arr, x.shape).astype(float, copy=True)

    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))
    K = c * c * rho0

    bounds = _get_nested(pde_spec, ["domain", "bounds", "x"], None)
    if bounds is None:
        x_min = float(_get_nested(pde_spec, ["domain", "x_min"], 0.0))
        x_max = float(_get_nested(pde_spec, ["domain", "x_max"], 2.0 * np.pi))
    else:
        x_min = float(bounds[0])
        x_max = float(bounds[1])

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    nx = int(plan.get("nx", plan.get("num_points", plan.get("N", 256))) if isinstance(plan, dict) else 256)
    nx = max(nx, 32)

    L = x_max - x_min
    dx = L / nx
    x = x_min + dx * np.arange(nx)

    max_speed = max(abs(c), 1.0e-14)
    cfl = float(plan.get("cfl", 0.25) if isinstance(plan, dict) else 0.25)
    dt_nominal = cfl * dx / max_speed

    if tf == t0:
        nsteps = 0
        t = np.array([t0], dtype=float)
    else:
        nsteps = int(np.ceil(abs(tf - t0) / dt_nominal))
        nsteps = max(nsteps, 1)
        t = np.linspace(t0, tf, nsteps + 1)

    ic = pde_spec.get("initial_condition", {})
    p0 = _safe_eval(ic.get("p", 0.0), x, t0, params)
    v0 = _safe_eval(ic.get("u", 0.0), x, t0, params)

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ik = 1j * k

    p0_hat = np.fft.fft(p0)
    v0_hat = np.fft.fft(v0)

    nt = len(t)
    sol = np.empty((nt, nx, 2), dtype=float)
    residual = np.empty_like(sol)

    omega = c * np.abs(k)

    for n, tn in enumerate(t):
        tau = tn - t0

        coswt = np.cos(omega * tau)
        sin_over_omega = np.empty_like(omega, dtype=float)
        nonzero = omega > 0.0
        sin_over_omega[nonzero] = np.sin(omega[nonzero] * tau) / omega[nonzero]
        sin_over_omega[~nonzero] = tau

        p_hat = coswt * p0_hat + (-ik * K) * sin_over_omega * v0_hat
        v_hat = coswt * v0_hat + (-ik / rho0) * sin_over_omega * p0_hat

        p = np.fft.ifft(p_hat).real
        v = np.fft.ifft(v_hat).real

        sol[n, :, 0] = p
        sol[n, :, 1] = v

        p_t = np.fft.ifft((-ik * K) * v_hat).real
        v_t = np.fft.ifft((-ik / rho0) * p_hat).real
        p_x = np.fft.ifft(ik * p_hat).real
        v_x = np.fft.ifft(ik * v_hat).real

        residual[n, :, 0] = p_t + K * v_x
        residual[n, :, 1] = v_t + (1.0 / rho0) * p_x

    return {
        "u": sol,
        "coords": {
            "x": x,
            "t": t
        },
        "t": t,
        "residual": residual,
        "component_names": np.array(["p", "u"]),
        "p": sol[:, :, 0],
        "velocity": sol[:, :, 1]
    }
