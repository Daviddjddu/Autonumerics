import numpy as np


def solve_pde(pde_spec, plan=None):
    if plan is None:
        plan = {}

    def _as_float(value, default):
        try:
            return float(value)
        except Exception:
            return float(default)

    def _as_int(value, default):
        try:
            return int(value)
        except Exception:
            return int(default)

    params = pde_spec.get("parameters", {}) if isinstance(pde_spec, dict) else {}
    eps = _as_float(params.get("eps", 0.01), 0.01)

    domain = pde_spec.get("domain", {}) if isinstance(pde_spec, dict) else {}
    bounds = domain.get("bounds", {}) if isinstance(domain, dict) else {}
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    else:
        x_min = domain.get("x_min", 0.0) if isinstance(domain, dict) else 0.0
        x_max = domain.get("x_max", 1.0) if isinstance(domain, dict) else 1.0
    x_min = _as_float(x_min, 0.0)
    x_max = _as_float(x_max, 1.0)
    length = x_max - x_min
    if length <= 0:
        raise ValueError("Invalid x-domain bounds.")

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.1)]) if isinstance(pde_spec, dict) else [0.0, 0.1]
    t0 = _as_float(t_span[0], 0.0)
    tf = _as_float(pde_spec.get("final_time", t_span[-1]), t_span[-1]) if isinstance(pde_spec, dict) else 0.1
    total_time = tf - t0
    if total_time < -1e-15:
        raise ValueError("Final time must not be earlier than initial time.")

    nx = None
    for key in ("nx", "N", "grid_size", "num_points", "space_points"):
        if isinstance(plan, dict) and key in plan:
            nx = _as_int(plan[key], 256)
            break
    if nx is None and isinstance(plan, dict):
        grid = plan.get("grid", {})
        if isinstance(grid, dict):
            for key in ("nx", "N", "grid_size", "num_points"):
                if key in grid:
                    nx = _as_int(grid[key], 256)
                    break
    if nx is None:
        nx = 256
    nx = max(32, int(nx))
    if nx % 2 == 1:
        nx += 1

    dx = length / nx
    x = x_min + dx * np.arange(nx, dtype=float)

    init_expr = pde_spec.get("initial_condition", "0.1 * np.cos(2 * np.pi * x)") if isinstance(pde_spec, dict) else "0.1 * np.cos(2 * np.pi * x)"
    safe_env = {
        "__builtins__": {},
        "np": np,
        "x": x,
        "pi": np.pi,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "log": np.log,
        "abs": np.abs,
    }
    for key, val in params.items():
        safe_env[key] = val
    try:
        u0 = eval(init_expr, safe_env, {})
    except Exception:
        u0 = 0.1 * np.cos(2.0 * np.pi * x)
    u0 = np.asarray(u0, dtype=float)
    if u0.shape == ():
        u0 = np.full(nx, float(u0), dtype=float)
    else:
        u0 = np.broadcast_to(u0, (nx,)).astype(float).copy()

    if total_time <= 1e-15:
        t = np.array([t0], dtype=float)
        u_hist = u0[None, :].copy()
    else:
        requested_steps = None
        if isinstance(plan, dict):
            for key in ("nt", "num_steps", "n_steps", "time_steps"):
                if key in plan:
                    requested_steps = _as_int(plan[key], None)
                    break
            ts_plan = plan.get("time_stepping", {})
            if requested_steps is None and isinstance(ts_plan, dict):
                for key in ("nt", "num_steps", "n_steps", "time_steps"):
                    if key in ts_plan:
                        requested_steps = _as_int(ts_plan[key], None)
                        break

        requested_dt = None
        if isinstance(plan, dict):
            if "dt" in plan:
                requested_dt = _as_float(plan["dt"], None)
            ts_plan = plan.get("time_stepping", {})
            if requested_dt is None and isinstance(ts_plan, dict) and "dt" in ts_plan:
                requested_dt = _as_float(ts_plan["dt"], None)

        if requested_steps is not None and requested_steps > 0:
            nt = int(requested_steps)
        elif requested_dt is not None and requested_dt > 0:
            nt = int(np.ceil(total_time / requested_dt))
        else:
            target_dt = 2.0e-4
            nt = int(np.ceil(total_time / target_dt))
        nt = max(1, nt)
        dt = total_time / nt

        t = np.linspace(t0, tf, nt + 1, dtype=float)
        t[-1] = tf

        k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
        k2 = k * k
        k4 = k2 * k2

        Lhat = -(eps * eps * k4 + k2)

        z = dt * Lhat
        E = np.exp(z)
        E2 = np.exp(0.5 * z)

        m_contour = 32
        r = np.exp(1j * np.pi * ((np.arange(1, m_contour + 1) - 0.5) / m_contour))
        LR = z[:, None] + r[None, :]

        Q = dt * np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1).real
        f1 = dt * np.mean(
            (-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR * LR)) / (LR ** 3),
            axis=1,
        ).real
        f2 = dt * np.mean(
            (2.0 + LR + np.exp(LR) * (-2.0 + LR)) / (LR ** 3),
            axis=1,
        ).real
        f3 = dt * np.mean(
            (-4.0 - 3.0 * LR - LR * LR + np.exp(LR) * (4.0 - LR)) / (LR ** 3),
            axis=1,
        ).real

        mode_index = np.fft.fftfreq(nx) * nx
        dealias_mask = np.abs(mode_index) <= (nx // 3)

        def nonlinear_hat(vhat):
            u = np.fft.ifft(vhat).real
            nhat = k2 * np.fft.fft(u ** 3)
            nhat = nhat * dealias_mask
            return nhat

        u_hist = np.empty((nt + 1, nx), dtype=float)
        v = np.fft.fft(u0)
        u_hist[0, :] = u0

        for n in range(1, nt + 1):
            Nv = nonlinear_hat(v)
            a = E2 * v + Q * Nv
            Na = nonlinear_hat(a)
            b = E2 * v + Q * Na
            Nb = nonlinear_hat(b)
            c = E2 * a + Q * (2.0 * Nb - Nv)
            Nc = nonlinear_hat(c)
            v = E * v + f1 * Nv + 2.0 * f2 * (Na + Nb) + f3 * Nc
            v[0] = v[0].real + 0j
            u_hist[n, :] = np.fft.ifft(v).real

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    k2 = k * k
    k4 = k2 * k2

    residual = np.empty_like(u_hist)
    if u_hist.shape[0] == 1:
        ut = np.zeros_like(u_hist)
    else:
        dt_arr = t[1] - t[0]
        ut = np.empty_like(u_hist)
        if u_hist.shape[0] == 2:
            slope = (u_hist[1, :] - u_hist[0, :]) / dt_arr
            ut[0, :] = slope
            ut[1, :] = slope
        else:
            ut[1:-1, :] = (u_hist[2:, :] - u_hist[:-2, :]) / (2.0 * dt_arr)
            ut[0, :] = (-3.0 * u_hist[0, :] + 4.0 * u_hist[1, :] - u_hist[2, :]) / (2.0 * dt_arr)
            ut[-1, :] = (3.0 * u_hist[-1, :] - 4.0 * u_hist[-2, :] + u_hist[-3, :]) / (2.0 * dt_arr)

    uhat_hist = np.fft.fft(u_hist, axis=1)
    uxxxx = np.fft.ifft(k4[None, :] * uhat_hist, axis=1).real
    f = u_hist ** 3 - u_hist
    fxx = np.fft.ifft(-k2[None, :] * np.fft.fft(f, axis=1), axis=1).real
    residual[:, :] = ut + eps * eps * uxxxx + fxx

    coords = {"x": x, "t": t}
    return {
        "u": u_hist,
        "coords": coords,
        "t": t,
        "residual": residual,
    }
