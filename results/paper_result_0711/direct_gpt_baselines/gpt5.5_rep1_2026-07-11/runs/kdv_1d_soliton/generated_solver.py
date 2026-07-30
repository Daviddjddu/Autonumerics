import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only solver for the 1D periodic KdV equation

        u_t + 6 u u_x + u_xxx = 0

    using a Fourier pseudospectral discretization in space and ETDRK4 in time.
    Returns a dictionary containing:
        u        : array of shape (nt, nx)
        coords   : {'x': x, 't': t}
        residual : pointwise PDE residual with the same shape as u
        t        : time array, ending exactly at final_time
    """

    if plan is None:
        plan = {}

    def _nested_get(dct, keys, default=None):
        cur = dct
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    def _plan_get(names, default=None):
        for name in names:
            if isinstance(plan, dict) and name in plan:
                return plan[name]
            val = _nested_get(plan, ["grid", name], None)
            if val is not None:
                return val
            val = _nested_get(plan, ["time_stepping", name], None)
            if val is not None:
                return val
        return default

    def _sech(z):
        return 1.0 / np.cosh(z)

    if not hasattr(np, "sech"):
        try:
            setattr(np, "sech", _sech)
        except Exception:
            pass

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = float(bounds["x"][0]), float(bounds["x"][1])
    else:
        x_min = float(domain.get("x_min", pde_spec.get("x_min", -20.0)))
        x_max = float(domain.get("x_max", pde_spec.get("x_max", 20.0)))

    if "t_span" in pde_spec:
        t0 = float(pde_spec["t_span"][0])
        tf = float(pde_spec["t_span"][1])
    else:
        t0 = 0.0
        tf = float(pde_spec.get("final_time", 1.0))

    if "final_time" in pde_spec:
        tf = float(pde_spec["final_time"])

    Lx = x_max - x_min

    nx = _plan_get(["nx", "N", "num_points", "spatial_points"], 512)
    nx = int(nx)
    if nx < 64:
        nx = 64
    if nx % 2:
        nx += 1

    dx = Lx / nx
    x = x_min + dx * np.arange(nx)

    dt_requested = _plan_get(["dt", "time_step"], None)
    if dt_requested is None:
        dt_target = 0.002
    else:
        dt_target = float(dt_requested)

    total_time = tf - t0
    if total_time <= 0:
        nsteps = 0
        dt = 0.0
        t = np.array([t0], dtype=float)
    else:
        nsteps = int(np.ceil(total_time / dt_target))
        nsteps = max(1, nsteps)
        dt = total_time / nsteps
        t = np.linspace(t0, tf, nsteps + 1)
        t[-1] = tf

    params = pde_spec.get("parameters", {})
    ic_expr = pde_spec.get("initial_condition", None)

    local_ns = {
        "x": x,
        "t": t0,
        "np": np,
        "sech": _sech,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "tanh": np.tanh,
        "sinh": np.sinh,
        "cosh": np.cosh,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "pi": np.pi,
    }
    for key, val in params.items():
        local_ns[key] = val

    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, local_ns)
        except Exception:
            c = float(params.get("c", 1.0))
            x0 = float(params.get("x0", 0.0))
            u0 = 0.5 * c * _sech(0.5 * np.sqrt(c) * (x - x0)) ** 2
    elif callable(ic_expr):
        u0 = ic_expr(x)
    else:
        c = float(params.get("c", 1.0))
        x0 = float(params.get("x0", 0.0))
        u0 = 0.5 * c * _sech(0.5 * np.sqrt(c) * (x - x0)) ** 2

    u0 = np.asarray(u0, dtype=float)
    if u0.shape == ():
        u0 = np.full(nx, float(u0), dtype=float)
    else:
        u0 = np.reshape(u0, (nx,))

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ik = 1j * k

    dealias_cutoff = (2.0 / 3.0) * np.max(np.abs(k))
    dealias_mask = np.abs(k) <= dealias_cutoff

    v = np.fft.fft(u0)
    v[~dealias_mask] = 0.0

    u_hist = np.empty((nsteps + 1, nx), dtype=float)
    u_hist[0] = np.fft.ifft(v).real

    if nsteps > 0:
        lin = 1j * k ** 3

        E = np.exp(dt * lin)
        E2 = np.exp(0.5 * dt * lin)

        m = 64
        roots = np.exp(1j * np.pi * (np.arange(1, m + 1) - 0.5) / m)
        LR = dt * lin[:, None] + roots[None, :]

        Q = dt * np.mean((np.exp(0.5 * LR) - 1.0) / LR, axis=1)
        f1 = dt * np.mean(
            (-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR ** 2)) / LR ** 3,
            axis=1,
        )
        f2 = dt * np.mean(
            (2.0 + LR + np.exp(LR) * (-2.0 + LR)) / LR ** 3,
            axis=1,
        )
        f3 = dt * np.mean(
            (-4.0 - 3.0 * LR - LR ** 2 + np.exp(LR) * (4.0 - LR)) / LR ** 3,
            axis=1,
        )

        def nonlinear(vhat):
            u = np.fft.ifft(vhat).real
            nhat = -3.0 * ik * np.fft.fft(u * u)
            nhat[~dealias_mask] = 0.0
            return nhat

        for n in range(1, nsteps + 1):
            Nv = nonlinear(v)
            a = E2 * v + Q * Nv
            Na = nonlinear(a)
            b = E2 * v + Q * Na
            Nb = nonlinear(b)
            c_stage = E2 * a + Q * (2.0 * Nb - Nv)
            Nc = nonlinear(c_stage)

            v = E * v + f1 * Nv + 2.0 * f2 * (Na + Nb) + f3 * Nc
            v[~dealias_mask] = 0.0

            u_hist[n] = np.fft.ifft(v).real

    uhat_hist = np.fft.fft(u_hist, axis=1)
    ux = np.fft.ifft(ik[None, :] * uhat_hist, axis=1).real
    uxxx = np.fft.ifft((ik[None, :] ** 3) * uhat_hist, axis=1).real

    ut = np.zeros_like(u_hist)
    if nsteps == 0:
        ut[:] = 0.0
    elif nsteps == 1:
        ut[0] = (u_hist[1] - u_hist[0]) / dt
        ut[1] = ut[0]
    else:
        ut[0] = (u_hist[1] - u_hist[0]) / dt
        ut[-1] = (u_hist[-1] - u_hist[-2]) / dt
        ut[1:-1] = (u_hist[2:] - u_hist[:-2]) / (2.0 * dt)

    residual = ut + 6.0 * u_hist * ux + uxxx

    return {
        "u": u_hist,
        "coords": {
            "x": x,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
