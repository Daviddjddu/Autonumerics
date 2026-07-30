import numpy as np


def solve_pde(pde_spec, plan):
    def sech(z):
        return 1.0 / np.cosh(z)

    class _NPWrapper:
        def __getattr__(self, name):
            if name == "sech":
                return sech
            return getattr(np, name)

    def _initial_condition(expr, x, params):
        local_ns = {"x": x, "np": _NPWrapper(), "sech": sech}
        if isinstance(params, dict):
            local_ns.update(params)
        try:
            u0 = eval(expr, {"__builtins__": {}}, local_ns)
            return np.asarray(u0, dtype=float)
        except Exception:
            c = float(params.get("c", 1.0)) if isinstance(params, dict) else 1.0
            x0 = float(params.get("x0", 0.0)) if isinstance(params, dict) else 0.0
            return 0.5 * c * sech(0.5 * np.sqrt(c) * (x - x0)) ** 2

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    xb = bounds.get("x", [domain.get("x_min", -20.0), domain.get("x_max", 20.0)])
    x_min, x_max = float(xb[0]), float(xb[1])
    length = x_max - x_min

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    if isinstance(plan, dict):
        nx = int(plan.get("nx", plan.get("num_points", 512)))
        requested_dt = plan.get("dt", None)
    else:
        nx = 512
        requested_dt = None

    nx = max(64, nx)
    if nx % 2:
        nx += 1

    x = x_min + length * np.arange(nx) / nx
    dx = length / nx

    if requested_dt is None:
        base_dt = 1.0e-3
    else:
        base_dt = float(requested_dt)

    total_time = tf - t0
    if total_time <= 0.0:
        nsteps = 0
        dt = 0.0
        t = np.array([t0], dtype=float)
    else:
        nsteps = max(1, int(np.ceil(total_time / base_dt)))
        dt = total_time / nsteps
        t = np.linspace(t0, tf, nsteps + 1)

    params = pde_spec.get("parameters", {})
    ic_expr = pde_spec.get("initial_condition", "")
    u0 = _initial_condition(ic_expr, x, params)
    if u0.shape == ():
        u0 = np.full(nx, float(u0))
    u0 = np.asarray(u0, dtype=float).reshape(nx)

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    L = 1j * k ** 3

    kmax = np.max(np.abs(k))
    dealias = np.abs(k) <= (2.0 / 3.0) * kmax

    u_hist = np.empty((nsteps + 1, nx), dtype=float)
    u_hist[0] = u0

    if nsteps > 0:
        v = np.fft.fft(u0)

        E = np.exp(dt * L)
        E2 = np.exp(0.5 * dt * L)

        m = 64
        r = np.exp(1j * np.pi * ((np.arange(1, m + 1) - 0.5) / m))
        LR = dt * L[:, None] + r[None, :]

        Q = dt * np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1)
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
            up = np.fft.ifft(vhat).real
            nhat = -3.0j * k * np.fft.fft(up * up)
            nhat = nhat * dealias
            return nhat

        for n in range(1, nsteps + 1):
            Nv = nonlinear(v)
            a = E2 * v + Q * Nv
            Na = nonlinear(a)
            b = E2 * v + Q * Na
            Nb = nonlinear(b)
            c = E2 * a + Q * (2.0 * Nb - Nv)
            Nc = nonlinear(c)

            v = E * v + f1 * Nv + 2.0 * f2 * (Na + Nb) + f3 * Nc
            v = v * dealias
            u_hist[n] = np.fft.ifft(v).real

    uhat_hist = np.fft.fft(u_hist, axis=1)
    ux = np.fft.ifft((1j * k)[None, :] * uhat_hist, axis=1).real
    uxxx = np.fft.ifft(((1j * k) ** 3)[None, :] * uhat_hist, axis=1).real

    ut = np.zeros_like(u_hist)
    if nsteps == 0:
        ut[0] = -6.0 * u_hist[0] * ux[0] - uxxx[0]
    elif nsteps == 1:
        ut[0] = (u_hist[1] - u_hist[0]) / dt
        ut[1] = ut[0]
    else:
        ut[1:-1] = (u_hist[2:] - u_hist[:-2]) / (2.0 * dt)
        ut[0] = (-3.0 * u_hist[0] + 4.0 * u_hist[1] - u_hist[2]) / (2.0 * dt)
        ut[-1] = (3.0 * u_hist[-1] - 4.0 * u_hist[-2] + u_hist[-3]) / (2.0 * dt)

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
