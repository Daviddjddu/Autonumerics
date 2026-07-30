import numpy as np


class _NumpyEvalProxy:
    @staticmethod
    def sech(z):
        return 1.0 / np.cosh(z)

    def __getattr__(self, name):
        return getattr(np, name)


def solve_pde(pde_spec, plan):
    if pde_spec is None:
        pde_spec = {}
    if plan is None:
        plan = {}

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = float(bounds["x"][0]), float(bounds["x"][1])
    else:
        x_min = float(domain.get("x_min", -20.0))
        x_max = float(domain.get("x_max", 20.0))

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    def _nested_get(d, keys):
        cur = d
        for k in keys:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return None
        return cur

    nx_from_plan = None
    for key in ("nx", "N", "num_points", "grid_points", "spatial_points"):
        if isinstance(plan, dict) and key in plan:
            nx_from_plan = plan[key]
            break
    if nx_from_plan is None:
        for keys in (
            ("space_discretization", "nx"),
            ("space_discretization", "N"),
            ("grid", "nx"),
            ("grid", "N"),
        ):
            val = _nested_get(plan, keys)
            if val is not None:
                nx_from_plan = val
                break

    length = x_max - x_min
    if nx_from_plan is not None:
        nx = int(nx_from_plan)
    else:
        target_dx = 0.08
        nx_est = max(256, int(np.ceil(abs(length) / target_dx)))
        nx = 1 << int(np.ceil(np.log2(nx_est)))
        nx = min(max(nx, 256), 2048)
    if nx < 16:
        nx = 16
    if nx % 2:
        nx += 1

    x = np.linspace(x_min, x_max, nx, endpoint=False)
    dx = length / nx

    params = dict(pde_spec.get("parameters", {}))
    init_expr = pde_spec.get("initial_condition", None)

    if init_expr is None:
        c = float(params.get("c", 1.0))
        x0 = float(params.get("x0", 0.0))
        u0 = 0.5 * c * (1.0 / np.cosh(0.5 * np.sqrt(c) * (x - x0))) ** 2
    else:
        local_env = {"np": _NumpyEvalProxy(), "x": x}
        local_env.update(params)
        try:
            u0 = eval(init_expr, {"__builtins__": {}}, local_env)
        except Exception:
            c = float(params.get("c", 1.0))
            x0 = float(params.get("x0", 0.0))
            u0 = 0.5 * c * (1.0 / np.cosh(0.5 * np.sqrt(c) * (x - x0))) ** 2

    u0 = np.asarray(u0, dtype=float)
    if u0.shape == ():
        u0 = np.full(nx, float(u0))
    else:
        u0 = np.reshape(u0, (nx,))

    total_time = tf - t0
    if total_time == 0.0:
        t = np.array([t0], dtype=float)
        u = u0[None, :].copy()
        residual = np.zeros_like(u)
        return {"u": u, "coords": {"x": x, "t": t}, "t": t, "residual": residual}

    nt_from_plan = None
    for key in ("nt", "num_steps", "time_steps", "nsteps"):
        if isinstance(plan, dict) and key in plan:
            nt_from_plan = plan[key]
            break
    if nt_from_plan is None:
        for keys in (
            ("time_stepping", "nt"),
            ("time_stepping", "num_steps"),
            ("time_stepping", "nsteps"),
        ):
            val = _nested_get(plan, keys)
            if val is not None:
                nt_from_plan = val
                break

    if nt_from_plan is not None:
        nsteps = max(1, int(nt_from_plan))
    else:
        umax = max(float(np.max(np.abs(u0))), 1.0e-12)
        dt_adv = 0.25 * abs(dx) / (6.0 * umax + 1.0e-14)
        dt_target = min(0.002, dt_adv)
        nsteps = max(1, int(np.ceil(abs(total_time) / dt_target)))

    dt = total_time / nsteps
    t = np.linspace(t0, tf, nsteps + 1)
    t[-1] = tf

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    mode_numbers = np.fft.fftfreq(nx) * nx
    dealias = np.abs(mode_numbers) <= (nx / 3.0)

    L = 1j * k**3
    E = np.exp(dt * L)
    E2 = np.exp(0.5 * dt * L)

    m = 64
    r = np.exp(2j * np.pi * (np.arange(1, m + 1) - 0.5) / m)
    LR = dt * L[:, None] + r[None, :]

    Q = dt * np.mean((np.exp(0.5 * LR) - 1.0) / LR, axis=1)
    f1 = dt * np.mean(
        (-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR**2)) / LR**3,
        axis=1,
    )
    f2 = dt * np.mean(
        (2.0 + LR + np.exp(LR) * (-2.0 + LR)) / LR**3,
        axis=1,
    )
    f3 = dt * np.mean(
        (-4.0 - 3.0 * LR - LR**2 + np.exp(LR) * (4.0 - LR)) / LR**3,
        axis=1,
    )

    def nonlinear(vhat):
        uphys = np.fft.ifft(vhat).real
        nhat = -3.0j * k * np.fft.fft(uphys * uphys)
        nhat[~dealias] = 0.0
        return nhat

    u = np.empty((nsteps + 1, nx), dtype=float)
    u[0] = u0

    v = np.fft.fft(u0)
    v[~dealias] = 0.0

    for n in range(nsteps):
        Nv = nonlinear(v)
        a = E2 * v + Q * Nv
        Na = nonlinear(a)
        b = E2 * v + Q * Na
        Nb = nonlinear(b)
        c = E2 * a + Q * (2.0 * Nb - Nv)
        Nc = nonlinear(c)
        v = E * v + f1 * Nv + 2.0 * f2 * (Na + Nb) + f3 * Nc
        v[~dealias] = 0.0
        u[n + 1] = np.fft.ifft(v).real

    uhat_all = np.fft.fft(u, axis=1)
    ux = np.fft.ifft((1j * k)[None, :] * uhat_all, axis=1).real
    uxxx = np.fft.ifft(((1j * k) ** 3)[None, :] * uhat_all, axis=1).real

    ut = np.empty_like(u)
    if nsteps == 1:
        ut[0] = (u[1] - u[0]) / dt
        ut[1] = ut[0]
    elif nsteps == 2:
        ut[0] = (u[1] - u[0]) / dt
        ut[1] = (u[2] - u[0]) / (2.0 * dt)
        ut[2] = (u[2] - u[1]) / dt
    else:
        ut[1:-1] = (u[2:] - u[:-2]) / (2.0 * dt)
        ut[0] = (-3.0 * u[0] + 4.0 * u[1] - u[2]) / (2.0 * dt)
        ut[-1] = (3.0 * u[-1] - 4.0 * u[-2] + u[-3]) / (2.0 * dt)

    residual = ut + 6.0 * u * ux + uxxx

    return {
        "u": u,
        "coords": {"x": x, "t": t},
        "t": t,
        "residual": residual,
    }
