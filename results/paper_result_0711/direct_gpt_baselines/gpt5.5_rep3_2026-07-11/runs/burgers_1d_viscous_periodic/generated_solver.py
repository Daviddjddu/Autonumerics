import numpy as np

def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.01))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    else:
        x_min = domain.get("x_min", 0.0)
        x_max = domain.get("x_max", 1.0)
    x_min = float(x_min)
    x_max = float(x_max)
    L = x_max - x_min

    if "t_span" in pde_spec:
        t0, tf = pde_spec["t_span"]
    else:
        t0 = 0.0
        tf = pde_spec.get("final_time", 0.2)
    t0 = float(t0)
    tf = float(pde_spec.get("final_time", tf))
    T = tf - t0

    nx = None
    if isinstance(plan, dict):
        nx = plan.get("nx", None)
        if nx is None:
            nx = plan.get("spatial_points", None)
        ts = plan.get("time_stepping", {})
        if isinstance(ts, dict) and nx is None:
            nx = ts.get("nx", None)
    if nx is None:
        nx = 256
    nx = int(nx)
    nx = max(64, nx)

    dx = L / nx
    x = x_min + dx * np.arange(nx, dtype=float)

    init = pde_spec.get("initial_condition", "np.sin(2*np.pi*x)")
    local_ns = {"np": np, "x": x, "t": t0}
    local_ns.update(params)
    if callable(init):
        u0 = np.asarray(init(x), dtype=float)
    elif isinstance(init, str):
        u0 = np.asarray(eval(init, {"__builtins__": {}}, local_ns), dtype=float)
    else:
        u0 = np.asarray(init, dtype=float)
        if u0.shape == ():
            u0 = np.full(nx, float(u0))
    if u0.shape != (nx,):
        u0 = np.resize(u0, nx).astype(float)

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    k2 = k * k
    mode_numbers = np.fft.fftfreq(nx) * nx
    dealias_mask = np.abs(mode_numbers) > (nx / 3.0)

    umax0 = max(float(np.max(np.abs(u0))), 1.0e-12)
    dt_adv = 0.25 * dx / umax0
    if nu > 0.0:
        max_k2 = float(np.max(k2))
        dt_diff = 1.0 / max(nu * max_k2, 1.0e-14)
    else:
        dt_diff = np.inf

    dt_target = min(dt_adv, dt_diff)
    if not np.isfinite(dt_target) or dt_target <= 0.0:
        dt_target = T / 1000.0 if T > 0.0 else 1.0

    if isinstance(plan, dict):
        ts = plan.get("time_stepping", {})
        if isinstance(ts, dict):
            if "dt" in ts:
                dt_target = min(dt_target, float(ts["dt"]))
            if "num_steps" in ts:
                dt_target = T / max(1, int(ts["num_steps"]))

    nt = max(1, int(np.ceil(T / dt_target))) if T > 0.0 else 0
    dt = T / nt if nt > 0 else 0.0
    t = t0 + dt * np.arange(nt + 1, dtype=float)
    if nt > 0:
        t[-1] = tf

    def rhs(u):
        uhat = np.fft.fft(u)

        q = 0.5 * u * u
        qhat = np.fft.fft(q)
        qhat[dealias_mask] = 0.0
        adv_x = np.fft.ifft(1j * k * qhat).real

        diff = np.fft.ifft(-nu * k2 * uhat).real
        return -adv_x + diff

    u_hist = np.empty((nt + 1, nx), dtype=float)
    u = u0.copy()
    u_hist[0] = u

    for n in range(nt):
        k1 = rhs(u)
        k2r = rhs(u + 0.5 * dt * k1)
        k3r = rhs(u + 0.5 * dt * k2r)
        k4 = rhs(u + dt * k3r)
        u = u + (dt / 6.0) * (k1 + 2.0 * k2r + 2.0 * k3r + k4)

        mean_initial = np.mean(u0)
        u = u - np.mean(u) + mean_initial

        u_hist[n + 1] = u

    residual = np.zeros_like(u_hist)

    if nt > 0:
        ut = np.zeros_like(u_hist)
        if nt >= 2:
            ut[1:-1] = (u_hist[2:] - u_hist[:-2]) / (2.0 * dt)
            ut[0] = (-3.0 * u_hist[0] + 4.0 * u_hist[1] - u_hist[2]) / (2.0 * dt)
            ut[-1] = (3.0 * u_hist[-1] - 4.0 * u_hist[-2] + u_hist[-3]) / (2.0 * dt)
        else:
            ut[0] = (u_hist[1] - u_hist[0]) / dt
            ut[1] = ut[0]

        Uhat = np.fft.fft(u_hist, axis=1)
        ux = np.fft.ifft((1j * k)[None, :] * Uhat, axis=1).real
        uxx = np.fft.ifft((-k * k)[None, :] * Uhat, axis=1).real
        residual = ut + u_hist * ux - nu * uxx

    return {
        "u": u_hist,
        "coords": {
            "x": x,
            "t": t
        },
        "t": t,
        "residual": residual
    }
