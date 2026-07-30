import numpy as np


def solve_pde(pde_spec, plan=None):
    if plan is None:
        plan = {}

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = float(bounds["x"][0]), float(bounds["x"][1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))
    T = tf - t0

    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", params.get("viscosity", 0.01)))

    nx = int(plan.get("nx", plan.get("N", 256)) if isinstance(plan, dict) else 256)
    nx = max(64, nx)
    if nx % 2 != 0:
        nx += 1

    Lx = x_max - x_min
    dx = Lx / nx
    x = x_min + dx * np.arange(nx, dtype=float)

    ic = pde_spec.get("initial_condition", "np.sin(2*np.pi*x)")

    def _eval_initial_condition(expr, x_array):
        if callable(expr):
            return np.asarray(expr(x_array), dtype=float)
        if isinstance(expr, (int, float)):
            return np.full_like(x_array, float(expr), dtype=float)
        safe = {
            "np": np,
            "x": x_array,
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
        return np.asarray(eval(str(expr), {"__builtins__": {}}, safe), dtype=float)

    u0 = _eval_initial_condition(ic, x)
    if u0.shape == ():
        u0 = np.full(nx, float(u0), dtype=float)
    u0 = np.asarray(u0, dtype=float).reshape(nx)

    if T == 0.0:
        t = np.array([t0], dtype=float)
        k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
        uhat = np.fft.fft(u0)
        ux = np.real(np.fft.ifft(1j * k * uhat))
        uxx = np.real(np.fft.ifft(-(k ** 2) * uhat))
        residual = (u0 * ux - nu * uxx)[None, :]
        return {
            "u": u0[None, :],
            "coords": {"x": x, "t": t},
            "t": t,
            "residual": residual,
        }

    max_u0 = float(np.max(np.abs(u0))) if u0.size else 1.0
    max_u0 = max(max_u0, 1.0e-12)

    dt_target = min(2.0e-4, 0.20 * dx / max_u0)
    n_steps = max(1, int(np.ceil(abs(T) / dt_target)))
    dt = T / n_steps

    t = np.linspace(t0, tf, n_steps + 1, dtype=float)
    t[0] = t0
    t[-1] = tf

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    mode_index = np.fft.fftfreq(nx) * nx
    dealias = np.abs(mode_index) <= (nx / 3.0)

    Lop = -nu * (k ** 2)
    z = dt * Lop

    E = np.exp(z)
    E2 = np.exp(z / 2.0)

    M = 32
    r = np.exp(1j * np.pi * (np.arange(1, M + 1, dtype=float) - 0.5) / M)
    LR = z[:, None] + r[None, :]

    Q = dt * np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1)
    f1 = dt * np.mean(
        (-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR ** 2)) / (LR ** 3),
        axis=1,
    )
    f2 = dt * np.mean(
        (2.0 + LR + np.exp(LR) * (-2.0 + LR)) / (LR ** 3),
        axis=1,
    )
    f3 = dt * np.mean(
        (-4.0 - 3.0 * LR - LR ** 2 + np.exp(LR) * (4.0 - LR)) / (LR ** 3),
        axis=1,
    )

    def nonlinear_hat(vhat):
        u_phys = np.real(np.fft.ifft(vhat))
        w_hat = np.fft.fft(u_phys * u_phys)
        w_hat = w_hat * dealias
        return -0.5j * k * w_hat

    u_hist = np.empty((n_steps + 1, nx), dtype=float)
    u_hist[0] = u0

    v = np.fft.fft(u0)

    for n in range(1, n_steps + 1):
        Nv = nonlinear_hat(v)

        a = E2 * v + Q * Nv
        Na = nonlinear_hat(a)

        b = E2 * v + Q * Na
        Nb = nonlinear_hat(b)

        c = E2 * a + Q * (2.0 * Nb - Nv)
        Nc = nonlinear_hat(c)

        v = E * v + f1 * Nv + 2.0 * f2 * (Na + Nb) + f3 * Nc

        u_real = np.real(np.fft.ifft(v))
        v = np.fft.fft(u_real)
        u_hist[n] = u_real

    residual = np.empty_like(u_hist)

    if n_steps == 1:
        ut = np.empty_like(u_hist)
        ut[0] = (u_hist[1] - u_hist[0]) / dt
        ut[1] = ut[0]
    else:
        ut = np.empty_like(u_hist)
        ut[1:-1] = (u_hist[2:] - u_hist[:-2]) / (2.0 * dt)
        ut[0] = (-3.0 * u_hist[0] + 4.0 * u_hist[1] - u_hist[2]) / (2.0 * dt)
        ut[-1] = (3.0 * u_hist[-1] - 4.0 * u_hist[-2] + u_hist[-3]) / (2.0 * dt)

    for n in range(n_steps + 1):
        uh = np.fft.fft(u_hist[n])
        ux = np.real(np.fft.ifft(1j * k * uh))
        uxx = np.real(np.fft.ifft(-(k ** 2) * uh))
        residual[n] = ut[n] + u_hist[n] * ux - nu * uxx

    return {
        "u": u_hist,
        "coords": {"x": x, "t": t},
        "t": t,
        "residual": residual,
    }
