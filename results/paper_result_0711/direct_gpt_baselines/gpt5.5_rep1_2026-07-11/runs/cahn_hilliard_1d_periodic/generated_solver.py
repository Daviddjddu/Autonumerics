import numpy as np


def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.01))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    else:
        x_min = domain.get("x_min", 0.0)
        x_max = domain.get("x_max", 1.0)
    x_min = float(x_min)
    x_max = float(x_max)
    length = x_max - x_min

    if "t_span" in pde_spec:
        t0, tf = pde_spec["t_span"]
    else:
        t0 = 0.0
        tf = pde_spec.get("final_time", 0.1)
    t0 = float(t0)
    tf = float(pde_spec.get("final_time", tf))

    N = int(plan.get("N", plan.get("nx", 256)) if isinstance(plan, dict) else 256)
    N = max(32, N)
    if N % 2:
        N += 1

    x = x_min + length * np.arange(N, dtype=float) / N
    dx = length / N

    dt_target = float(plan.get("dt", 1.0e-4) if isinstance(plan, dict) else 1.0e-4)
    if tf == t0:
        nsteps = 0
        dt = 0.0
    else:
        nsteps = max(1, int(np.ceil(abs(tf - t0) / dt_target)))
        dt = (tf - t0) / nsteps

    t = np.linspace(t0, tf, nsteps + 1)

    ic = pde_spec.get("initial_condition", "0.0*x")
    namespace = {
        "np": np,
        "x": x,
        "pi": np.pi,
        "eps": eps,
    }
    namespace.update(params)
    try:
        u0 = np.asarray(eval(ic, {"__builtins__": {}}, namespace), dtype=float)
        if u0.shape == ():
            u0 = np.full_like(x, float(u0))
    except Exception:
        u0 = np.zeros_like(x, dtype=float)
    u0 = np.asarray(u0, dtype=float).reshape(N)

    k = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    k2 = k * k
    k4 = k2 * k2

    L = -(eps * eps * k4 + k2)

    fft_freq_index = np.fft.fftfreq(N) * N
    dealias_mask = np.abs(fft_freq_index) <= (N // 3)

    def nonlinear_hat(vhat):
        u_phys = np.fft.ifft(vhat).real
        nhat = k2 * np.fft.fft(u_phys ** 3)
        nhat[~dealias_mask] = 0.0
        nhat[0] = 0.0
        return nhat

    u = np.empty((nsteps + 1, N), dtype=float)
    u[0] = u0

    v = np.fft.fft(u0)
    v[~dealias_mask] = 0.0

    if nsteps > 0:
        E = np.exp(dt * L)
        E2 = np.exp(0.5 * dt * L)

        M = 32
        r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
        LR = dt * L[:, None] + r[None, :]

        Q = dt * np.mean((np.exp(0.5 * LR) - 1.0) / LR, axis=1)
        f1 = dt * np.mean(
            (-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR * LR)) / (LR ** 3),
            axis=1,
        )
        f2 = dt * np.mean(
            (2.0 + LR + np.exp(LR) * (-2.0 + LR)) / (LR ** 3),
            axis=1,
        )
        f3 = dt * np.mean(
            (-4.0 - 3.0 * LR - LR * LR + np.exp(LR) * (4.0 - LR)) / (LR ** 3),
            axis=1,
        )

        E = E.astype(complex)
        E2 = E2.astype(complex)

        for n in range(1, nsteps + 1):
            Nv = nonlinear_hat(v)
            a = E2 * v + Q * Nv
            Na = nonlinear_hat(a)
            b = E2 * v + Q * Na
            Nb = nonlinear_hat(b)
            c = E2 * a + Q * (2.0 * Nb - Nv)
            Nc = nonlinear_hat(c)

            v = E * v + f1 * Nv + 2.0 * f2 * (Na + Nb) + f3 * Nc
            v[~dealias_mask] = 0.0
            v[0] = np.fft.fft(u0)[0]

            u[n] = np.fft.ifft(v).real

    if nsteps == 0:
        residual = np.zeros_like(u)
    else:
        if nsteps >= 2:
            ut = np.empty_like(u)
            ut[1:-1] = (u[2:] - u[:-2]) / (t[2:, None] - t[:-2, None])
            ut[0] = (-3.0 * u[0] + 4.0 * u[1] - u[2]) / (t[2] - t[0])
            ut[-1] = (3.0 * u[-1] - 4.0 * u[-2] + u[-3]) / (t[-1] - t[-3])
        else:
            ut = np.empty_like(u)
            ut[0] = (u[1] - u[0]) / dt
            ut[1] = ut[0]

        Uhat = np.fft.fft(u, axis=1)
        uxxxx = np.fft.ifft(k4[None, :] * Uhat, axis=1).real

        f = u ** 3 - u
        Fhat = np.fft.fft(f, axis=1)
        fxx = np.fft.ifft(-k2[None, :] * Fhat, axis=1).real

        residual = ut + eps * eps * uxxxx + fxx

    return {
        "u": u,
        "coords": {
            "x": x,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
