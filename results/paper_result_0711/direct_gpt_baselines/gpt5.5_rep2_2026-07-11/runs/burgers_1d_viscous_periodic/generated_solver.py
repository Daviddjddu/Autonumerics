import numpy as np

def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.01))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = float(bounds["x"][0]), float(bounds["x"][1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))

    if "t_span" in pde_spec:
        t0 = float(pde_spec["t_span"][0])
        tf = float(pde_spec.get("final_time", pde_spec["t_span"][1]))
    else:
        t0 = 0.0
        tf = float(pde_spec.get("final_time", 0.2))

    L = x_max - x_min

    nx = 512
    if isinstance(plan, dict):
        for key in ("nx", "N", "num_points", "spatial_points"):
            if key in plan:
                nx = int(plan[key])
                break
        if "grid" in plan and isinstance(plan["grid"], dict):
            for key in ("nx", "N", "num_points", "spatial_points"):
                if key in plan["grid"]:
                    nx = int(plan["grid"][key])
                    break

    nx = max(64, nx)
    if nx % 2:
        nx += 1

    x = x_min + L * np.arange(nx, dtype=float) / nx
    dx = L / nx

    init = pde_spec.get("initial_condition", "np.sin(2*np.pi*x)")
    if callable(init):
        u0 = np.asarray(init(x), dtype=float)
    elif isinstance(init, str):
        env = {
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
            "minimum": np.minimum,
            "maximum": np.maximum,
        }
        u0 = np.asarray(eval(init, {"__builtins__": {}}, env), dtype=float)
    else:
        u0 = np.asarray(init, dtype=float)

    if u0.shape == ():
        u0 = np.full(nx, float(u0), dtype=float)
    else:
        u0 = np.reshape(u0, (-1,))
        if u0.size != nx:
            xp = np.linspace(x_min, x_max, u0.size, endpoint=False)
            u0 = np.interp(x, xp, u0, period=L)

    mode_numbers = np.fft.fftfreq(nx) * nx
    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ik = 1j * k
    k2 = k * k
    dealias_mask = np.abs(mode_numbers) <= (nx // 3)

    def project(v):
        vh = np.fft.fft(v)
        vh[~dealias_mask] = 0.0
        return np.fft.ifft(vh).real

    def rhs(v):
        vh = np.fft.fft(v)
        vh[~dealias_mask] = 0.0

        qh = np.fft.fft(v * v)
        qh[~dealias_mask] = 0.0

        convection = -0.5 * np.fft.ifft(ik * qh).real
        diffusion = nu * np.fft.ifft(-k2 * vh).real
        return convection + diffusion

    u0 = project(u0)

    T = tf - t0
    if T <= 0.0:
        ux = np.fft.ifft(ik * np.fft.fft(u0)).real
        uxx = np.fft.ifft(-k2 * np.fft.fft(u0)).real
        residual = u0 * ux - nu * uxx
        return {
            "u": u0[None, :],
            "coords": {"x": x, "t": np.array([t0], dtype=float)},
            "t": np.array([t0], dtype=float),
            "residual": residual[None, :],
        }

    max_u0 = max(float(np.max(np.abs(u0))), 1.0e-12)
    k_cut = max(float(np.max(np.abs(k[dealias_mask]))), 1.0)

    dt_adv = 0.35 * dx / max_u0
    dt_diff = np.inf if nu <= 0.0 else 0.80 / (nu * k_cut * k_cut)
    dt_target = min(dt_adv, dt_diff)

    nsteps = int(np.ceil(T / dt_target))
    nsteps = max(1, nsteps)
    dt = T / nsteps

    t = np.linspace(t0, tf, nsteps + 1)
    t[0] = t0
    t[-1] = tf

    u_hist = np.empty((nsteps + 1, nx), dtype=float)
    u = u0.copy()
    u_hist[0] = u

    for n in range(nsteps):
        k1 = rhs(u)
        k2s = rhs(u + 0.5 * dt * k1)
        k3s = rhs(u + 0.5 * dt * k2s)
        k4 = rhs(u + dt * k3s)
        u = u + (dt / 6.0) * (k1 + 2.0 * k2s + 2.0 * k3s + k4)
        u = project(u)
        u_hist[n + 1] = u

    ut = np.empty_like(u_hist)
    if nsteps == 1:
        ut[0] = (u_hist[1] - u_hist[0]) / dt
        ut[1] = ut[0]
    elif nsteps == 2:
        ut[0] = (u_hist[1] - u_hist[0]) / dt
        ut[1] = (u_hist[2] - u_hist[0]) / (2.0 * dt)
        ut[2] = (u_hist[2] - u_hist[1]) / dt
    else:
        ut[0] = (-3.0 * u_hist[0] + 4.0 * u_hist[1] - u_hist[2]) / (2.0 * dt)
        ut[1:-1] = (u_hist[2:] - u_hist[:-2]) / (2.0 * dt)
        ut[-1] = (3.0 * u_hist[-1] - 4.0 * u_hist[-2] + u_hist[-3]) / (2.0 * dt)

    residual = np.empty_like(u_hist)
    for n in range(nsteps + 1):
        vh = np.fft.fft(u_hist[n])
        vh[~dealias_mask] = 0.0
        ux = np.fft.ifft(ik * vh).real
        uxx = np.fft.ifft(-k2 * vh).real
        residual[n] = ut[n] + u_hist[n] * ux - nu * uxx

    return {
        "u": u_hist,
        "coords": {"x": x, "t": t},
        "t": t,
        "residual": residual,
    }
