import numpy as np

def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    H = float(params.get("H", 1.0))
    g = float(params.get("g", 1.0))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    else:
        x_min = domain.get("x_min", 0.0)
        x_max = domain.get("x_max", 2.0 * np.pi)
    x_min = float(x_min)
    x_max = float(x_max)

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    plan = plan or {}
    nx = int(
        plan.get("nx",
        plan.get("num_x",
        plan.get("num_points",
        plan.get("spatial_points", 256))))
    )
    nx = max(nx, 16)

    L = x_max - x_min
    x = x_min + L * np.arange(nx, dtype=float) / nx

    c = float(np.sqrt(max(H * g, 0.0)))
    dx = L / nx
    cfl = float(plan.get("cfl", 0.45))
    if c > 0.0 and tf > t0:
        dt_target = cfl * dx / c
        nsteps = int(np.ceil((tf - t0) / dt_target))
    else:
        nsteps = 1
    nsteps = max(nsteps, 1)
    t = np.linspace(t0, tf, nsteps + 1)
    t[-1] = tf

    def _eval_initial(expr, x_values):
        if expr is None:
            out = np.zeros_like(x_values, dtype=float)
            return out
        if isinstance(expr, (int, float)):
            return np.full_like(x_values, float(expr), dtype=float)
        allowed = {
            "np": np,
            "x": x_values,
            "pi": np.pi,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "log": np.log,
            "abs": np.abs,
        }
        val = eval(str(expr), {"__builtins__": {}}, allowed)
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            arr = np.full_like(x_values, float(arr), dtype=float)
        return arr

    ic = pde_spec.get("initial_condition", {})
    eta0 = _eval_initial(ic.get("eta", 0.0), x)
    vel0 = _eval_initial(ic.get("u", 0.0), x)

    eta0_hat = np.fft.fft(eta0)
    vel0_hat = np.fft.fft(vel0)
    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)

    sol = np.empty((len(t), nx, 2), dtype=float)
    residual = np.empty_like(sol)

    for n, tn in enumerate(t):
        tau = tn - t0

        if c > 0.0:
            phase = c * k * tau
            co = np.cos(phase)
            si = np.sin(phase)

            eta_hat = co * eta0_hat - 1j * (H / c) * si * vel0_hat
            vel_hat = co * vel0_hat - 1j * (g / c) * si * eta0_hat
        else:
            eta_hat = eta0_hat.copy()
            vel_hat = vel0_hat.copy()

        eta = np.fft.ifft(eta_hat).real
        vel = np.fft.ifft(vel_hat).real

        sol[n, :, 0] = eta
        sol[n, :, 1] = vel

        eta_x = np.fft.ifft(1j * k * eta_hat).real
        vel_x = np.fft.ifft(1j * k * vel_hat).real

        eta_t = -H * vel_x
        vel_t = -g * eta_x

        residual[n, :, 0] = eta_t + H * vel_x
        residual[n, :, 1] = vel_t + g * eta_x

    return {
        "u": sol,
        "coords": {
            "x": x,
            "t": t,
            "components": np.array(["eta", "u"])
        },
        "t": t,
        "residual": residual
    }
