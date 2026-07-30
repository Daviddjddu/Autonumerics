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

    user_nx = None
    user_dt = None
    user_cfl = None
    if isinstance(plan, dict):
        for key in ("nx", "num_x", "n_x", "spatial_points"):
            if key in plan:
                user_nx = int(plan[key])
        ts = plan.get("time_stepping", {})
        if isinstance(ts, dict):
            for key in ("dt", "time_step"):
                if key in ts:
                    user_dt = float(ts[key])
            for key in ("cfl", "CFL"):
                if key in ts:
                    user_cfl = float(ts[key])
            for key in ("nx", "num_x", "n_x", "spatial_points"):
                if key in ts:
                    user_nx = int(ts[key])

    L = x_max - x_min
    nx = user_nx if user_nx is not None else 256
    nx = max(16, int(nx))
    if nx % 2 == 1:
        nx += 1

    x = x_min + L * np.arange(nx, dtype=float) / nx
    dx = L / nx

    wave_speed = np.sqrt(abs(g * H))
    if wave_speed == 0.0:
        wave_speed = 1.0

    if user_dt is not None and user_dt > 0.0:
        nt = max(1, int(np.ceil((tf - t0) / user_dt)))
    else:
        cfl = float(user_cfl) if user_cfl is not None else 0.20
        dt_target = cfl * dx / wave_speed
        nt = max(1, int(np.ceil((tf - t0) / dt_target)))

    t = np.linspace(t0, tf, nt + 1)
    dt = (tf - t0) / nt if nt > 0 else 0.0

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)

    def spectral_derivative(f):
        return np.fft.ifft(1j * k * np.fft.fft(f, axis=-1), axis=-1).real

    def eval_initial(expr):
        if isinstance(expr, (int, float, np.integer, np.floating)):
            arr = np.asarray(expr, dtype=float)
        else:
            env = {
                "np": np,
                "x": x,
                "H": H,
                "g": g,
                "pi": np.pi,
                "sin": np.sin,
                "cos": np.cos,
                "tan": np.tan,
                "exp": np.exp,
                "sqrt": np.sqrt,
            }
            arr = np.asarray(eval(str(expr), {"__builtins__": {}}, env), dtype=float)
        if arr.shape == ():
            arr = np.full_like(x, float(arr))
        return np.asarray(arr, dtype=float)

    ic = pde_spec.get("initial_condition", {})
    eta0 = eval_initial(ic.get("eta", 0.0))
    vel0 = eval_initial(ic.get("u", 0.0))

    eta0 = np.asarray(eta0, dtype=float).reshape(-1)
    vel0 = np.asarray(vel0, dtype=float).reshape(-1)
    if eta0.size != nx:
        eta0 = np.resize(eta0, nx)
    if vel0.size != nx:
        vel0 = np.resize(vel0, nx)

    sol = np.empty((2, nt + 1, nx), dtype=float)
    sol[0, 0, :] = eta0
    sol[1, 0, :] = vel0

    def rhs(state):
        eta = state[0]
        vel = state[1]
        eta_x = spectral_derivative(eta)
        vel_x = spectral_derivative(vel)
        out = np.empty_like(state)
        out[0] = -H * vel_x
        out[1] = -g * eta_x
        return out

    state = np.empty((2, nx), dtype=float)
    state[0] = eta0
    state[1] = vel0

    for n in range(nt):
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * dt * k1)
        k3 = rhs(state + 0.5 * dt * k2)
        k4 = rhs(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        sol[:, n + 1, :] = state

    residual = np.empty_like(sol)

    if nt >= 2:
        time_deriv = np.empty_like(sol)
        time_deriv[:, 1:-1, :] = (sol[:, 2:, :] - sol[:, :-2, :]) / (2.0 * dt)
        time_deriv[:, 0, :] = (-3.0 * sol[:, 0, :] + 4.0 * sol[:, 1, :] - sol[:, 2, :]) / (2.0 * dt)
        time_deriv[:, -1, :] = (3.0 * sol[:, -1, :] - 4.0 * sol[:, -2, :] + sol[:, -3, :]) / (2.0 * dt)
    elif nt == 1:
        time_deriv = np.empty_like(sol)
        time_deriv[:, 0, :] = (sol[:, 1, :] - sol[:, 0, :]) / dt
        time_deriv[:, 1, :] = time_deriv[:, 0, :]
    else:
        time_deriv = np.zeros_like(sol)

    for n in range(nt + 1):
        eta_x = spectral_derivative(sol[0, n, :])
        vel_x = spectral_derivative(sol[1, n, :])
        residual[0, n, :] = time_deriv[0, n, :] + H * vel_x
        residual[1, n, :] = time_deriv[1, n, :] + g * eta_x

    t[-1] = tf

    return {
        "u": sol,
        "coords": {
            "t": t,
            "x": x,
            "fields": np.array(["eta", "u"])
        },
        "t": t,
        "residual": residual
    }
