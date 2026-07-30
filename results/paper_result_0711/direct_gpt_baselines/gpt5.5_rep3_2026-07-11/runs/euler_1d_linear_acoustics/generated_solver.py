import numpy as np

def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))
    Z = rho0 * c

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    else:
        x_min = domain.get("x_min", 0.0)
        x_max = domain.get("x_max", 2.0 * np.pi)
    x_min = float(x_min)
    x_max = float(x_max)
    L = x_max - x_min

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    Nx = int(plan.get("Nx", plan.get("nx", 256)) if isinstance(plan, dict) else 256)
    Nt = int(plan.get("Nt", plan.get("nt", 401)) if isinstance(plan, dict) else 401)

    Nx = max(Nx, 16)
    Nt = max(Nt, 2)

    x = x_min + L * np.arange(Nx, dtype=float) / Nx
    t = np.linspace(t0, tf, Nt)

    dx = L / Nx
    k = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)

    def _evaluate_initial(expr, x_values):
        if expr is None:
            return np.zeros_like(x_values, dtype=float)
        if isinstance(expr, (int, float, np.number)):
            return np.full_like(x_values, float(expr), dtype=float)
        if isinstance(expr, str):
            namespace = {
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
                "rho0": rho0,
                "c": c,
            }
            namespace.update(params)
            val = eval(expr, {"__builtins__": {}}, namespace)
            arr = np.asarray(val, dtype=float)
            if arr.shape == ():
                arr = np.full_like(x_values, float(arr), dtype=float)
            return arr
        arr = np.asarray(expr, dtype=float)
        if arr.shape == ():
            return np.full_like(x_values, float(arr), dtype=float)
        if arr.shape != x_values.shape:
            return np.resize(arr, x_values.shape).astype(float)
        return arr.astype(float)

    ic = pde_spec.get("initial_condition", {})
    p0 = _evaluate_initial(ic.get("p", 0.0), x)
    v0 = _evaluate_initial(ic.get("u", 0.0), x)

    r_plus0 = p0 + Z * v0
    r_minus0 = p0 - Z * v0

    r_plus0_hat = np.fft.fft(r_plus0)
    r_minus0_hat = np.fft.fft(r_minus0)

    sol = np.empty((2, Nt, Nx), dtype=float)
    residual = np.empty_like(sol)

    for n, tn in enumerate(t):
        tau = tn - t0

        phase_plus = np.exp(-1j * c * k * tau)
        phase_minus = np.exp(1j * c * k * tau)

        rp_hat = r_plus0_hat * phase_plus
        rm_hat = r_minus0_hat * phase_minus

        rp = np.fft.ifft(rp_hat).real
        rm = np.fft.ifft(rm_hat).real

        p = 0.5 * (rp + rm)
        v = (rp - rm) / (2.0 * Z)

        sol[0, n, :] = p
        sol[1, n, :] = v

        rp_x_hat = 1j * k * rp_hat
        rm_x_hat = 1j * k * rm_hat
        rp_t_hat = -1j * c * k * rp_hat
        rm_t_hat = 1j * c * k * rm_hat

        rp_x = np.fft.ifft(rp_x_hat).real
        rm_x = np.fft.ifft(rm_x_hat).real
        rp_t = np.fft.ifft(rp_t_hat).real
        rm_t = np.fft.ifft(rm_t_hat).real

        p_x = 0.5 * (rp_x + rm_x)
        v_x = (rp_x - rm_x) / (2.0 * Z)
        p_t = 0.5 * (rp_t + rm_t)
        v_t = (rp_t - rm_t) / (2.0 * Z)

        residual[0, n, :] = p_t + (c ** 2) * rho0 * v_x
        residual[1, n, :] = v_t + (1.0 / rho0) * p_x

    return {
        "u": sol,
        "coords": {
            "field": np.array(["p", "u"]),
            "t": t,
            "x": x
        },
        "residual": residual
    }
