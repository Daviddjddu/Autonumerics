import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only solver for the 1D periodic Cahn-Hilliard problem

        u_t = -(eps**2 * u_xxxx + (u**3 - u)_xx)

    on a periodic interval.  A Fourier pseudospectral method is used in space,
    with a linearly implicit Euler step:
        u_t = L u + N(u),
        L_hat = -(eps**2 k^4 + k^2),
        N_hat = k^2 FFT(u^3).

    Returns
    -------
    dict with
        u        : array, shape (nt+1, nx)
        coords   : {"x": x, "t": t}
        t        : time array, shape (nt+1,)
        residual : array, shape (nt+1, nx)
    """
    if plan is None:
        plan = {}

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
        t0 = float(pde_spec["t_span"][0])
        tf = float(pde_spec["t_span"][1])
    else:
        t0 = 0.0
        tf = float(pde_spec.get("final_time", 0.1))
    if "final_time" in pde_spec:
        tf = float(pde_spec["final_time"])

    def _nested_get(dct, keys, default=None):
        cur = dct
        for key in keys:
            if not isinstance(cur, dict) or key not in cur:
                return default
            cur = cur[key]
        return cur

    nx = (
        plan.get("nx", None)
        or _nested_get(plan, ["grid", "nx"], None)
        or _nested_get(plan, ["space", "nx"], None)
        or _nested_get(plan, ["discretization", "nx"], None)
    )
    if nx is None:
        nx = 256
    nx = int(nx)
    nx = max(32, nx)

    nt = (
        plan.get("nt", None)
        or _nested_get(plan, ["time", "nt"], None)
        or _nested_get(plan, ["time_stepping", "nt"], None)
        or _nested_get(plan, ["discretization", "nt"], None)
    )

    if nt is None:
        dt_requested = (
            plan.get("dt", None)
            or _nested_get(plan, ["time", "dt"], None)
            or _nested_get(plan, ["time_stepping", "dt"], None)
        )
        if dt_requested is not None and float(dt_requested) > 0.0:
            nt = int(np.ceil((tf - t0) / float(dt_requested)))
        else:
            nt = 1000

    nt = max(1, int(nt))
    t = np.linspace(t0, tf, nt + 1)
    dt = (tf - t0) / nt

    x = x_min + length * np.arange(nx, dtype=float) / nx
    dx = length / nx

    local_ns = {
        "np": np,
        "x": x,
        "eps": eps,
        "pi": np.pi,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "tanh": np.tanh,
    }
    for key, val in params.items():
        local_ns[key] = val

    ic = pde_spec.get("initial_condition", "0.0*x")
    if isinstance(ic, str):
        u0 = eval(ic, {"__builtins__": {}}, local_ns)
    else:
        u0 = ic

    u0 = np.asarray(u0, dtype=float)
    if u0.shape == ():
        u0 = np.full(nx, float(u0), dtype=float)
    else:
        u0 = np.broadcast_to(u0, (nx,)).astype(float).copy()

    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    k2 = k * k
    k4 = k2 * k2

    linear_decay = eps * eps * k4 + k2
    denom = 1.0 + dt * linear_decay

    u = np.empty((nt + 1, nx), dtype=float)
    u[0] = u0

    uhat = np.fft.fft(u0)

    for n in range(nt):
        un = np.fft.ifft(uhat).real
        nonlinear_hat = np.fft.fft(un * un * un)
        uhat = (uhat + dt * k2 * nonlinear_hat) / denom
        u[n + 1] = np.fft.ifft(uhat).real

    def rhs_value(arr):
        arr_hat = np.fft.fft(arr)
        f_hat = np.fft.fft(arr * arr * arr - arr)
        rhs_hat = -(eps * eps) * k4 * arr_hat + k2 * f_hat
        return np.fft.ifft(rhs_hat).real

    residual = np.empty_like(u)

    if nt == 1:
        ut0 = (u[1] - u[0]) / dt
        ut1 = ut0.copy()
        residual[0] = ut0 - rhs_value(u[0])
        residual[1] = ut1 - rhs_value(u[1])
    else:
        residual[0] = (u[1] - u[0]) / dt - rhs_value(u[0])
        for n in range(1, nt):
            ut = (u[n + 1] - u[n - 1]) / (2.0 * dt)
            residual[n] = ut - rhs_value(u[n])
        residual[nt] = (u[nt] - u[nt - 1]) / dt - rhs_value(u[nt])

    return {
        "u": u,
        "coords": {
            "x": x,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
