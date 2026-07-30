import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only solver for the 1D periodic inviscid Burgers equation

        u_t + u*u_x = 0,

    equivalently

        u_t + (0.5*u**2)_x = 0.

    Returns
    -------
    dict with keys:
        'u'        : ndarray, shape (nt, nx)
        'coords'   : {'x': ndarray shape (nx,), 't': ndarray shape (nt,)}
        't'        : ndarray shape (nt,)
        'residual' : ndarray, same shape as u, approximating u_t + u*u_x
    """

    def _get_domain_and_time(spec):
        domain = spec.get("domain", {})
        bounds = domain.get("bounds", {})
        if "x" in bounds:
            x_min, x_max = float(bounds["x"][0]), float(bounds["x"][1])
        else:
            x_min = float(domain.get("x_min", 0.0))
            x_max = float(domain.get("x_max", 2.0 * np.pi))

        if "t_span" in spec:
            t0, tf = float(spec["t_span"][0]), float(spec["t_span"][1])
        else:
            t0 = 0.0
            tf = float(spec.get("final_time", 0.3))
        tf = float(spec.get("final_time", tf))
        return x_min, x_max, t0, tf

    def _initial_condition(x, spec):
        ic = spec.get("initial_condition", "np.sin(x)")
        if callable(ic):
            return np.asarray(ic(x), dtype=float)

        namespace = {
            "np": np,
            "x": x,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "pi": np.pi,
            "abs": np.abs,
            "where": np.where,
            "minimum": np.minimum,
            "maximum": np.maximum,
        }
        try:
            val = eval(str(ic), {"__builtins__": {}}, namespace)
            return np.asarray(val, dtype=float) + np.zeros_like(x, dtype=float)
        except Exception:
            return np.sin(x)

    def _minmod(a, b):
        same = (a * b) > 0.0
        return np.where(same, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def _flux(u):
        return 0.5 * u * u

    def _rhs_periodic_burgers(u, dx):
        """
        Conservative finite-volume RHS using MUSCL reconstruction and
        local Lax-Friedrichs/Rusanov interface flux.
        """
        um = np.roll(u, 1)
        up = np.roll(u, -1)

        du_l = u - um
        du_r = up - u
        slope = _minmod(du_l, du_r)

        u_L = u + 0.5 * slope
        u_R = np.roll(u - 0.5 * slope, -1)

        a = np.maximum(np.abs(u_L), np.abs(u_R))
        f_hat = 0.5 * (_flux(u_L) + _flux(u_R)) - 0.5 * a * (u_R - u_L)

        return -(f_hat - np.roll(f_hat, 1)) / dx

    def _ssprk3_step(u, dt, dx):
        k1 = _rhs_periodic_burgers(u, dx)
        u1 = u + dt * k1

        k2 = _rhs_periodic_burgers(u1, dx)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)

        k3 = _rhs_periodic_burgers(u2, dx)
        unew = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * k3)
        return unew

    def _compute_residual(u_hist, t_arr, dx):
        nt, nx = u_hist.shape
        residual = np.zeros_like(u_hist)

        if nt == 1:
            ut = np.zeros_like(u_hist)
        else:
            ut = np.empty_like(u_hist)

            if nt == 2:
                dt = t_arr[1] - t_arr[0]
                ut[0] = (u_hist[1] - u_hist[0]) / dt
                ut[1] = (u_hist[1] - u_hist[0]) / dt
            else:
                ut[0] = (u_hist[1] - u_hist[0]) / (t_arr[1] - t_arr[0])
                ut[-1] = (u_hist[-1] - u_hist[-2]) / (t_arr[-1] - t_arr[-2])

                for n in range(1, nt - 1):
                    hm = t_arr[n] - t_arr[n - 1]
                    hp = t_arr[n + 1] - t_arr[n]
                    ut[n] = (
                        -hp / (hm * (hm + hp)) * u_hist[n - 1]
                        + (hp - hm) / (hm * hp) * u_hist[n]
                        + hm / (hp * (hm + hp)) * u_hist[n + 1]
                    )

        ux = (np.roll(u_hist, -1, axis=1) - np.roll(u_hist, 1, axis=1)) / (2.0 * dx)
        residual[:, :] = ut + u_hist * ux
        return residual

    x_min, x_max, t0, tf = _get_domain_and_time(pde_spec)
    length = x_max - x_min

    nx_from_plan = None
    try:
        nx_from_plan = int(plan.get("nx")) if isinstance(plan, dict) and plan.get("nx") is not None else None
    except Exception:
        nx_from_plan = None

    nx = nx_from_plan if nx_from_plan is not None and nx_from_plan >= 32 else 512
    x = np.linspace(x_min, x_max, nx, endpoint=False)
    dx = length / nx

    u = _initial_condition(x, pde_spec).astype(float)
    if u.shape != x.shape:
        u = np.zeros_like(x) + float(np.asarray(u).reshape(-1)[0])

    cfl = 0.45
    t = float(t0)

    u_list = [u.copy()]
    t_list = [t]

    while t < tf - 1.0e-15:
        max_speed = float(np.max(np.abs(u)))
        if max_speed < 1.0e-14:
            dt = tf - t
        else:
            dt = cfl * dx / max_speed

        if t + dt > tf:
            dt = tf - t

        if dt <= 0.0:
            break

        u = _ssprk3_step(u, dt, dx)
        t += dt

        if abs(t - tf) < 1.0e-14:
            t = tf

        u_list.append(u.copy())
        t_list.append(t)

    u_hist = np.asarray(u_list, dtype=float)
    t_arr = np.asarray(t_list, dtype=float)

    if len(t_arr) > 0:
        t_arr[-1] = tf

    residual = _compute_residual(u_hist, t_arr, dx)

    return {
        "u": u_hist,
        "coords": {
            "x": x,
            "t": t_arr,
        },
        "t": t_arr,
        "residual": residual,
    }
