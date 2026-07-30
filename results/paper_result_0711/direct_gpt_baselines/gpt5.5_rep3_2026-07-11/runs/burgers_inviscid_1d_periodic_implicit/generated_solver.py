import numpy as np

def solve_pde(pde_spec, plan):
    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[1]))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = map(float, bounds["x"])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 2.0 * np.pi))

    Lx = x_max - x_min

    nx = int(plan.get("nx", plan.get("num_points", 1024)) if isinstance(plan, dict) else 1024)
    nx = max(nx, 64)

    cfl = float(plan.get("cfl", 0.45) if isinstance(plan, dict) else 0.45)
    cfl = min(max(cfl, 0.05), 0.9)

    dx = Lx / nx
    x = x_min + (np.arange(nx) + 0.5) * dx

    def _safe_initial_condition(expr, x_values):
        env = {
            "np": np,
            "x": x_values,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "pi": np.pi,
            "abs": np.abs,
        }
        try:
            val = eval(expr, {"__builtins__": {}}, env)
        except Exception:
            val = np.sin(x_values)
        arr = np.asarray(val, dtype=float)
        if arr.shape == ():
            arr = np.full_like(x_values, float(arr))
        return arr

    ic = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = _safe_initial_condition(ic, x).astype(float)

    def minmod3(a, b, c):
        same_pos = (a > 0.0) & (b > 0.0) & (c > 0.0)
        same_neg = (a < 0.0) & (b < 0.0) & (c < 0.0)
        out = np.zeros_like(a)
        out[same_pos] = np.minimum(np.minimum(a[same_pos], b[same_pos]), c[same_pos])
        out[same_neg] = np.maximum(np.maximum(a[same_neg], b[same_neg]), c[same_neg])
        return out

    def burgers_flux(v):
        return 0.5 * v * v

    def rhs(u):
        um = np.roll(u, 1)
        up = np.roll(u, -1)

        du_l = u - um
        du_r = up - u

        theta = 1.5
        slope = minmod3(theta * du_l, 0.5 * (du_l + du_r), theta * du_r)

        u_left = u + 0.5 * slope
        u_right = np.roll(u - 0.5 * slope, -1)

        f_left = burgers_flux(u_left)
        f_right = burgers_flux(u_right)

        alpha = np.maximum(np.abs(u_left), np.abs(u_right))
        numerical_flux = 0.5 * (f_left + f_right) - 0.5 * alpha * (u_right - u_left)

        return -(numerical_flux - np.roll(numerical_flux, 1)) / dx

    def rk3_step(u, dt):
        k1 = rhs(u)
        u1 = u + dt * k1

        k2 = rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)

        k3 = rhs(u2)
        return (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * k3)

    t_values = [t0]
    u_values = [u0.copy()]

    t = t0
    u = u0.copy()

    while t < tf - 1e-15:
        max_speed = float(np.max(np.abs(u)))
        if max_speed < 1e-14:
            dt = tf - t
        else:
            dt = cfl * dx / max_speed

        if t + dt > tf:
            dt = tf - t

        u = rk3_step(u, dt)
        t = t + dt

        if abs(t - tf) < 1e-14:
            t = tf

        t_values.append(t)
        u_values.append(u.copy())

    t_arr = np.asarray(t_values, dtype=float)
    u_arr = np.asarray(u_values, dtype=float)

    residual = np.zeros_like(u_arr)

    f_arr = burgers_flux(u_arr)
    fx = (np.roll(f_arr, -1, axis=1) - np.roll(f_arr, 1, axis=1)) / (2.0 * dx)

    nt = len(t_arr)

    if nt == 1:
        ut = np.zeros_like(u_arr)
    else:
        ut = np.zeros_like(u_arr)

        if nt == 2:
            dt01 = t_arr[1] - t_arr[0]
            ut[0] = (u_arr[1] - u_arr[0]) / dt01
            ut[1] = ut[0]
        else:
            dt01 = t_arr[1] - t_arr[0]
            ut[0] = (u_arr[1] - u_arr[0]) / dt01

            for n in range(1, nt - 1):
                h0 = t_arr[n] - t_arr[n - 1]
                h1 = t_arr[n + 1] - t_arr[n]
                a = -h1 / (h0 * (h0 + h1))
                b = (h1 - h0) / (h0 * h1)
                c = h0 / (h1 * (h0 + h1))
                ut[n] = a * u_arr[n - 1] + b * u_arr[n] + c * u_arr[n + 1]

            dt_last = t_arr[-1] - t_arr[-2]
            ut[-1] = (u_arr[-1] - u_arr[-2]) / dt_last

    residual = ut + fx

    return {
        "u": u_arr,
        "coords": {
            "x": x,
            "t": t_arr,
        },
        "t": t_arr,
        "residual": residual,
    }
