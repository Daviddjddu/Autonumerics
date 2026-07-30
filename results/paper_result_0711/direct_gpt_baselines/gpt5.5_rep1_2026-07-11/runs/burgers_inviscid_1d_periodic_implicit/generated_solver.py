import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only solver for the 1D periodic inviscid Burgers equation

        u_t + u u_x = 0,

    with periodic boundary conditions.  For the supplied smooth initial data and
    final time before shock formation, the method uses the characteristic
    relation

        u(x,t) = u0(x - t u(x,t))

    solved pointwise by Newton iteration.
    """
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    xb = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 2.0 * np.pi)])
    x_min = float(xb[0])
    x_max = float(xb[1])
    L = x_max - x_min

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 0.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[1]))

    nx = int(plan.get("nx", plan.get("num_points", 512))) if isinstance(plan, dict) else 512
    nt = int(plan.get("nt", plan.get("num_time_points", 121))) if isinstance(plan, dict) else 121
    nx = max(nx, 32)
    nt = max(nt, 2)

    x = x_min + L * np.arange(nx, dtype=float) / nx
    t = np.linspace(t0, tf, nt)
    t[-1] = tf

    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")

    def periodic_wrap(z):
        return x_min + np.mod(z - x_min, L)

    def eval_ic(z):
        z = periodic_wrap(np.asarray(z, dtype=float))
        namespace = {
            "np": np,
            "x": z,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "pi": np.pi,
            "abs": np.abs,
            "minimum": np.minimum,
            "maximum": np.maximum,
        }
        return np.asarray(eval(ic_expr, {"__builtins__": {}}, namespace), dtype=float)

    def eval_ic_derivative(z):
        z = np.asarray(z, dtype=float)
        h = 1.0e-6 * max(1.0, L)
        return (eval_ic(z + h) - eval_ic(z - h)) / (2.0 * h)

    u = np.empty((nt, nx), dtype=float)
    residual = np.empty_like(u)

    u_prev = eval_ic(x)
    u[0] = u_prev

    a0 = x.copy()
    gp0 = eval_ic_derivative(a0)
    den0 = 1.0 + t[0] * gp0
    ux0 = gp0 / den0
    ut0 = -u[0] * gp0 / den0
    residual[0] = ut0 + u[0] * ux0

    for n in range(1, nt):
        tn = t[n]

        guess = u_prev.copy()
        for _ in range(30):
            a = x - tn * guess
            g = eval_ic(a)
            gp = eval_ic_derivative(a)

            F = guess - g
            J = 1.0 + tn * gp

            delta = F / J
            guess -= delta

            if np.max(np.abs(delta)) < 1.0e-13:
                break

        u[n] = guess
        u_prev = guess

        a = x - tn * guess
        gp = eval_ic_derivative(a)
        den = 1.0 + tn * gp

        ux = gp / den
        ut = -guess * gp / den
        residual[n] = ut + guess * ux

    return {
        "u": u,
        "coords": {
            "x": x,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
