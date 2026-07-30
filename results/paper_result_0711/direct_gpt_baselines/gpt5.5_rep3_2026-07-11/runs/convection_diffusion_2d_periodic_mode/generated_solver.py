import numpy as np


def solve_pde(pde_spec, plan):
    if plan is None:
        plan = {}
    if pde_spec is None:
        pde_spec = {}

    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", params.get("cx", 0.0)))
    c_y = float(params.get("c_y", params.get("cy", 0.0)))
    nu = float(params.get("nu", params.get("diffusivity", params.get("diffusion", 0.0))))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = map(float, bounds["x"])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))
    if "y" in bounds:
        y_min, y_max = map(float, bounds["y"])
    else:
        y_min = float(domain.get("y_min", 0.0))
        y_max = float(domain.get("y_max", 1.0))

    t_span = pde_spec.get("t_span", [0.0, pde_spec.get("final_time", 1.0)])
    t0 = float(t_span[0])
    tf = float(pde_spec.get("final_time", t_span[-1]))

    grid_plan = plan.get("grid", {}) if isinstance(plan, dict) else {}
    time_plan = plan.get("time_stepping", {}) if isinstance(plan, dict) else {}

    nx = int(grid_plan.get("nx", plan.get("nx", 64) if isinstance(plan, dict) else 64))
    ny = int(grid_plan.get("ny", plan.get("ny", 64) if isinstance(plan, dict) else 64))
    nx = max(nx, 8)
    ny = max(ny, 8)

    if "nt" in time_plan:
        nt = int(time_plan["nt"])
    elif isinstance(plan, dict) and "nt" in plan:
        nt = int(plan["nt"])
    elif "dt" in time_plan and float(time_plan["dt"]) > 0:
        nt = int(np.ceil((tf - t0) / float(time_plan["dt"]))) + 1
    else:
        nt = 101
    nt = max(nt, 2)

    x = x_min + (x_max - x_min) * np.arange(nx, dtype=float) / nx
    y = y_min + (y_max - y_min) * np.arange(ny, dtype=float) / ny
    X, Y = np.meshgrid(x, y, indexing="ij")
    t = np.linspace(t0, tf, nt, dtype=float)
    t[-1] = tf

    ic = pde_spec.get("initial_condition", 0.0)
    if callable(ic):
        u0 = np.asarray(ic(X, Y), dtype=float)
    elif isinstance(ic, str):
        safe_namespace = {
            "__builtins__": {},
            "np": np,
            "x": X,
            "y": Y,
            "X": X,
            "Y": Y,
            "pi": np.pi,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "log": np.log,
            "abs": np.abs,
        }
        u0 = np.asarray(eval(ic, safe_namespace, {}), dtype=float)
    else:
        u0 = np.full((nx, ny), float(ic), dtype=float)

    if u0.shape != (nx, ny):
        u0 = np.broadcast_to(u0, (nx, ny)).astype(float).copy()

    lx = x_max - x_min
    ly = y_max - y_min
    dx = lx / nx
    dy = ly / ny

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    KX = kx[:, None]
    KY = ky[None, :]
    k2 = KX * KX + KY * KY
    adv_symbol = c_x * KX + c_y * KY

    u0_hat = np.fft.fftn(u0, axes=(0, 1))

    u = np.empty((nt, nx, ny), dtype=float)
    residual = np.empty_like(u)

    for n, tn in enumerate(t):
        tau = tn - t0
        evolution = np.exp((-nu * k2 - 1j * adv_symbol) * tau)
        u_hat = u0_hat * evolution

        u[n] = np.fft.ifftn(u_hat, axes=(0, 1)).real

        ut_hat = (-nu * k2 - 1j * adv_symbol) * u_hat
        ux_hat = 1j * KX * u_hat
        uy_hat = 1j * KY * u_hat
        lap_hat = -k2 * u_hat
        res_hat = ut_hat + c_x * ux_hat + c_y * uy_hat - nu * lap_hat
        residual[n] = np.fft.ifftn(res_hat, axes=(0, 1)).real

    return {
        "u": u,
        "coords": {
            "t": t,
            "x": x,
            "y": y,
            "X": X,
            "Y": Y,
        },
        "t": t,
        "residual": residual,
    }
