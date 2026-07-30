import numpy as np

def solve_pde(pde_spec, plan):
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.05))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x0, x1 = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y0, y1 = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x0, x1, y0, y1 = float(x0), float(x1), float(y0), float(y1)

    if "final_time" in pde_spec:
        tf = float(pde_spec["final_time"])
        t0 = float(pde_spec.get("t_span", [0.0, tf])[0])
    else:
        t0, tf = map(float, pde_spec.get("t_span", [0.0, 0.5]))

    nx = int(plan.get("nx", plan.get("N", 64))) if isinstance(plan, dict) else 64
    ny = int(plan.get("ny", plan.get("N", 64))) if isinstance(plan, dict) else 64
    nx = max(nx, 16)
    ny = max(ny, 16)

    nt = int(plan.get("nt", 101)) if isinstance(plan, dict) else 101
    nt = max(nt, 2)

    lx = x1 - x0
    ly = y1 - y0
    dx = lx / nx
    dy = ly / ny

    x = x0 + dx * np.arange(nx)
    y = y0 + dy * np.arange(ny)
    X, Y = np.meshgrid(x, y, indexing="ij")

    ic = pde_spec.get("initial_condition", "np.sin(2*np.pi*x)*np.sin(2*np.pi*y)")
    safe_globals = {"np": np, "__builtins__": {}}
    safe_locals = {
        "x": X,
        "y": Y,
        "X": X,
        "Y": Y,
        "pi": np.pi,
        "nu": nu,
    }
    try:
        u0 = np.asarray(eval(ic, safe_globals, safe_locals), dtype=float)
    except Exception:
        u0 = np.sin(2.0 * np.pi * X) * np.sin(2.0 * np.pi * Y)

    if u0.shape != (nx, ny):
        u0 = np.broadcast_to(u0, (nx, ny)).astype(float).copy()

    t = np.linspace(t0, tf, nt)
    t[-1] = tf

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    k2 = KX * KX + KY * KY

    u0_hat = np.fft.fft2(u0)

    u = np.empty((nt, nx, ny), dtype=float)
    residual = np.empty_like(u)

    for n, tn in enumerate(t):
        tau = tn - t0
        factor = np.exp(-nu * k2 * tau)
        u_hat = u0_hat * factor
        u[n] = np.fft.ifft2(u_hat).real

        ut_hat = -nu * k2 * u_hat
        lap_hat = -k2 * u_hat
        residual[n] = np.fft.ifft2(ut_hat - nu * lap_hat).real

    return {
        "u": u,
        "coords": {
            "x": x,
            "y": y,
            "t": t,
        },
        "t": t,
        "residual": residual,
    }
